#!/usr/bin/env python3
"""Generates the differential execution test of expand-wide-ints / expand-f128.

Writes ops.mlir (one function per tested operation, on i128 / f128 values) and
harness.c (the same operations written in C, compiled by a reference compiler,
plus a driver that runs both on a grid of inputs and compares the 16 result
bytes).
"""

import sys

CASES = []


def case(name, params, inputs, body, result, c_expr, pre="1"):
    CASES.append((name, params, inputs, body, result, c_expr, pre))


def int_type(width, signed):
    if width == 128:
        return "s128" if signed else "u128"
    if width in (8, 16, 32, 64):
        return f"int{width}_t" if signed else f"uint{width}_t"
    return f"signed _BitInt({width})" if signed else f"unsigned _BitInt({width})"


def wide_int_cases(width):
    t = f"i{width}"
    u, s = int_type(width, False), int_type(width, True)
    if width == 128:
        prelude, x, y = "", "%a", "%b"
    else:
        prelude = (
            f"%x = arith.trunci %a : i128 to {t}\n%y = arith.trunci %b : i128 to {t}\n"
        )
        x, y = "%x", "%y"
    cx, cy = f"(({u})a)", f"(({u})b)"
    sx, sy = f"(({s}){cx})", f"(({s}){cy})"

    def add(name, body, result, c_expr, pre="1", inputs="INT"):
        case(f"{name}_{t}", "i128", inputs, prelude + body, result, c_expr, pre)

    for op, c_op in [
        ("addi", "+"),
        ("subi", "-"),
        ("muli", "*"),
        ("andi", "&"),
        ("ori", "|"),
        ("xori", "^"),
    ]:
        add(op, f"%r = arith.{op} {x}, {y} : {t}", t, f"({u})({cx} {c_op} {cy})")
    for op, c_op in [("divui", "/"), ("remui", "%")]:
        add(
            op,
            f"%r = arith.{op} {x}, {y} : {t}",
            t,
            f"({u})({cx} {c_op} {cy})",
            pre=f"{cy} != 0",
        )
    overflow = f"({cx} == (({u})1 << {width - 1}) && {cy} == ({u})-1)"
    for op, c_op in [("divsi", "/"), ("remsi", "%")]:
        add(
            op,
            f"%r = arith.{op} {x}, {y} : {t}",
            t,
            f"({u})({sx} {c_op} {sy})",
            pre=f"{cy} != 0 && !{overflow}",
        )

    shifts = [
        ("shli", f"({u})({cx} << N)"),
        ("shrui", f"({u})({cx} >> N)"),
        ("shrsi", f"({u})({sx} >> N)"),
    ]
    for op, c_expr in shifts:
        add(
            op,
            f"%r = arith.{op} {x}, {y} : {t}",
            t,
            c_expr.replace("N", f"(int){cy}"),
            pre=f"{cy} < {width}",
        )
        for amount in sorted({0, 1, 7, 63, 64, 65, width - 1} - {width}):
            add(
                f"{op}_by_{amount}",
                f"%n = arith.constant {amount} : {t}\n%r = arith.{op} {x}, %n : {t}",
                t,
                c_expr.replace("N", str(amount)),
            )

    comparisons = [
        ("eq", "==", False),
        ("ne", "!=", False),
        ("ult", "<", False),
        ("ule", "<=", False),
        ("ugt", ">", False),
        ("uge", ">=", False),
        ("slt", "<", True),
        ("sle", "<=", True),
        ("sgt", ">", True),
        ("sge", ">=", True),
    ]
    for predicate, c_op, signed in comparisons:
        lhs, rhs = (sx, sy) if signed else (cx, cy)
        add(
            f"cmpi_{predicate}",
            f"%r = arith.cmpi {predicate}, {x}, {y} : {t}",
            "i1",
            f"{lhs} {c_op} {rhs}",
        )
    add(
        "select",
        f"%c = arith.cmpi ult, {x}, {y} : {t}\n%r = arith.select %c, {x}, {y} : {t}",
        t,
        f"{cx} < {cy} ? {cx} : {cy}",
    )
    for op, c_op, signed in [
        ("maxsi", ">", True),
        ("maxui", ">", False),
        ("minsi", "<", True),
        ("minui", "<", False),
    ]:
        lhs, rhs = (sx, sy) if signed else (cx, cy)
        add(
            op,
            f"%r = arith.{op} {x}, {y} : {t}",
            t,
            f"{lhs} {c_op} {rhs} ? {cx} : {cy}",
        )

    add("ctpop", f"%r = math.ctpop {x} : {t}", t, f"popcount128({cx})")
    add(
        "ctlz",
        f"%r = math.ctlz {x} : {t}",
        t,
        f"{cx} == 0 ? {width} : clz128({cx}) - {128 - width}",
    )
    add("cttz", f"%r = math.cttz {x} : {t}", t, f"{cx} == 0 ? {width} : ctz128({cx})")
    add("absi", f"%r = math.absi {x} : {t}", t, f"{sx} < 0 ? ({u})(0 - {cx}) : {cx}")

    for narrow in (1, 8, 32, 64, 65, 96):
        if narrow >= width:
            continue
        n = f"i{narrow}"
        if narrow == 1:
            zext, sext = f"({cx} & 1)", f"({u})(0 - ({cx} & 1))"
        else:
            zext = f"({u})({int_type(narrow, False)}){cx}"
            sext = f"({u})({s})({int_type(narrow, True)}){cx}"
        add(
            f"trunci_extui_{n}",
            f"%n = arith.trunci {x} : {t} to {n}\n%r = arith.extui %n : {n} to {t}",
            t,
            zext,
        )
        add(
            f"trunci_extsi_{n}",
            f"%n = arith.trunci {x} : {t} to {n}\n%r = arith.extsi %n : {n} to {t}",
            t,
            sext,
        )

    for f, c_float in [("f32", "float"), ("f64", "double"), ("f128", "long double")]:
        add(f"sitofp_{f}", f"%r = arith.sitofp {x} : {t} to {f}", f, f"({c_float}){sx}")
        add(f"uitofp_{f}", f"%r = arith.uitofp {x} : {t} to {f}", f, f"({c_float}){cx}")
        if f == "f128":
            source, value, inputs = "%f = arith.bitcast %a : i128 to f128\n", "LA", "LD"
        else:
            source = (
                "%lo = arith.trunci %a : i128 to i64\n"
                "%d = arith.bitcast %lo : i64 to f64\n"
            )
            source += (
                "%f = arith.truncf %d : f64 to f32\n"
                if f == "f32"
                else "%f = arith.bitcast %lo : i64 to f64\n"
            )
            value, inputs = f"(({c_float})DA)", "DBL"
        add(
            f"fptosi_{f}",
            source + f"%r = arith.fptosi %f : {f} to {t}",
            t,
            f"({u})({s}){value}",
            inputs=inputs,
            pre=f"{value} >= -0x1p{width - 1}L && {value} < 0x1p{width - 1}L",
        )
        add(
            f"fptoui_{f}",
            source + f"%r = arith.fptoui %f : {f} to {t}",
            t,
            f"({u}){value}",
            inputs=inputs,
            pre=f"{value} > -1.0L && {value} < 0x1p{width}L",
        )


def i128_structure_cases():
    case(
        "constant_i128",
        "i128",
        "INT",
        "%k = arith.constant 0x0123456789abcdeffedcba9876543210 : i128\n"
        "%m = arith.constant -2 : i128\n"
        "%t = arith.xori %a, %k : i128\n"
        "%r = arith.addi %t, %m : i128",
        "i128",
        "(a ^ (((u128)0x0123456789abcdefULL << 64) | 0xfedcba9876543210ULL)) - 2",
    )
    case(
        "constant_i96",
        "i128",
        "INT",
        "%x = arith.trunci %a : i128 to i96\n"
        "%k = arith.constant -3 : i96\n"
        "%r = arith.xori %x, %k : i96",
        "i96",
        "(unsigned _BitInt(96))a ^ (unsigned _BitInt(96))-3",
    )
    case(
        "load_store_i128",
        "i128",
        "INT",
        "wami.scalar_store %out, %a : i128\n"
        "%l = wami.scalar_load %out : i128\n"
        "%r = arith.addi %l, %b : i128",
        "i128",
        "a + b",
    )
    case(
        "if_i128",
        "i128",
        "INT",
        "%c = arith.cmpi slt, %a, %b : i128\n"
        "%r = scf.if %c -> (i128) {\n"
        "  %d = arith.subi %a, %b : i128\n"
        "  scf.yield %d : i128\n"
        "} else {\n"
        "  %p = arith.muli %a, %b : i128\n"
        "  scf.yield %p : i128\n"
        "}",
        "i128",
        "(s128)a < (s128)b ? a - b : a * b",
    )
    case(
        "while_i128",
        "i128",
        "INT",
        "%seven = arith.constant 7 : i128\n"
        "%count = arith.andi %b, %seven : i128\n"
        "%r, %n = scf.while (%x = %a, %i = %count) : (i128, i128) -> (i128, i128) {\n"
        "  %zero = arith.constant 0 : i128\n"
        "  %more = arith.cmpi ne, %i, %zero : i128\n"
        "  scf.condition(%more) %x, %i : i128, i128\n"
        "} do {\n"
        "^bb0(%x: i128, %i: i128):\n"
        "  %one = arith.constant 1 : i128\n"
        "  %three = arith.constant 3 : i128\n"
        "  %t = arith.muli %x, %three : i128\n"
        "  %next = arith.addi %t, %i : i128\n"
        "  %left = arith.subi %i, %one : i128\n"
        "  scf.yield %next, %left : i128, i128\n"
        "}",
        "i128",
        "collatz_like(a, b & 7)",
    )
    case(
        "call_i128",
        "i128",
        "INT",
        "%five = arith.constant 5 : i32\n"
        "call @helper_i128(%b, %five, %a, %out) : (i128, i32, i128, i32) -> ()\n"
        "%r = wami.scalar_load %out : i128",
        "i128",
        "b - a + 5",
    )


def f128_cases():
    def add(name, body, result, c_expr, pre="1", params="f128", inputs="LD"):
        case(name, params, inputs, body, result, c_expr, pre)

    binary = [
        ("arith.addf", "LA + LB"),
        ("arith.subf", "LA - LB"),
        ("arith.mulf", "LA * LB"),
        ("arith.divf", "LA / LB"),
        ("arith.remf", "fmodl(LA, LB)"),
        ("arith.maxnumf", "fmaxl(LA, LB)"),
        ("arith.minnumf", "fminl(LA, LB)"),
        ("math.copysign", "copysignl(LA, LB)"),
        ("math.atan2", "atan2l(LA, LB)"),
        ("math.powf", "powl(LA, LB)"),
    ]
    for op, c_expr in binary:
        add(op.split(".")[1], f"%r = {op} %a, %b : f128", "f128", c_expr)
    add("negf", "%r = arith.negf %a : f128", "f128", "-LA")
    add("absf", "%r = math.absf %a : f128", "f128", "fabsl(LA)")
    for op in [
        "sqrt",
        "cbrt",
        "floor",
        "ceil",
        "trunc",
        "round",
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "erf",
        "erfc",
    ]:
        add(op, f"%r = math.{op} %a : f128", "f128", f"{op}l(LA)")
    add("fma", "%r = math.fma %a, %b, %a : f128", "f128", "fmal(LA, LB, LA)")
    add(
        "fpowi",
        "%n = arith.constant 3 : i32\n%r = math.fpowi %a, %n : f128, i32",
        "f128",
        "__builtin_powil(LA, 3)",
    )

    predicates = {
        "false": "0",
        "oeq": "LA == LB",
        "ogt": "LA > LB",
        "oge": "LA >= LB",
        "olt": "LA < LB",
        "ole": "LA <= LB",
        "one": "__builtin_islessgreater(LA, LB)",
        "ord": "!__builtin_isunordered(LA, LB)",
        "ueq": "!__builtin_islessgreater(LA, LB)",
        "ugt": "!(LA <= LB)",
        "uge": "!(LA < LB)",
        "ult": "!(LA >= LB)",
        "ule": "!(LA > LB)",
        "une": "LA != LB",
        "uno": "__builtin_isunordered(LA, LB)",
        "true": "1",
    }
    for predicate, c_expr in predicates.items():
        add(
            f"cmpf_{predicate}",
            f"%r = arith.cmpf {predicate}, %a, %b : f128",
            "i1",
            c_expr,
        )
    add("isnan", "%r = math.isnan %a : f128", "i1", "__builtin_isnan(LA)")
    add("isinf", "%r = math.isinf %a : f128", "i1", "__builtin_isinf(LA) != 0")
    add("isfinite", "%r = math.isfinite %a : f128", "i1", "__builtin_isfinite(LA)")
    add(
        "select_f128",
        "%c = arith.cmpf olt, %a, %b : f128\n%r = arith.select %c, %a, %b : f128",
        "f128",
        "LA < LB ? LA : LB",
    )
    add(
        "constant_f128",
        "%pi = arith.constant 0x4000921FB54442D18469898CC51701B8 : f128\n"
        "%half = arith.constant -0.5 : f128\n"
        "%t = arith.mulf %a, %pi : f128\n"
        "%r = arith.addf %t, %half : f128",
        "f128",
        "LA * 3.14159265358979323846264338327950288L + -0.5L",
    )

    for f, c_float in [("f32", "float"), ("f64", "double")]:
        add(f"truncf_{f}", f"%r = arith.truncf %a : f128 to {f}", f, f"({c_float})LA")
        add(
            f"truncf_extf_{f}",
            f"%n = arith.truncf %a : f128 to {f}\n%r = arith.extf %n : {f} to f128",
            "f128",
            f"(long double)({c_float})LA",
        )
    for width in (8, 16, 32, 64):
        t, u, s = f"i{width}", int_type(width, False), int_type(width, True)
        narrow = f"%n = arith.trunci %a : i128 to {t}\n"
        add(
            f"sitofp_{t}_f128",
            narrow + f"%r = arith.sitofp %n : {t} to f128",
            "f128",
            f"(long double)({s})a",
            params="i128",
            inputs="INT",
        )
        add(
            f"uitofp_{t}_f128",
            narrow + f"%r = arith.uitofp %n : {t} to f128",
            "f128",
            f"(long double)({u})a",
            params="i128",
            inputs="INT",
        )
        add(
            f"fptosi_f128_{t}",
            f"%r = arith.fptosi %a : f128 to {t}",
            t,
            f"({u})({s})LA",
            pre=f"LA >= -0x1p{width - 1}L && LA < 0x1p{width - 1}L",
        )
        add(
            f"fptoui_f128_{t}",
            f"%r = arith.fptoui %a : f128 to {t}",
            t,
            f"({u})LA",
            pre=f"LA > -1.0L && LA < 0x1p{width}L",
        )
    add(
        "uitofp_i1_f128",
        "%n = arith.trunci %a : i128 to i1\n%r = arith.uitofp %n : i1 to f128",
        "f128",
        "(long double)(unsigned)(a & 1)",
        params="i128",
        inputs="INT",
    )
    add(
        "sitofp_i1_f128",
        "%n = arith.trunci %a : i128 to i1\n%r = arith.sitofp %n : i1 to f128",
        "f128",
        "(long double)-(int)(a & 1)",
        params="i128",
        inputs="INT",
    )

    add("bitcast_f128_i128", "%r = arith.bitcast %a : f128 to i128", "i128", "a")
    add(
        "bitcast_i128_f128",
        "%f = arith.bitcast %a : i128 to f128\n%r = arith.negf %f : f128",
        "f128",
        "-LA",
        params="i128",
    )
    add(
        "load_store_f128",
        "wami.scalar_store %out, %a : f128\n"
        "%l = wami.scalar_load %out : f128\n"
        "%r = arith.subf %l, %b : f128",
        "f128",
        "LA - LB",
    )
    add(
        "if_f128",
        "%c = arith.cmpf ogt, %a, %b : f128\n"
        "%r = scf.if %c -> (f128) {\n"
        "  %d = arith.subf %a, %b : f128\n"
        "  scf.yield %d : f128\n"
        "} else {\n"
        "  %p = arith.mulf %a, %b : f128\n"
        "  scf.yield %p : f128\n"
        "}",
        "f128",
        "LA > LB ? LA - LB : LA * LB",
    )
    add(
        "while_f128",
        "%three = arith.constant 3 : i32\n"
        "%r, %n = scf.while (%x = %a, %i = %three) : (f128, i32) -> (f128, i32) {\n"
        "  %zero = arith.constant 0 : i32\n"
        "  %more = arith.cmpi ne, %i, %zero : i32\n"
        "  scf.condition(%more) %x, %i : f128, i32\n"
        "} do {\n"
        "^bb0(%x: f128, %i: i32):\n"
        "  %one = arith.constant 1 : i32\n"
        "  %next = arith.mulf %x, %b : f128\n"
        "  %left = arith.subi %i, %one : i32\n"
        "  scf.yield %next, %left : f128, i32\n"
        "}",
        "f128",
        "LA * LB * LB * LB",
    )
    add(
        "call_f128",
        "%five = arith.constant 5 : i32\n"
        "call @helper_f128(%b, %five, %a, %out) : (f128, i32, f128, i32) -> ()\n"
        "%r = wami.scalar_load %out : f128",
        "f128",
        "LB - LA + 5.0L",
    )


HELPERS_MLIR = """\
func.func private @helper_i128(%x: i128, %n: i32, %y: i128, %out: i32) {
  %wide = arith.extui %n : i32 to i128
  %d = arith.subi %x, %y : i128
  %r = arith.addi %d, %wide : i128
  wami.scalar_store %out, %r : i128
  return
}

func.func private @helper_f128(%x: f128, %n: i32, %y: f128, %out: i32) {
  %wide = arith.sitofp %n : i32 to f128
  %d = arith.subf %x, %y : f128
  %r = arith.addf %d, %wide : f128
  wami.scalar_store %out, %r : f128
  return
}
"""


def mlir_store_result(result):
    if result == "i128" or result == "f128":
        return f"wami.scalar_store %out, %r : {result}"
    if result in ("f32", "f64"):
        bits = "i32" if result == "f32" else "i64"
        return (
            f"%bits = arith.bitcast %r : {result} to {bits}\n"
            f"%wide = arith.extui %bits : {bits} to i128\n"
            "wami.scalar_store %out, %wide : i128"
        )
    return f"%wide = arith.extui %r : {result} to i128\nwami.scalar_store %out, %wide : i128"


def emit_mlir(out):
    out.write(HELPERS_MLIR)
    for name, params, _, body, result, _, _ in CASES:
        lines = (body + "\n" + mlir_store_result(result) + "\nreturn").split("\n")
        out.write(
            f"\nfunc.func @mlir_{name}(%a: {params}, %b: {params}, %out: i32) {{\n"
        )
        out.writelines(f"  {line}\n" for line in lines)
        out.write("}\n")


HARNESS_PRELUDE = """\
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef unsigned __int128 u128;
typedef __int128 s128;
typedef void operation(u128 a, u128 b, u128 *out);

static long double ld_of(u128 bits) { long double v; memcpy(&v, &bits, 16); return v; }
static double f64_of(u128 bits) { uint64_t lo = (uint64_t)bits; double v; memcpy(&v, &lo, 8); return v; }
static u128 bits_f128(long double v) { u128 bits; memcpy(&bits, &v, 16); return bits; }
static u128 bits_f64(double v) { uint64_t bits; memcpy(&bits, &v, 8); return bits; }
static u128 bits_f32(float v) { uint32_t bits; memcpy(&bits, &v, 4); return bits; }
static u128 bits_int(u128 v) { return v; }
#define LA ld_of(a)
#define LB ld_of(b)
#define DA f64_of(a)

static int popcount128(u128 v) { return __builtin_popcountll((uint64_t)v) + __builtin_popcountll((uint64_t)(v >> 64)); }
static int clz128(u128 v) { uint64_t hi = (uint64_t)(v >> 64); return hi ? __builtin_clzll(hi) : 64 + __builtin_clzll((uint64_t)v); }
static int ctz128(u128 v) { uint64_t lo = (uint64_t)v; return lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll((uint64_t)(v >> 64)); }
static u128 collatz_like(u128 x, u128 i) { for (; i != 0; --i) x = x * 3 + i; return x; }

#define P(e) ((u128)1 << (e))
static const u128 INT[] = {
  0, 1, 2, 3, 7, 63, 64, 65, 95, 96, 127, 128, 0xff, 0x7fffffff, 0x80000000u,
  0xffffffffu, P(63) - 1, P(63), P(64) - 1, P(64), P(64) + 1, P(95), P(96) - 1,
  P(96), P(127) - 1, P(127), ~(u128)0, ~(u128)1, ~(u128)0 << 63, ~(u128)0 << 64,
  ~(u128)0 << 95, P(64) | P(63),
  ((u128)0x0123456789abcdefULL << 64) | 0x0fedcba987654321ULL,
  ((u128)0xdeadbeefcafef00dULL << 64) | 0x8badf00d0d15ea5eULL,
  ((u128)0x00000000ffffffffULL << 64) | 0xffffffff00000000ULL,
  ((u128)0x8000000000000001ULL << 64) | 0x7fffffffffffffffULL,
};
static const long double LD_VALUES[] = {
  0.0L, -0.0L, 1.0L, -1.0L, 0.5L, 1.5L, -2.5L, 3.0L, 1e10L, -1e10L, 1e-10L,
  0x1p31L, -0x1p31L, 0x1p32L, 0x1p63L, -0x1p63L, 0x1p64L, 0x1p64L + 1.0L,
  0x1p95L, 0x1p96L, 0x1p127L, -0x1p127L, 0x1p128L, 123456789.987654321L,
  255.9L, -128.5L, 127.5L, 4294967295.5L, -0.75L, LDBL_MAX, LDBL_MIN,
  LDBL_TRUE_MIN, 1e4000L, __builtin_infl(), -__builtin_infl(),
  __builtin_nanl(""), -__builtin_nanl("0x1234"),
};
static const double DBL_VALUES[] = {
  0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, -2.5, 255.9, 1e10, -1e10, 0x1p31,
  0x1p32, 0x1p63, -0x1p63, 0x1p64, 0x1.fffffffffffffp63, 0x1p65, 0x1p95,
  -0x1p95, 0x1p96, 0x1p126, 0x1p127, -0x1p127, 0x1.fffffffffffffp127, 0x1p128,
  1e30, -1e30, 1e-30, __builtin_inf(), -__builtin_inf(), __builtin_nan(""),
};
#define COUNT(array) (sizeof(array) / sizeof(array[0]))
static u128 LD[COUNT(LD_VALUES)];
static u128 DBL[COUNT(DBL_VALUES)];

static void initialize_inputs(void) {
  for (unsigned i = 0; i < COUNT(LD_VALUES); ++i) LD[i] = bits_f128(LD_VALUES[i]);
  for (unsigned i = 0; i < COUNT(DBL_VALUES); ++i) DBL[i] = bits_f64(DBL_VALUES[i]);
}

static unsigned long compared, failed;

static void check(const char *name, operation *expanded, operation *reference,
                  int (*precondition)(u128, u128), const u128 *inputs, unsigned count) {
  unsigned reported = 0;
  for (unsigned i = 0; i < count; ++i) {
    for (unsigned j = 0; j < count; ++j) {
      u128 a = inputs[i], b = inputs[j], actual = 0, expected = 0;
      if (!precondition(a, b)) continue;
      reference(a, b, &expected);
      expanded(a, b, &actual);
      ++compared;
      if (actual == expected) continue;
      ++failed;
      if (reported++ < 3)
        printf("MISMATCH %s a=%016llx%016llx b=%016llx%016llx got=%016llx%016llx want=%016llx%016llx\\n", name,
               (unsigned long long)(a >> 64), (unsigned long long)a, (unsigned long long)(b >> 64), (unsigned long long)b,
               (unsigned long long)(actual >> 64), (unsigned long long)actual,
               (unsigned long long)(expected >> 64), (unsigned long long)expected);
    }
  }
}
"""


def emit_harness(out):
    out.write(HARNESS_PRELUDE)
    for name, _, _, _, result, c_expr, pre in CASES:
        bits = {"f128": "bits_f128", "f64": "bits_f64", "f32": "bits_f32"}.get(
            result, "bits_int"
        )
        out.write(
            f"\noperation mlir_{name};\n"
            f"static void ref_{name}(u128 a, u128 b, u128 *out) {{ *out = {bits}({c_expr}); }}\n"
            f"static int pre_{name}(u128 a, u128 b) {{ return {pre}; }}\n"
        )
    out.write("\nint main(void) {\n  initialize_inputs();\n")
    for name, _, inputs, _, _, _, _ in CASES:
        out.write(
            f'  check("{name}", mlir_{name}, ref_{name}, pre_{name}, {inputs}, COUNT({inputs}));\n'
        )
    out.write(
        f'  printf("%lu comparisons over {len(CASES)} operations, %lu mismatches\\n", compared, failed);\n'
        "  return failed != 0;\n}\n"
    )


def main(mlir_path, harness_path):
    for width in (128, 96, 65):
        wide_int_cases(width)
    i128_structure_cases()
    f128_cases()
    with open(mlir_path, "w") as out:
        emit_mlir(out)
    with open(harness_path, "w") as out:
        emit_harness(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
