// REQUIRES: wasi_exec
// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %expect_exit 0 %run_wasi %t.wasm

// One function per numeric instruction the stackifier accepts beyond the
// basic arithmetic set. __main_void exits with the 1-based index of the first
// instruction that computes a wrong value.

module {
  wasmssa.import_func "exit" from "env" as @exit : (i32) -> ()
  wasmssa.func @fail_if(%mismatch: !wasmssa<local ref to i32>, %id: !wasmssa<local ref to i32>) {
    %m = wasmssa.local_get %mismatch : !wasmssa<local ref to i32>
    wasmssa.if %m : {
      %code = wasmssa.local_get %id : !wasmssa<local ref to i32>
      wasmssa.call @exit(%code) : (i32) -> ()
      wasmssa.block_return
    } > ^done
  ^done:
    wasmssa.return
  }
  wasmssa.func @extend8(%p: !wasmssa<local ref to i32>) -> i32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i32>
    %r = wasmssa.extend 8 low bits from %a : i32
    wasmssa.return %r : i32
  }
  wasmssa.func @extend16(%p: !wasmssa<local ref to i32>) -> i32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i32>
    %r = wasmssa.extend 16 low bits from %a : i32
    wasmssa.return %r : i32
  }
  wasmssa.func @extend8_64(%p: !wasmssa<local ref to i64>) -> i64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i64>
    %r = wasmssa.extend 8 low bits from %a : i64
    wasmssa.return %r : i64
  }
  wasmssa.func @extend16_64(%p: !wasmssa<local ref to i64>) -> i64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i64>
    %r = wasmssa.extend 16 low bits from %a : i64
    wasmssa.return %r : i64
  }
  wasmssa.func @extend32_64(%p: !wasmssa<local ref to i64>) -> i64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i64>
    %r = wasmssa.extend 32 low bits from %a : i64
    wasmssa.return %r : i64
  }
  wasmssa.func @bits_of_f32(%p: !wasmssa<local ref to f32>) -> i32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f32>
    %r = wasmssa.reinterpret %a : f32 as i32
    wasmssa.return %r : i32
  }
  wasmssa.func @bits_of_f64(%p: !wasmssa<local ref to f64>) -> i64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f64>
    %r = wasmssa.reinterpret %a : f64 as i64
    wasmssa.return %r : i64
  }
  wasmssa.func @f32_of_bits(%p: !wasmssa<local ref to i32>) -> f32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i32>
    %r = wasmssa.reinterpret %a : i32 as f32
    wasmssa.return %r : f32
  }
  wasmssa.func @f64_of_bits(%p: !wasmssa<local ref to i64>) -> f64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i64>
    %r = wasmssa.reinterpret %a : i64 as f64
    wasmssa.return %r : f64
  }
  wasmssa.func @trunc_trap_s(%p: !wasmssa<local ref to f64>) -> i32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f64>
    %r = wasmssa.trunc_si %a : f64 to i32
    wasmssa.return %r : i32
  }
  wasmssa.func @trunc_trap_u(%p: !wasmssa<local ref to f32>) -> i64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f32>
    %r = wasmssa.trunc_ui %a : f32 to i64
    wasmssa.return %r : i64
  }
  wasmssa.func @trunc_sat_s(%p: !wasmssa<local ref to f64>) -> i32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f64>
    %r = wasmssa.trunc_sat_si %a : f64 to i32
    wasmssa.return %r : i32
  }
  wasmssa.func @trunc_sat_u(%p: !wasmssa<local ref to f32>) -> i32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f32>
    %r = wasmssa.trunc_sat_ui %a : f32 to i32
    wasmssa.return %r : i32
  }
  wasmssa.func @trunc_sat_s64(%p: !wasmssa<local ref to f32>) -> i64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f32>
    %r = wasmssa.trunc_sat_si %a : f32 to i64
    wasmssa.return %r : i64
  }
  wasmssa.func @nearest(%p: !wasmssa<local ref to f64>) -> f64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f64>
    %r = wasmssa.nearest %a : f64
    wasmssa.return %r : f64
  }
  wasmssa.func @ceil(%p: !wasmssa<local ref to f32>) -> f32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f32>
    %r = wasmssa.ceil %a : f32
    wasmssa.return %r : f32
  }
  wasmssa.func @floor(%p: !wasmssa<local ref to f64>) -> f64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f64>
    %r = wasmssa.floor %a : f64
    wasmssa.return %r : f64
  }
  wasmssa.func @trunc(%p: !wasmssa<local ref to f64>) -> f64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f64>
    %r = wasmssa.trunc %a : f64
    wasmssa.return %r : f64
  }
  wasmssa.func @abs(%p: !wasmssa<local ref to f32>) -> f32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f32>
    %r = wasmssa.abs %a : f32
    wasmssa.return %r : f32
  }
  wasmssa.func @clz(%p: !wasmssa<local ref to i32>) -> i32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i32>
    %r = wasmssa.clz %a : i32
    wasmssa.return %r : i32
  }
  wasmssa.func @ctz(%p: !wasmssa<local ref to i64>) -> i64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i64>
    %r = wasmssa.ctz %a : i64
    wasmssa.return %r : i64
  }
  wasmssa.func @popcnt(%p: !wasmssa<local ref to i32>) -> i32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i32>
    %r = wasmssa.popcnt %a : i32
    wasmssa.return %r : i32
  }
  wasmssa.func @float_const_bits(%p: !wasmssa<local ref to f32>) -> i32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f32>
    %r = wasmssa.reinterpret %a : f32 as i32
    wasmssa.return %r : i32
  }
  wasmssa.func @copysign(%p: !wasmssa<local ref to f64>, %q: !wasmssa<local ref to f64>) -> f64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f64>
    %b = wasmssa.local_get %q : !wasmssa<local ref to f64>
    %r = wasmssa.copysign %a %b : f64
    wasmssa.return %r : f64
  }
  wasmssa.func @fmin(%p: !wasmssa<local ref to f32>, %q: !wasmssa<local ref to f32>) -> f32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f32>
    %b = wasmssa.local_get %q : !wasmssa<local ref to f32>
    %r = wasmssa.min %a %b : f32
    wasmssa.return %r : f32
  }
  wasmssa.func @fmax(%p: !wasmssa<local ref to f64>, %q: !wasmssa<local ref to f64>) -> f64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f64>
    %b = wasmssa.local_get %q : !wasmssa<local ref to f64>
    %r = wasmssa.max %a %b : f64
    wasmssa.return %r : f64
  }
  wasmssa.func @rotl(%p: !wasmssa<local ref to i32>, %q: !wasmssa<local ref to i32>) -> i32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i32>
    %b = wasmssa.local_get %q : !wasmssa<local ref to i32>
    %r = wasmssa.rotl %a by %b bits : i32
    wasmssa.return %r : i32
  }
  wasmssa.func @rotr(%p: !wasmssa<local ref to i64>, %q: !wasmssa<local ref to i64>) -> i64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i64>
    %b = wasmssa.local_get %q : !wasmssa<local ref to i64>
    %r = wasmssa.rotr %a by %b bits : i64
    wasmssa.return %r : i64
  }
  wasmssa.func @__main_void() -> i32 {
    %arg1 = wasmssa.const 384 : i32
    %got1 = wasmssa.call @extend8(%arg1) : (i32) -> i32
    %want1 = wasmssa.const -128 : i32
    %ne1 = wasmssa.ne %got1 %want1 : i32 -> i32
    %id1 = wasmssa.const 1 : i32
    wasmssa.call @fail_if(%ne1, %id1) : (i32, i32) -> ()
    %arg2 = wasmssa.const 98304 : i32
    %got2 = wasmssa.call @extend16(%arg2) : (i32) -> i32
    %want2 = wasmssa.const -32768 : i32
    %ne2 = wasmssa.ne %got2 %want2 : i32 -> i32
    %id2 = wasmssa.const 2 : i32
    wasmssa.call @fail_if(%ne2, %id2) : (i32, i32) -> ()
    %arg3 = wasmssa.const 255 : i64
    %got3 = wasmssa.call @extend8_64(%arg3) : (i64) -> i64
    %want3 = wasmssa.const -1 : i64
    %ne3 = wasmssa.ne %got3 %want3 : i64 -> i32
    %id3 = wasmssa.const 3 : i32
    wasmssa.call @fail_if(%ne3, %id3) : (i32, i32) -> ()
    %arg4 = wasmssa.const 65534 : i64
    %got4 = wasmssa.call @extend16_64(%arg4) : (i64) -> i64
    %want4 = wasmssa.const -2 : i64
    %ne4 = wasmssa.ne %got4 %want4 : i64 -> i32
    %id4 = wasmssa.const 4 : i32
    wasmssa.call @fail_if(%ne4, %id4) : (i32, i32) -> ()
    %arg5 = wasmssa.const 4294967293 : i64
    %got5 = wasmssa.call @extend32_64(%arg5) : (i64) -> i64
    %want5 = wasmssa.const -3 : i64
    %ne5 = wasmssa.ne %got5 %want5 : i64 -> i32
    %id5 = wasmssa.const 5 : i32
    wasmssa.call @fail_if(%ne5, %id5) : (i32, i32) -> ()
    %arg6 = wasmssa.const 1.0 : f32
    %got6 = wasmssa.call @bits_of_f32(%arg6) : (f32) -> i32
    %want6 = wasmssa.const 1065353216 : i32
    %ne6 = wasmssa.ne %got6 %want6 : i32 -> i32
    %id6 = wasmssa.const 6 : i32
    wasmssa.call @fail_if(%ne6, %id6) : (i32, i32) -> ()
    %arg7 = wasmssa.const -2.0 : f64
    %got7 = wasmssa.call @bits_of_f64(%arg7) : (f64) -> i64
    %want7 = wasmssa.const -4611686018427387904 : i64
    %ne7 = wasmssa.ne %got7 %want7 : i64 -> i32
    %id7 = wasmssa.const 7 : i32
    wasmssa.call @fail_if(%ne7, %id7) : (i32, i32) -> ()
    %arg8 = wasmssa.const 1073741824 : i32
    %got8 = wasmssa.call @f32_of_bits(%arg8) : (i32) -> f32
    %want8 = wasmssa.const 2.0 : f32
    %ne8 = wasmssa.ne %got8 %want8 : f32 -> i32
    %id8 = wasmssa.const 8 : i32
    wasmssa.call @fail_if(%ne8, %id8) : (i32, i32) -> ()
    %arg9 = wasmssa.const 4602678819172646912 : i64
    %got9 = wasmssa.call @f64_of_bits(%arg9) : (i64) -> f64
    %want9 = wasmssa.const 0.5 : f64
    %ne9 = wasmssa.ne %got9 %want9 : f64 -> i32
    %id9 = wasmssa.const 9 : i32
    wasmssa.call @fail_if(%ne9, %id9) : (i32, i32) -> ()
    %arg10 = wasmssa.const -7.9 : f64
    %got10 = wasmssa.call @trunc_trap_s(%arg10) : (f64) -> i32
    %want10 = wasmssa.const -7 : i32
    %ne10 = wasmssa.ne %got10 %want10 : i32 -> i32
    %id10 = wasmssa.const 10 : i32
    wasmssa.call @fail_if(%ne10, %id10) : (i32, i32) -> ()
    %arg11 = wasmssa.const 4294967296.0 : f32
    %got11 = wasmssa.call @trunc_trap_u(%arg11) : (f32) -> i64
    %want11 = wasmssa.const 4294967296 : i64
    %ne11 = wasmssa.ne %got11 %want11 : i64 -> i32
    %id11 = wasmssa.const 11 : i32
    wasmssa.call @fail_if(%ne11, %id11) : (i32, i32) -> ()
    %arg12 = wasmssa.const 1.0e+30 : f64
    %got12 = wasmssa.call @trunc_sat_s(%arg12) : (f64) -> i32
    %want12 = wasmssa.const 2147483647 : i32
    %ne12 = wasmssa.ne %got12 %want12 : i32 -> i32
    %id12 = wasmssa.const 12 : i32
    wasmssa.call @fail_if(%ne12, %id12) : (i32, i32) -> ()
    %arg13 = wasmssa.const -5.0 : f32
    %got13 = wasmssa.call @trunc_sat_u(%arg13) : (f32) -> i32
    %want13 = wasmssa.const 0 : i32
    %ne13 = wasmssa.ne %got13 %want13 : i32 -> i32
    %id13 = wasmssa.const 13 : i32
    wasmssa.call @fail_if(%ne13, %id13) : (i32, i32) -> ()
    %arg14 = wasmssa.const -1.0e+30 : f32
    %got14 = wasmssa.call @trunc_sat_s64(%arg14) : (f32) -> i64
    %want14 = wasmssa.const -9223372036854775808 : i64
    %ne14 = wasmssa.ne %got14 %want14 : i64 -> i32
    %id14 = wasmssa.const 14 : i32
    wasmssa.call @fail_if(%ne14, %id14) : (i32, i32) -> ()
    %arg15 = wasmssa.const 2.5 : f64
    %got15 = wasmssa.call @nearest(%arg15) : (f64) -> f64
    %want15 = wasmssa.const 2.0 : f64
    %ne15 = wasmssa.ne %got15 %want15 : f64 -> i32
    %id15 = wasmssa.const 15 : i32
    wasmssa.call @fail_if(%ne15, %id15) : (i32, i32) -> ()
    %arg16 = wasmssa.const 2.25 : f32
    %got16 = wasmssa.call @ceil(%arg16) : (f32) -> f32
    %want16 = wasmssa.const 3.0 : f32
    %ne16 = wasmssa.ne %got16 %want16 : f32 -> i32
    %id16 = wasmssa.const 16 : i32
    wasmssa.call @fail_if(%ne16, %id16) : (i32, i32) -> ()
    %arg17 = wasmssa.const -2.25 : f64
    %got17 = wasmssa.call @floor(%arg17) : (f64) -> f64
    %want17 = wasmssa.const -3.0 : f64
    %ne17 = wasmssa.ne %got17 %want17 : f64 -> i32
    %id17 = wasmssa.const 17 : i32
    wasmssa.call @fail_if(%ne17, %id17) : (i32, i32) -> ()
    %arg18 = wasmssa.const -2.75 : f64
    %got18 = wasmssa.call @trunc(%arg18) : (f64) -> f64
    %want18 = wasmssa.const -2.0 : f64
    %ne18 = wasmssa.ne %got18 %want18 : f64 -> i32
    %id18 = wasmssa.const 18 : i32
    wasmssa.call @fail_if(%ne18, %id18) : (i32, i32) -> ()
    %arg19 = wasmssa.const -2.75 : f32
    %got19 = wasmssa.call @abs(%arg19) : (f32) -> f32
    %want19 = wasmssa.const 2.75 : f32
    %ne19 = wasmssa.ne %got19 %want19 : f32 -> i32
    %id19 = wasmssa.const 19 : i32
    wasmssa.call @fail_if(%ne19, %id19) : (i32, i32) -> ()
    %arg20 = wasmssa.const 1 : i32
    %got20 = wasmssa.call @clz(%arg20) : (i32) -> i32
    %want20 = wasmssa.const 31 : i32
    %ne20 = wasmssa.ne %got20 %want20 : i32 -> i32
    %id20 = wasmssa.const 20 : i32
    wasmssa.call @fail_if(%ne20, %id20) : (i32, i32) -> ()
    %arg21 = wasmssa.const 4294967296 : i64
    %got21 = wasmssa.call @ctz(%arg21) : (i64) -> i64
    %want21 = wasmssa.const 32 : i64
    %ne21 = wasmssa.ne %got21 %want21 : i64 -> i32
    %id21 = wasmssa.const 21 : i32
    wasmssa.call @fail_if(%ne21, %id21) : (i32, i32) -> ()
    %arg22 = wasmssa.const 255 : i32
    %got22 = wasmssa.call @popcnt(%arg22) : (i32) -> i32
    %want22 = wasmssa.const 8 : i32
    %ne22 = wasmssa.ne %got22 %want22 : i32 -> i32
    %id22 = wasmssa.const 22 : i32
    wasmssa.call @fail_if(%ne22, %id22) : (i32, i32) -> ()
    %arg23 = wasmssa.const 0.1 : f32
    %got23 = wasmssa.call @float_const_bits(%arg23) : (f32) -> i32
    %want23 = wasmssa.const 1036831949 : i32
    %ne23 = wasmssa.ne %got23 %want23 : i32 -> i32
    %id23 = wasmssa.const 23 : i32
    wasmssa.call @fail_if(%ne23, %id23) : (i32, i32) -> ()
    %lhs24 = wasmssa.const 3.0 : f64
    %rhs24 = wasmssa.const -0.0 : f64
    %got24 = wasmssa.call @copysign(%lhs24, %rhs24) : (f64, f64) -> f64
    %want24 = wasmssa.const -3.0 : f64
    %ne24 = wasmssa.ne %got24 %want24 : f64 -> i32
    %id24 = wasmssa.const 24 : i32
    wasmssa.call @fail_if(%ne24, %id24) : (i32, i32) -> ()
    %lhs25 = wasmssa.const 3.0 : f32
    %rhs25 = wasmssa.const -4.0 : f32
    %got25 = wasmssa.call @fmin(%lhs25, %rhs25) : (f32, f32) -> f32
    %want25 = wasmssa.const -4.0 : f32
    %ne25 = wasmssa.ne %got25 %want25 : f32 -> i32
    %id25 = wasmssa.const 25 : i32
    wasmssa.call @fail_if(%ne25, %id25) : (i32, i32) -> ()
    %lhs26 = wasmssa.const 3.0 : f64
    %rhs26 = wasmssa.const -4.0 : f64
    %got26 = wasmssa.call @fmax(%lhs26, %rhs26) : (f64, f64) -> f64
    %want26 = wasmssa.const 3.0 : f64
    %ne26 = wasmssa.ne %got26 %want26 : f64 -> i32
    %id26 = wasmssa.const 26 : i32
    wasmssa.call @fail_if(%ne26, %id26) : (i32, i32) -> ()
    %lhs27 = wasmssa.const -2147483647 : i32
    %rhs27 = wasmssa.const 1 : i32
    %got27 = wasmssa.call @rotl(%lhs27, %rhs27) : (i32, i32) -> i32
    %want27 = wasmssa.const 3 : i32
    %ne27 = wasmssa.ne %got27 %want27 : i32 -> i32
    %id27 = wasmssa.const 27 : i32
    wasmssa.call @fail_if(%ne27, %id27) : (i32, i32) -> ()
    %lhs28 = wasmssa.const 1 : i64
    %rhs28 = wasmssa.const 1 : i64
    %got28 = wasmssa.call @rotr(%lhs28, %rhs28) : (i64, i64) -> i64
    %want28 = wasmssa.const -9223372036854775808 : i64
    %ne28 = wasmssa.ne %got28 %want28 : i64 -> i32
    %id28 = wasmssa.const 28 : i32
    wasmssa.call @fail_if(%ne28, %id28) : (i32, i32) -> ()
    %cond = wasmssa.const 0 : i32
    %ten = wasmssa.const 10 : i64
    %twenty = wasmssa.const 20 : i64
    %picked = wasmssa.select %cond, %ten, %twenty : i64
    %ne29 = wasmssa.ne %picked %twenty : i64 -> i32
    %id29 = wasmssa.const 29 : i32
    wasmssa.call @fail_if(%ne29, %id29) : (i32, i32) -> ()
    %ok = wasmssa.const 0 : i32
    wasmssa.return %ok : i32
  }
}
