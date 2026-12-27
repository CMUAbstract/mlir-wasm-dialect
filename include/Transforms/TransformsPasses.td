//===- TransformsPasses.td - Dialect-independent passes -*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines dialect-independent transformation passes.
//
//===----------------------------------------------------------------------===//

#ifndef TRANSFORMS_PASSES
#define TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def StrengthReduce : Pass<"strength-reduce", "ModuleOp"> {
  let summary = "Strength-reduce induction variable multiplies in SCF loops";
  let description = [{
    Eliminates muli(cast(IV), K) and shli(cast(IV), N) patterns inside scf.for
    loops using two strategies:

    1. Bounds-based (preferred): Folds the multiply factor into the loop bounds,
       replacing lb/ub/step with lb*K/ub*K/step*K. Requires all candidates to
       share the same positive constant factor, a constant step, and the IV to
       have no surviving uses. A loop-invariant offset that remains, such as
       the base address of an array, is then added to the bounds as well.

    2. Accumulator-based (fallback): Converts each multiply into a loop-carried
       accumulator that increments by K*step each iteration. Handles multiple
       different factors in the same loop, factors only known at run time and
       cases where the IV is still alive.

    The bounds change only if range analysis proves that they do not wrap around
    in the 32 bits of a WebAssembly index. It assumes that memory from malloc
    ends at least 64KiB below 2GiB, which convert-to-wasmstack and the
    `wami compile` link step enforce with a maximum memory size.
  }];
  let dependentDialects = [
    "arith::ArithDialect",
    "scf::SCFDialect"
  ];
}

def ScfLoopUnroll : Pass<"scf-loop-unroll", "ModuleOp"> {
  let summary = "Unroll SCF for loops by a given factor";
  let description = [{
    Unrolls scf.for loops by the specified factor using MLIR's
    loopUnrollByFactor utility. This is equivalent to affine-loop-unroll
    but operates on SCF loops instead of affine loops.
  }];
  let options = [
    Option<"unrollFactor", "unroll-factor", "unsigned", "4",
           "Loop unroll factor">
  ];
  let dependentDialects = [
    "arith::ArithDialect",
    "scf::SCFDialect"
  ];
}

def AffinePromoteAccumulators : Pass<"affine-promote-accumulators", "func::FuncOp"> {
  let summary = "Promote affine load-accumulate-store patterns to iter_args";
  let description = [{
    Identifies loop-invariant affine.load/affine.store pairs inside affine.for
    loops where the store value depends on the load, and promotes them to
    iter_args. Uses affine dependence analysis to prove non-aliasing with
    other memory accesses in the loop.
  }];
  let dependentDialects = [
    "affine::AffineDialect"
  ];
}

def SimplifyRemainder : Pass<"simplify-remainder", "ModuleOp"> {
  let summary = "Simplify remainder operations using integer range analysis";
  let description = [{
    Simplifies remainder operations using MLIR's IntegerRangeAnalysis:
      remui(x, 2^k)      -> andi(x, 2^k - 1)     (always)
      remsi(x, 2^k)      -> andi(x, 2^k - 1)     (when x >= 0)
      remsi(x, N)         -> x                     (when 0 <= x < N)
      remsi(x, N)         -> select(x<N, x, x-N)  (when 0 <= x < 2N)
      remsi(x, N)         -> remui(x, N)           (when x >= 0)

    Leaves remainder by 1 untouched for existing constant-folding passes.
  }];
  let dependentDialects = ["arith::ArithDialect"];
}

def HoistFromScfIf : Pass<"hoist-from-scf-if", "ModuleOp"> {
  let summary = "Hoist pure operations out of scf.if regions";
  let description = [{
    Moves pure (side-effect-free and speculatable) operations that use no value
    defined in the scf.if region to before the scf.if in the parent block.
    Processes bottom-up (innermost scf.if first) to handle nesting.
    Exposes redundant computations to subsequent CSE and LICM.

    This mirrors what LLVM's LICM does unconditionally for pure arithmetic
    inside conditional blocks (llvm/lib/Transforms/Scalar/LICM.cpp). LLVM's
    flat CFG makes all basic blocks visible to loop-level LICM, but MLIR's
    structured scf.if regions hide operations from its LICM. This pass
    bridges that gap. Any over-hoisting can be cleaned up by control-flow-sink.
  }];
  let dependentDialects = ["scf::SCFDialect"];
}

def LoopAccumulatorPromotion : Pass<"promote-loop-accumulators", "ModuleOp"> {
  let summary = "Promote memory load-accumulate-store patterns to iter_args";
  let description = [{
    Detects load-accumulate-store patterns inside scf.for loops where a memref
    location is loaded, accumulated with an arithmetic operation, and stored
    back every iteration. Promotes such patterns to use iter_args, hoisting the
    initial load before the loop and the final store after the loop.
  }];
  let dependentDialects = [
    "arith::ArithDialect",
    "scf::SCFDialect",
    "memref::MemRefDialect"
  ];
}

def AffineSimplifyIf : Pass<"affine-simplify-if", "func::FuncOp"> {
  let summary = "Eliminate affine.if ops provably true/false from enclosing loop bounds";
  let description = [{
    For each affine.if, builds the iteration domain from enclosing affine.for
    loop bounds using Presburger arithmetic. If the domain implies the condition
    is always true, inlines the then-block. If always false, inlines the
    else-block (or deletes the op if no else).

    Skips affine.if ops that return results (would require yield merging).
  }];
  let dependentDialects = [
    "affine::AffineDialect"
  ];
}

def ReassociateReductions : Pass<"reassociate-reductions", "ModuleOp"> {
  let summary = "Restructure sequential reduction chains into balanced trees";
  let description = [{
    After loop unrolling, iter_arg reductions become left-folded sequential
    chains (e.g., max(max(max(acc, v0), v1), v2)). This pass restructures
    them into balanced trees (max(acc, max(max(v0, v1), max(v2, v3)))) to
    reduce loop-carried dependency depth from N to 1.
  }];
  let dependentDialects = ["arith::ArithDialect", "scf::SCFDialect"];
}

def ReassociateAdditions : Pass<"reassociate-additions", "ModuleOp"> {
  let summary = "Reassociate additions to expose common sub-expressions for CSE";
  let description = [{
    Flattens arbitrary-depth arith.addi trees into leaf terms, separates
    constants from non-constants, and rebuilds as (sum of non-constants) +
    combined_constant. When multiple addi ops inside a loop share the same
    non-constant terms (differing only in constants), a single shared anchor
    expression is built and each original is replaced with addi(anchor, const).

    This enables CSE to merge the shared anchors across addresses and allows
    downstream passes (e.g. WebAssembly offset folding) to absorb the constant
    offsets.
  }];
  let dependentDialects = [
    "arith::ArithDialect",
    "scf::SCFDialect"
  ];
}

def UbPoisonToZero : Pass<"ub-poison-to-zero", "ModuleOp"> {
  let summary = "Replace ub.poison by a zero constant of its type";
  let description = [{
    Replaces every ub.poison of integer, index or floating-point type by an
    arith.constant zero of the same type. Any value is a valid refinement of
    poison, so this is always sound; it frees later legalization passes and
    backends from having to model poison. Poison of any other type is an error.

    Run it after the canonicalization that follows lift-cf-to-scf: until then
    poison is what lets canonicalize drop the dead values the lift threads
    through region results.
  }];
  let dependentDialects = ["arith::ArithDialect"];
}

def ScfIndexSwitchToIf : Pass<"scf-index-switch-to-if", "ModuleOp"> {
  let summary = "Lower scf.index_switch to nested scf.if";
  let description = [{
    Rewrites a switch with few cases
      %r = scf.index_switch %flag -> T case 3 { A } case 7 { B } default { D }
    into
      %r = scf.if (%flag == 3) -> T { A } else {
             %n = scf.if (%flag == 7) -> T { B } else { D }
             scf.yield %n
           }
    Cases are tested in their textual order and the default region is the
    innermost else. A switch without cases is replaced by its default region.

    A switch with more than 8 cases becomes a binary search, whose nesting
    depth is logarithmic, if its flag has the form described below. For
    consecutive case values, a range check guards the search:
      %r = scf.if (%x - first <=u last - first) -> T { search } else { D }
    Otherwise the search ends with equality tests and also yields whether they
    failed:
      %n, %missed = search
      %r = scf.if %missed -> T { D } else { scf.yield %n }

    When the flag is `arith.index_castui %x : iN to index` with N <= 64 (the
    form lift-cf-to-scf produces), the comparisons are done on %x in iN, so no
    index-typed value is needed at run time. The cast zero-extends, hence a
    case value outside [0, 2^N) can never be selected and its region is
    dropped.
  }];
  let dependentDialects = ["arith::ArithDialect", "scf::SCFDialect"];
}

def LegalizeIntWidths : Pass<"legalize-int-widths", "ModuleOp"> {
  let summary = "Rewrite integers of unusual widths to i32/i64";
  let description = [{
    Rewrites every scalar integer type iN with 1 < N < 32 to i32 and with
    32 < N < 64 to i64. i1, i32, i64, wider integers, and integers nested in
    other types (vectors, memrefs, ...) are left alone.

    Invariant: a value of original type iN is held zero-extended in its
    container, i.e. all bits at positions >= N are zero. Operations whose
    result could violate the invariant are followed by a mask, and operations
    that interpret their operands as signed first sign-extend them inside the
    container. Unsigned consumers, equality, calls and control flow can
    therefore use the container value directly.

    Covered: arith (including the i1 forms a 0/1 representation gets wrong:
    addi/subi/muli/minsi/maxsi, signed cmpi, extsi, sitofp, index_cast,
    trunci and fptosi/fptoui to i1), math.ctlz/cttz/ctpop/absi, ub.poison,
    func.func/call/call_indirect/constant/return, cf branches and block
    arguments, scf.if/while/index_switch/execute_region and their
    terminators, wami.return, and wami.scalar_load/scalar_store of i8 and i16,
    which become wami.load `from i8|i16` and wami.store `to i8|i16`.

    Errors (the pass fails instead of guessing): narrow integers in the
    signature of a function that is not a private definition, since the
    extension of arguments and results is an ABI decision the frontend has to
    make; and any operation not listed above that still has a narrow integer
    operand, result or region argument.
  }];
  let dependentDialects = [
    "arith::ArithDialect",
    "cf::ControlFlowDialect",
    "func::FuncDialect",
    "math::MathDialect",
    "scf::SCFDialect",
    "ub::UBDialect",
    "wami::WAMIDialect"
  ];
}

def ExpandWideInts : Pass<"expand-wide-ints", "ModuleOp"> {
  let summary = "Expand integers of 65 to 128 bits into two i64 values";
  let description = [{
    Replaces every SSA value of an integer type iN with 64 < N <= 128 by two
    i64 values (lo, hi) in little-endian word order. For N < 128 the bits of
    `hi` above bit N - 64 are always zero. Integer types wider than 128 bits
    are an error.

    Handles function parameters (each becomes two i64 parameters lo, hi, which
    is the wasm32 C ABI for __int128), func.call and wami.call_indirect
    arguments, scf region results and block arguments, wami.scalar_load /
    wami.scalar_store (two i64 accesses at +0 and +8), ub.poison, and the
    arith / math integer operations. Function results of a wide type are an
    error: the C ABI returns them through memory.

    Multiplication, division, remainder, shifts by a non-constant amount and
    conversions from/to floating point call the compiler-rt builtins
    (__multi3, __divti3, __udivti3, __modti3, __umodti3, __ashlti3, __lshrti3,
    __ashrti3, __float[un]ti{sf,df,tf}, __fix[uns]{sf,df,tf}ti). Their
    declarations are added to the module on first use; results are returned
    through a 16-byte wami.alloca temporary.

    Requires structured control flow: run after lift-cf-to-scf. Works before
    or after expand-f128.
  }];
  let dependentDialects = [
    "arith::ArithDialect",
    "func::FuncDialect",
    "math::MathDialect",
    "scf::SCFDialect",
    "wami::WAMIDialect"
  ];
}

def ExpandF128 : Pass<"expand-f128", "ModuleOp"> {
  let summary = "Expand f128 values into two i64 values and soft-float calls";
  let description = [{
    Replaces every f128 SSA value by the two i64 words (lo, hi) of its IEEE
    binary128 bit pattern; the sign and exponent are in `hi`.

    Handles function parameters (two i64 parameters lo, hi, the wasm32 C ABI
    for long double), func.call and wami.call_indirect arguments, scf region
    results and block arguments, wami.scalar_load / wami.scalar_store, ub.poison
    and arith.select. Function results of type f128 are an error: the C ABI
    returns them through memory.

    Negation, absolute value, copysign and the NaN / infinity classification
    are expanded inline. Arithmetic, comparisons and conversions call the
    compiler-rt soft-float builtins (__addtf3, __eqtf2, __extenddftf2,
    __fixtfsi, ...) and the remaining math operations call the long double
    functions of the C library (sqrtl, fmal, ...). Declarations are added to
    the module on first use; f128 results are returned through a 16-byte
    wami.alloca temporary.

    Conversions and bitcasts between f128 and integers wider than 64 bits
    leave i128 operations behind for expand-wide-ints.

    Requires structured control flow: run after lift-cf-to-scf. Works before
    or after expand-wide-ints; running it first avoids round trips through
    memory for i128 <-> f128 conversions.
  }];
  let dependentDialects = [
    "arith::ArithDialect",
    "func::FuncDialect",
    "math::MathDialect",
    "scf::SCFDialect",
    "wami::WAMIDialect"
  ];
}

def LowerSetjmp : Pass<"lower-setjmp", "ModuleOp"> {
  let summary = "Lower setjmp and longjmp to WebAssembly exception handling";
  let description = [{
    Lowers calls of the C library functions setjmp and longjmp to the ABI
    clang uses for them on WebAssembly (`-mllvm -wasm-enable-sjlj`): longjmp
    becomes __wasm_longjmp, which throws an exception with the tag
    __c_longjmp, and setjmp records a label and the address of a stack slot
    with __wasm_setjmp. The program must be linked with wasi-libc's libsetjmp
    and can exchange jmp_bufs with code compiled by clang. Functions of the
    same name that the module defines itself are left alone.

    A function that calls setjmp is split. `@f.setjmp` receives the original
    blocks and can be entered at the return of any of its setjmp calls. `@f`
    calls it in a wami.try region. When it catches a longjmp to a jmp_buf
    filled by this invocation, it calls `@f.setjmp` again to continue after
    the setjmp call; any other longjmp is thrown again.

    All stack slots of the function, and the SSA values that are live across
    a setjmp call, live in the frame of `@f`. Every C variable therefore has
    the value it had when longjmp was called.

    Operates on unstructured control flow: run before lift-cf-to-scf.
  }];
  let dependentDialects = [
    "arith::ArithDialect",
    "cf::ControlFlowDialect",
    "func::FuncDialect",
    "ub::UBDialect",
    "wami::WAMIDialect"
  ];
}

def EraseUnreachableBlocks : Pass<"erase-unreachable-blocks"> {
  let summary = "Erase blocks that are unreachable from their region's entry";
  let description = [{
    Erases every block that no path from the entry block of its region
    reaches, in all regions nested under the operation the pass runs on,
    whatever dialect the enclosing operations belong to. Unreachable cycles
    and unreachable blocks that use values of reachable blocks are handled.

    lift-cf-to-scf rejects unreachable blocks, and dialect conversions never
    visit them, so this pass runs before both.
  }];
}

def FlattenEarlyReturns : Pass<"flatten-early-returns", "func::FuncOp"> {
  let summary = "Keep the code behind early returns from being nested";
  let description = [{
    lift-cf-to-scf gives a function a single exit, for which it nests the code
    behind each early return in one more scf.if. The nesting depth, and with it
    the compile time per operation, grows with the number of early returns.

    This pass replaces func.return at the end of an early return by wami.return,
    which exits from any depth, and a branch to the code behind the early
    return. The lift then builds
      scf.if %c { ... wami.return %x : i32 }
      rest
    An early return of a single block is put into this form directly.

    A return stays as it is if it ends every path of the function, if the other
    side of the branch returns right away too, or if it is the only way out of a
    loop.

    Run before lift-cf-to-scf.
  }];
  let dependentDialects = [
    "arith::ArithDialect",
    "cf::ControlFlowDialect",
    "scf::SCFDialect",
    "wami::WAMIDialect"
  ];
}

#endif // TRANSFORMS_PASSES
