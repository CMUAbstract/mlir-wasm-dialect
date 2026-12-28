"""MLIR pass pipelines used by ``wami compile`` and ``wami cc``."""

from __future__ import annotations

_ACCUMULATOR_PROMOTION = "affine-promote-accumulators"

# On affine.for / affine.load / affine.store. Accumulator promotion must
# precede unrolling for best pattern detection.
AFFINE_OPTS = (
    "affine-scalrep",
    _ACCUMULATOR_PROMOTION,
    "affine-simplify-if",
    "affine-loop-invariant-code-motion",
    "affine-loop-normalize",
)

# LLVM performs its own accumulator promotion.
LLVM_AFFINE_OPTS = tuple(p for p in AFFINE_OPTS if p != _ACCUMULATOR_PROMOTION)

# On scf.for / memref.load / memref.store.
POST_AFFINE_OPTS = (
    "symbol-dce",
    "canonicalize",
    "cse",
    "scf-loop-unroll{unroll-factor=4}",
    "reassociate-reductions",
)

# Run after each lowering phase.
OPT_CLEANUP = (
    "sccp",
    "loop-invariant-code-motion",
    "loop-invariant-subset-hoisting",
    "cse",
    "control-flow-sink",
)


def _on_functions(passes: tuple[str, ...]) -> str:
    return f"func.func({', '.join(passes)})"


# Standard MLIR -> optimized SCF/memref MLIR, including the custom passes
# (accumulator promotion, unrolling, reassociation) the WAMI path relies on.
WAMI_PREPROCESS = (
    "inline",
    "canonicalize",
    _on_functions(AFFINE_OPTS),
    "lower-affine",
    *POST_AFFINE_OPTS,
    *OPT_CLEANUP,
)

# Only lowers affine to SCF/memref and cleans up; the optimizations skipped
# here are ones LLVM duplicates.
LLVM_PREPROCESS = (
    "inline",
    "canonicalize",
    _on_functions(LLVM_AFFINE_OPTS),
    "lower-affine",
    "symbol-dce",
    "canonicalize",
    "cse",
)

LOWER_LIBM_MATH = "wami-lower-libm-math"

CORE_TO_WASMSTACK = (
    LOWER_LIBM_MATH,
    "wami-convert-scf",
    "wami-convert-arith",
    "wami-convert-math",
    "wami-convert-func",
    "reconcile-unrealized-casts",
    "convert-to-wasmstack",
    "verify-wasmstack",
)

WAMI_TO_WASMSTACK = (
    *WAMI_PREPROCESS,
    # Lower memref; address math is emitted as arith ops.
    "wami-convert-memref",
    "canonicalize",
    "hoist-from-scf-if",
    *OPT_CLEANUP,
    # Optimize address computations.
    "simplify-remainder",
    "strength-reduce",
    "loop-invariant-code-motion",
    "canonicalize",
    "cse",
    "reassociate-additions",
    "canonicalize",
    "loop-invariant-code-motion",
    "cse",
    *CORE_TO_WASMSTACK,
)

_ERASE_UNREACHABLE_BLOCKS = "erase-unreachable-blocks"

# Structured ClangIR -> one flat CFG per function. Allocas are hoisted first
# because a goto or a switch case may jump past a declaration, leaving its
# alloca in a block that no longer dominates the uses.
CIR_FLATTEN = (
    "cir-hoist-allocas",
    "cir-flatten-cfg",
    "cir-goto-solver",
    "cir-fold-empty-branches",
)

# Flat ClangIR -> the core contract: func, arith, math, cf and ub with linear
# memory expressed in the wami dialect. The conversion erases unreachable blocks
# itself: only after it has replaced label addresses by numbers may a block
# whose label has its address taken disappear.
CIR_TO_CORE = (
    *CIR_FLATTEN,
    "convert-cir-to-core",
)

# cf -> scf. The lift fails on unreachable blocks and leaves the function
# half-transformed. It nests the code behind each early return one level deeper,
# unless they are flattened before. The canonicalization after it removes most of
# the flag and poison traffic the lift introduces; control-flow-sink and
# remove-dead-values are left out on purpose: on the deep nests the lift builds
# from sequential early exits they take minutes or blow the IR up.
CORE_LIFT_TO_SCF = (
    _ERASE_UNREACHABLE_BLOCKS,
    _on_functions(("flatten-early-returns",)),
    "lift-cf-to-scf",
    "canonicalize",
)

# Removes every value type and construct WebAssembly lacks. The 1:N type
# expansions need structured control flow (branch operands only convert 1:1)
# and a poison-free input. f128 goes first: its conversions from and to wide
# integers leave i128 operations behind, which expand-wide-ints then removes
# without a round trip through memory. Narrow integers are legalized after
# both because the expansions still produce narrow values (truncations,
# carries, compares).
CORE_LEGALIZE_FOR_WASM = (
    "ub-poison-to-zero",
    "expand-f128",
    "expand-wide-ints",
    "legalize-int-widths",
    "scf-index-switch-to-if",
)

# setjmp needs a function that can be entered in the middle, which only a flat
# CFG can express; the lift then structures whatever comes out of it.
LOWER_SETJMP = "lower-setjmp"

LOWER_FRAME = _on_functions(("wami-lower-frame",))

# Lifted C code keeps many values in locals. Folding goes first: a local that
# holds one constant is only recognized while no other value shares its index.
# The result is verified again, because these passes change instructions that
# the first verification accepted.
REDUCE_LOCALS = (
    "fold-wasmstack-locals",
    "share-wasmstack-locals",
    "verify-wasmstack",
)

# The core contract (cf form) -> wasmstack. This is the backend half of the
# ClangIR pipeline and can be run on hand-written contract-level modules.
CORE_CONTRACT_TO_WASMSTACK = (
    LOWER_SETJMP,
    *CORE_LIFT_TO_SCF,
    *CORE_LEGALIZE_FOR_WASM,
    LOWER_FRAME,
    *CORE_TO_WASMSTACK,
    *REDUCE_LOCALS,
)

CIR_TO_WASMSTACK = (
    *CIR_TO_CORE,
    *CORE_CONTRACT_TO_WASMSTACK,
)

SCF_TO_LLVM_DIALECT = (
    "convert-scf-to-cf",
    "convert-arith-to-llvm{index-bitwidth=32}",
    "convert-func-to-llvm{index-bitwidth=32}",
    "memref-expand",
    "expand-strided-metadata",
    "finalize-memref-to-llvm{index-bitwidth=32}",
    "convert-cf-to-llvm{index-bitwidth=32}",
    "canonicalize",
    *OPT_CLEANUP,
    "convert-to-llvm",
    "reconcile-unrealized-casts",
    "canonicalize",
    *OPT_CLEANUP,
)


def builtin_module(passes: tuple[str, ...]) -> str:
    """Render passes as a ``--pass-pipeline`` argument value."""
    return f"builtin.module({', '.join(passes)})"
