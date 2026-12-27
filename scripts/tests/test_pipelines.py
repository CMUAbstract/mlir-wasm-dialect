"""Unit tests for the MLIR pass pipelines."""

from __future__ import annotations

import pytest
from wami import pipelines

pytestmark = pytest.mark.unit


def test_llvm_affine_opts_are_wami_affine_opts_without_accumulator_promotion():
    assert set(pipelines.AFFINE_OPTS) - set(pipelines.LLVM_AFFINE_OPTS) == {
        "affine-promote-accumulators"
    }


def test_accumulator_promotion_precedes_unrolling():
    rendered = pipelines.builtin_module(pipelines.WAMI_PREPROCESS)
    assert rendered.index("affine-promote-accumulators") < rendered.index(
        "scf-loop-unroll"
    )


def test_builtin_module_nests_function_passes():
    assert pipelines.builtin_module(pipelines.LLVM_PREPROCESS) == (
        "builtin.module(inline, canonicalize, "
        "func.func(affine-scalrep, affine-simplify-if, "
        "affine-loop-invariant-code-motion, affine-loop-normalize), "
        "lower-affine, symbol-dce, canonicalize, cse)"
    )


def test_wami_pipeline_ends_with_verified_wasmstack():
    assert pipelines.WAMI_TO_WASMSTACK[-2:] == (
        "convert-to-wasmstack",
        "verify-wasmstack",
    )


def test_cir_pipeline_verifies_wasmstack_before_and_after_reducing_locals():
    assert pipelines.CIR_TO_WASMSTACK[-5:] == (
        "convert-to-wasmstack",
        "verify-wasmstack",
        "fold-wasmstack-locals",
        "share-wasmstack-locals",
        "verify-wasmstack",
    )


def test_cir_pipeline_shares_the_core_lowering_of_the_wami_pipeline():
    shared = pipelines.CORE_TO_WASMSTACK

    assert pipelines.WAMI_TO_WASMSTACK[-len(shared) :] == shared
    assert pipelines.CIR_TO_WASMSTACK[-len(shared) - 3 : -3] == shared


def test_wami_pipeline_accepts_math_that_needs_the_c_library():
    passes = pipelines.WAMI_TO_WASMSTACK

    assert passes.index("wami-lower-libm-math") < passes.index("wami-convert-math")


def test_cir_control_flow_is_flattened_before_conversion_and_structured_after():
    passes = pipelines.CIR_TO_WASMSTACK

    assert (
        passes.index("cir-flatten-cfg")
        < passes.index("cir-goto-solver")
        < passes.index("convert-cir-to-core")
        < passes.index("lift-cf-to-scf")
        < passes.index("wami-convert-scf")
    )


def test_cir_allocas_are_hoisted_before_gotos_can_jump_past_them():
    passes = pipelines.CIR_TO_WASMSTACK

    assert passes.index("cir-hoist-allocas") < passes.index("cir-flatten-cfg")


def test_only_flattening_separates_erasing_unreachable_blocks_from_the_lift():
    passes = pipelines.CIR_TO_WASMSTACK

    lift = passes.index("lift-cf-to-scf")
    assert passes[lift - 2 : lift] == (
        "erase-unreachable-blocks",
        "func.func(flatten-early-returns)",
    )


def test_blocks_survive_until_the_conversion_has_lowered_label_addresses():
    passes = pipelines.CIR_TO_WASMSTACK

    assert (
        "erase-unreachable-blocks" not in passes[: passes.index("convert-cir-to-core")]
    )


def test_lifted_code_is_canonicalized_before_poison_is_given_a_value():
    passes = pipelines.CIR_TO_WASMSTACK

    assert passes[passes.index("lift-cf-to-scf") + 1] == "canonicalize"
    assert passes.index("canonicalize") < passes.index("ub-poison-to-zero")


@pytest.mark.parametrize("expansion", ["expand-wide-ints", "expand-f128"])
def test_one_to_many_type_expansions_see_structured_poison_free_code(expansion):
    passes = pipelines.CIR_TO_WASMSTACK

    assert (
        passes.index("lift-cf-to-scf")
        < passes.index("ub-poison-to-zero")
        < passes.index(expansion)
        < passes.index("legalize-int-widths")
    )


def test_switch_becomes_conditionals_once_its_scrutinee_type_is_legal():
    passes = pipelines.CIR_TO_WASMSTACK

    assert (
        passes.index("legalize-int-widths")
        < passes.index("scf-index-switch-to-if")
        < passes.index("wami-convert-scf")
    )


def test_stack_frames_are_lowered_before_the_wami_conversions():
    passes = pipelines.CIR_TO_WASMSTACK

    assert (
        passes.index("scf-index-switch-to-if")
        < passes.index(pipelines.LOWER_FRAME)
        < passes.index("wami-convert-scf")
    )


def test_f128_is_expanded_before_the_wide_integers_its_conversions_produce():
    passes = pipelines.CIR_TO_WASMSTACK

    assert passes.index("expand-f128") < passes.index("expand-wide-ints")


def test_frame_lowering_is_nested_on_functions():
    assert pipelines.LOWER_FRAME == "func.func(wami-lower-frame)"


def test_core_contract_pipeline_is_the_backend_half_of_the_cir_pipeline():
    backend = pipelines.CORE_CONTRACT_TO_WASMSTACK

    assert pipelines.CIR_TO_WASMSTACK == (*pipelines.CIR_TO_CORE, *backend)
    assert pipelines.builtin_module(backend) == (
        "builtin.module(lower-setjmp, "
        "erase-unreachable-blocks, func.func(flatten-early-returns), "
        "lift-cf-to-scf, canonicalize, "
        "ub-poison-to-zero, expand-f128, expand-wide-ints, legalize-int-widths, "
        "scf-index-switch-to-if, func.func(wami-lower-frame), wami-lower-libm-math, "
        "wami-convert-scf, wami-convert-arith, wami-convert-math, "
        "wami-convert-func, reconcile-unrealized-casts, "
        "convert-to-wasmstack, verify-wasmstack, "
        "fold-wasmstack-locals, share-wasmstack-locals, verify-wasmstack)"
    )


@pytest.mark.parametrize("cleanup", ["control-flow-sink", "remove-dead-values"])
def test_cir_pipeline_avoids_cleanups_that_explode_on_deeply_nested_lifted_code(
    cleanup,
):
    assert cleanup not in pipelines.CIR_TO_WASMSTACK


def test_cir_pipeline_is_the_documented_pass_sequence():
    assert pipelines.builtin_module(pipelines.CIR_TO_WASMSTACK) == (
        "builtin.module("
        "cir-hoist-allocas, cir-flatten-cfg, cir-goto-solver, "
        "cir-fold-empty-branches, convert-cir-to-core, "
        "lower-setjmp, "
        "erase-unreachable-blocks, func.func(flatten-early-returns), "
        "lift-cf-to-scf, canonicalize, "
        "ub-poison-to-zero, expand-f128, expand-wide-ints, legalize-int-widths, "
        "scf-index-switch-to-if, func.func(wami-lower-frame), wami-lower-libm-math, "
        "wami-convert-scf, wami-convert-arith, wami-convert-math, "
        "wami-convert-func, reconcile-unrealized-casts, "
        "convert-to-wasmstack, verify-wasmstack, "
        "fold-wasmstack-locals, share-wasmstack-locals, verify-wasmstack)"
    )
