//===- HoistFromScfIf.cpp - Hoist pure ops from scf.if regions ------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass that hoists pure (side-effect-free) operations
// out of scf.if regions when all their operands are defined outside the region.
//
// Motivation: After wami-convert-memref lowers memref operations, address
// arithmetic (arith.constant, arith.muli, arith.addi) is generated inline
// inside each scf.if region. MLIR's CSE cannot merge across region boundaries
// and MLIR's LICM only scans direct children of scf.for body blocks. This
// pass exposes those redundancies by moving pure ops to the parent scope.
//
// This mirrors LLVM's LICM behavior: LLVM unconditionally hoists pure
// loop-invariant operations from conditional blocks without any cost model
// (see llvm/lib/Transforms/Scalar/LICM.cpp, the three-gate check:
// hasLoopInvariantOperands, canSinkOrHoistInst,
// isSafeToExecuteUnconditionally). LLVM can do this because its flat CFG makes
// all basic blocks visible to LICM. MLIR's structured scf.if regions hide
// operations, so we need this explicit hoisting pass. Any over-hoisting is
// cleaned up by control-flow-sink.
//
//===----------------------------------------------------------------------===//

#include "Transforms/TransformsPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_HOISTFROMSCFIF
#include "Transforms/TransformsPasses.h.inc"

/// Whether `op` or an op nested in it lowers to a WebAssembly truncation, which
/// traps on NaN and out-of-range inputs. MLIR deems these conversions pure
/// because they give poison instead.
static bool mayTrapInTruncation(Operation *op) {
  return op
      ->walk([](Operation *nested) {
        return isa<arith::FPToSIOp, arith::FPToUIOp>(nested)
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      })
      .wasInterrupted();
}

namespace {
struct HoistFromScfIf final : impl::HoistFromScfIfBase<HoistFromScfIf> {
  using HoistFromScfIfBase::HoistFromScfIfBase;

  void runOnOperation() override {
    // walk() uses post-order (innermost first), which is exactly the order we
    // want: hoist from inner scf.if first so that ops land in the outer
    // region, then hoist from outer scf.if to move them further out.
    SmallVector<scf::IfOp> ifOps;
    getOperation()->walk([&](scf::IfOp ifOp) { ifOps.push_back(ifOp); });

    // The scan of a region is not specific to loops. Purity includes
    // speculatability, which a division by an unknown value lacks.
    for (scf::IfOp ifOp : ifOps)
      moveLoopInvariantCode(
          {&ifOp.getThenRegion(), &ifOp.getElseRegion()},
          [](Value value, Region *region) {
            return !region->isAncestor(value.getParentRegion());
          },
          [](Operation *op, Region *) {
            return isPure(op) && !mayTrapInTruncation(op);
          },
          [&](Operation *op, Region *) { op->moveBefore(ifOp); });
  }
};
} // namespace

} // namespace mlir::transforms
