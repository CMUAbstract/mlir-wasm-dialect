//===- WAMILowerFrame.cpp - Stack frame lowering ----------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "WAMI/WAMIOps.h"
#include "WAMI/WAMIPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"

#include "llvm/Support/MathExtras.h"

namespace mlir::wami {

#define GEN_PASS_DEF_WAMILOWERFRAME
#include "WAMI/WAMIPasses.h.inc"

static constexpr uint64_t stackAlignment = 16;

namespace {

struct FrameLayout {
  uint64_t size = 0;
  uint64_t alignment = stackAlignment;
  SmallVector<uint64_t> slotOffsets;

  bool needsRealignment() const { return alignment > stackAlignment; }
};

} // namespace

static FrameLayout layOutSlots(ArrayRef<AllocaOp> slots) {
  FrameLayout layout;
  for (AllocaOp slot : slots) {
    layout.alignment = std::max(layout.alignment, slot.getAlignment());
    uint64_t offset = llvm::alignTo(layout.size, slot.getAlignment());
    layout.slotOffsets.push_back(offset);
    layout.size = offset + slot.getSize();
  }
  layout.size = llvm::alignTo(layout.size, layout.alignment);
  return layout;
}

static Value createI32Constant(OpBuilder &builder, Location loc,
                               uint64_t value) {
  return arith::ConstantOp::create(
      builder, loc,
      builder.getIntegerAttr(builder.getI32Type(),
                             APInt(32, value, /*isSigned=*/false,
                                   /*implicitTrunc=*/true)));
}

static Value createAlignDown(OpBuilder &builder, Location loc, Value address,
                             uint64_t alignment) {
  Value mask = createI32Constant(builder, loc, ~(alignment - 1));
  return arith::AndIOp::create(builder, loc, address, mask);
}

/// Moves the stack pointer down by `size` bytes, keeping it aligned to
/// `alignment`, and returns its new value.
static Value createStackAllocation(OpBuilder &builder, Location loc,
                                   Value stackPointer, Value size,
                                   uint64_t alignment) {
  Value allocation = arith::SubIOp::create(builder, loc, stackPointer, size);
  if (alignment > stackAlignment)
    allocation = createAlignDown(builder, loc, allocation, alignment);
  StackRestoreOp::create(builder, loc, allocation);
  return allocation;
}

namespace {

class FrameLowering {
public:
  explicit FrameLowering(func::FuncOp function) : function(function) {
    function.walk([&](Operation *op) {
      if (auto slot = dyn_cast<AllocaOp>(op))
        slots.push_back(slot);
      else if (auto allocation = dyn_cast<DynamicAllocaOp>(op))
        dynamicAllocations.push_back(allocation);
    });
  }

  LogicalResult run() {
    if (slots.empty() && dynamicAllocations.empty())
      return success();

    FrameLayout layout = layOutSlots(slots);
    if (!llvm::isInt<32>(layout.size))
      return function.emitError()
             << "stack frame of " << layout.size
             << " bytes does not fit in the 32-bit address space";

    Block &entry = function.getBody().front();
    OpBuilder builder(&entry, entry.begin());
    Location loc = function.getLoc();
    Value callerStackPointer = StackSaveOp::create(builder, loc);
    Value frameBase = callerStackPointer;
    if (layout.size != 0)
      frameBase = createStackAllocation(
          builder, loc, callerStackPointer,
          createI32Constant(builder, loc, layout.size), layout.alignment);

    for (auto [slot, offset] : llvm::zip_equal(slots, layout.slotOffsets))
      replaceWithFrameAddress(slot, frameBase, offset);
    for (DynamicAllocaOp allocation : dynamicAllocations)
      lowerDynamicAllocation(allocation);
    restoreStackPointerBeforeReturns(callerStackPointer);
    return success();
  }

private:
  static void replaceWithFrameAddress(AllocaOp slot, Value frameBase,
                                      uint64_t offset) {
    OpBuilder builder(slot);
    Value address = frameBase;
    if (offset != 0)
      address = arith::AddIOp::create(
          builder, slot.getLoc(), frameBase,
          createI32Constant(builder, slot.getLoc(), offset));
    slot.getResult().replaceAllUsesWith(address);
    slot.erase();
  }

  static void lowerDynamicAllocation(DynamicAllocaOp allocation) {
    OpBuilder builder(allocation);
    Location loc = allocation.getLoc();
    Value roundingBias = createI32Constant(builder, loc, stackAlignment - 1);
    Value biasedSize =
        arith::AddIOp::create(builder, loc, allocation.getSize(), roundingBias);
    Value roundedSize =
        createAlignDown(builder, loc, biasedSize, stackAlignment);
    Value stackPointer = StackSaveOp::create(builder, loc);
    Value address = createStackAllocation(
        builder, loc, stackPointer, roundedSize, allocation.getAlignment());
    allocation.getResult().replaceAllUsesWith(address);
    allocation.erase();
  }

  void restoreStackPointerBeforeReturns(Value callerStackPointer) {
    for (Block &block : function.getBody()) {
      auto returnOp = dyn_cast<func::ReturnOp>(block.getTerminator());
      if (!returnOp)
        continue;
      OpBuilder builder(returnOp);
      StackRestoreOp::create(builder, returnOp.getLoc(), callerStackPointer);
    }
  }

  func::FuncOp function;
  SmallVector<AllocaOp> slots;
  SmallVector<DynamicAllocaOp> dynamicAllocations;
};

struct WAMILowerFrame final : impl::WAMILowerFrameBase<WAMILowerFrame> {
  using WAMILowerFrameBase::WAMILowerFrameBase;

  void runOnOperation() override {
    func::FuncOp function = getOperation();
    if (function.isExternal())
      return;
    if (failed(FrameLowering(function).run()))
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::wami
