//===- CIRConvertVarArgs.cpp - ClangIR variadic arguments -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// In the wasm32 C ABI the caller stores the variadic arguments in a buffer and
// passes its address as one extra trailing parameter; a va_list is a cursor
// into that buffer.
//
//===----------------------------------------------------------------------===//

#include "CIRConvertVarArgs.h"
#include "../ConversionSupport/ConversionUtils.h"
#include "../ConversionSupport/MemoryAccess.h"
#include "../ConversionSupport/PassedValues.h"
#include "../Diagnostics.h"
#include "CIRConversionPatterns.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "llvm/Support/MathExtras.h"

namespace mlir::cirtocore {

static constexpr uint64_t minimumSlotAlignment = 4;
/// Integers of more than 64 bits are stored as two of 64 bits.
static constexpr uint64_t minimumWideIntegerAlignment = 8;
static constexpr uint64_t minimumBufferAlignment = 16;

namespace {
struct SlotLayout {
  uint64_t size;
  uint64_t alignment;
};
} // namespace

/// A slot holds one wasm-level value and is aligned to its size, with two
/// exceptions, because `va_arg` of clang goes by the C type. A vector lies in
/// its slot as it does elsewhere in memory. A `_BitInt` of more than 64 bits is
/// only aligned to 8 bytes, unlike an `__int128`.
static SlotLayout getSlotLayout(CIRLayout &layout,
                                const ValuePassing &passing) {
  if (passing.kind == PassingKind::Lanes)
    return {
        llvm::alignTo(layout.sizeOf(passing.sourceType), minimumSlotAlignment),
        std::max(layout.alignOf(passing.sourceType), minimumSlotAlignment)};
  uint64_t size = passing.abiType.getIntOrFloatBitWidth() / 8;
  if (passing.abiType.isInteger(128))
    return {size, std::max(layout.alignOf(passing.sourceType),
                           minimumWideIntegerAlignment)};
  return {size, size};
}

FailureOr<Value> createVariadicBuffer(ConversionContext &context,
                                      OpBuilder &builder, Location loc,
                                      TypeRange types, ValueRange arguments) {
  struct Slot {
    uint64_t offset;
    ValuePassing passing;
    Value argument;
  };
  SmallVector<Slot> slots;
  uint64_t bufferSize = 0;
  uint64_t bufferAlignment = minimumBufferAlignment;
  for (auto [type, argument] : llvm::zip_equal(types, arguments)) {
    FailureOr<ValuePassing> passing =
        context.getABI().classifyVariadicArgument(type, loc);
    if (failed(passing))
      return failure();
    if (passing->kind == PassingKind::Ignore)
      continue;
    SlotLayout slot = getSlotLayout(context.getLayout(), *passing);
    uint64_t offset = llvm::alignTo(bufferSize, slot.alignment);
    slots.push_back({offset, *passing, argument});
    bufferSize = offset + slot.size;
    bufferAlignment = std::max(bufferAlignment, slot.alignment);
  }
  if (slots.empty())
    return createAddressConstant(builder, loc, 0);

  Value buffer =
      wami::AllocaOp::create(builder, loc, bufferSize, bufferAlignment);
  for (const auto &[offset, passing, argument] : slots) {
    Value address = offsetAddress(builder, loc, buffer, offset);
    if (passing.kind == PassingKind::Lanes) {
      copyObject(context, builder, loc, passing.sourceType, address, argument);
      continue;
    }
    FailureOr<SmallVector<Value>> passed =
        createPassedValues(context, builder, loc, passing, argument);
    if (failed(passed))
      return failure();
    wami::createStore(builder, loc, address, passed->front());
  }
  return buffer;
}

static Value loadCursor(OpBuilder &builder, Location loc, Value list) {
  return wami::LoadOp::create(
      builder, loc, CIRToCoreTypeConverter::getAddressType(list.getContext()),
      list);
}

/// Moves the cursor in `list` past the next slot and returns the address of
/// that slot.
static Value advanceCursor(OpBuilder &builder, Location loc, Value list,
                           const SlotLayout &layout) {
  Value slot = loadCursor(builder, loc, list);
  if (layout.alignment > minimumSlotAlignment) {
    slot = offsetAddress(builder, loc, slot, layout.alignment - 1);
    Value mask = createAddressConstant(builder, loc, -layout.alignment);
    slot = arith::AndIOp::create(builder, loc, slot, mask);
  }
  Value nextSlot = offsetAddress(builder, loc, slot, layout.size);
  wami::StoreOp::create(builder, loc, list, nextSlot);
  return slot;
}

namespace {

struct VAStartOpLowering : CIRToCorePattern<cir::VAStartOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VAStartOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto function = op->getParentOfType<func::FuncOp>();
    if (!context.getSignature(function).isVariadic)
      return unsupported(op.getLoc(), "va_start in a function without "
                                      "variadic arguments");
    Value buffer = function.getArguments().back();
    rewriter.replaceOpWithNewOp<wami::StoreOp>(op, adaptor.getArgList(),
                                               buffer);
    return success();
  }
};

struct VACopyOpLowering : CIRToCorePattern<cir::VACopyOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VACopyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value cursor = loadCursor(rewriter, op.getLoc(), adaptor.getSrcList());
    rewriter.replaceOpWithNewOp<wami::StoreOp>(op, adaptor.getDstList(),
                                               cursor);
    return success();
  }
};

struct VAEndOpLowering : CIRToCorePattern<cir::VAEndOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VAEndOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.eraseOp(op);
    return success();
  }
};

struct VAArgOpLowering : CIRToCorePattern<cir::VAArgOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VAArgOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type type = op.getResult().getType();
    FailureOr<ValuePassing> passing =
        context.getABI().classifyVariadicArgument(type, loc);
    if (failed(passing))
      return failure();
    if (passing->kind == PassingKind::Ignore) {
      rewriter.replaceOp(op, createTemporary(context, rewriter, loc, type));
      return success();
    }
    Value address = advanceCursor(rewriter, loc, adaptor.getArgList(),
                                  getSlotLayout(context.getLayout(), *passing));
    if (passing->kind == PassingKind::Indirect)
      address = wami::LoadOp::create(rewriter, loc, passing->abiType, address);
    FailureOr<Value> value = loadValue(context, rewriter, loc, type, address);
    if (failed(value))
      return failure();
    rewriter.replaceOp(op, *value);
    return success();
  }
};

} // namespace

void populateCIRConvertVarArgsPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns) {
  patterns.add<VAStartOpLowering, VACopyOpLowering, VAEndOpLowering,
               VAArgOpLowering>(context, patterns.getContext());
}

} // namespace mlir::cirtocore
