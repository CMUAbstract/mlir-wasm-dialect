//===- VectorLanes.cpp - Lanes of vectors in memory -------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "VectorLanes.h"
#include "../Diagnostics.h"
#include "ConversionUtils.h"
#include "MemoryAccess.h"
#include "ScalarBuilder.h"
#include "WAMI/WAMIOps.h"

#include "mlir/IR/Matchers.h"

#include "llvm/Support/MathExtras.h"

namespace mlir::cirtocore {

static constexpr unsigned bitsPerByte = 8;

bool occupiesWholeBytes(Type elementType) {
  if (auto integer = dyn_cast<cir::IntType>(elementType))
    return integer.getWidth() >= bitsPerByte &&
           llvm::isPowerOf2_32(integer.getWidth());
  return !isa<cir::BoolType>(elementType);
}

FailureOr<LaneLayout> getLaneLayout(ConversionContext &context, Type type,
                                    Location loc) {
  auto vector = dyn_cast<cir::VectorType>(type);
  if (!vector)
    return unsupported(loc, "vector operation on " + describe(type));
  if (vector.isScalable())
    return unsupported(loc, "scalable vector " + describe(type));
  Type elementType = vector.getElementType();
  if (isa<cir::BoolType>(elementType))
    return LaneLayout{elementType, vector.getFixedSize(), /*size=*/0};
  if (!occupiesWholeBytes(elementType))
    return unsupported(loc, "bit-packed vector " + describe(type));
  if (failed(context.convertType(elementType, loc)))
    return failure();
  return LaneLayout{elementType, vector.getFixedSize(),
                    context.getLayout().sizeOf(elementType)};
}

Lane createLane(OpBuilder &builder, Location loc, const LaneLayout &lanes,
                Value vector, uint64_t index) {
  if (!lanes.isBitPacked())
    return {lanes.elementType,
            offsetAddress(builder, loc, vector, index * lanes.size), Value()};
  Value bit = createIntegerConstant(builder, loc, builder.getI8Type(),
                                    index % bitsPerByte);
  return {lanes.elementType,
          offsetAddress(builder, loc, vector, index / bitsPerByte), bit};
}

static Value createLaneInRange(OpBuilder &builder, Location loc,
                               const LaneLayout &lanes, Value index) {
  Value lane = resizeInteger(builder, loc, index, addressWidth,
                             /*signExtend=*/false);
  Value lastLane = createAddressConstant(builder, loc, lanes.count - 1);
  if (llvm::isPowerOf2_64(lanes.count))
    return arith::AndIOp::create(builder, loc, lane, lastLane);
  return arith::MinUIOp::create(builder, loc, lane, lastLane);
}

Lane createDynamicLane(OpBuilder &builder, Location loc,
                       const LaneLayout &lanes, Value vector, Value index) {
  APInt constantIndex;
  if (matchPattern(index, m_ConstantInt(&constantIndex)) &&
      constantIndex.ult(lanes.count))
    return createLane(builder, loc, lanes, vector,
                      constantIndex.getZExtValue());
  ScalarBuilder scalars(builder, loc);
  Value lane = createLaneInRange(builder, loc, lanes, index);
  if (!lanes.isBitPacked()) {
    Value offset = scalars.mul(lane, scalars.constantLike(lane, lanes.size));
    return {lanes.elementType, scalars.add(vector, offset), Value()};
  }
  Value byte = scalars.shiftRight(lane, llvm::Log2_32(bitsPerByte),
                                  /*isSigned=*/false);
  Value bit = resizeInteger(builder, loc, scalars.remainder(lane, bitsPerByte),
                            bitsPerByte, /*signExtend=*/false);
  return {lanes.elementType, scalars.add(vector, byte), bit};
}

static Value loadByte(OpBuilder &builder, Location loc, Value address) {
  return wami::ScalarLoadOp::create(builder, loc, builder.getI8Type(), address);
}

FailureOr<Value> loadLane(ConversionContext &context, OpBuilder &builder,
                          Location loc, const Lane &lane) {
  if (!lane.bit)
    return loadValue(context, builder, loc, lane.type, lane.address);
  Value shifted =
      ScalarBuilder(builder, loc)
          .shiftRight(loadByte(builder, loc, lane.address), lane.bit,
                      /*isSigned=*/false);
  return resizeInteger(builder, loc, shifted, 1, /*signExtend=*/false);
}

LogicalResult storeLane(ConversionContext &context, OpBuilder &builder,
                        Location loc, const Lane &lane, Value value) {
  if (!lane.bit)
    return storeValue(context, builder, loc, lane.type, value, lane.address);
  ScalarBuilder scalars(builder, loc);
  Value mask = scalars.shiftLeft(scalars.constantLike(lane.bit, 1), lane.bit);
  Value byte = loadByte(builder, loc, lane.address);
  Value others = scalars.bitAnd(byte, scalars.bitNot(mask));
  Value bits = scalars.shiftLeft(resizeInteger(builder, loc, value, bitsPerByte,
                                               /*signExtend=*/false),
                                 lane.bit);
  wami::ScalarStoreOp::create(builder, loc, lane.address,
                              scalars.bitOr(others, bits));
  return success();
}

/// Bits are stored by updating the byte around them, which must have a value,
/// and the bits past the last lane should not vary between equal vectors.
Value createVectorTemporary(ConversionContext &context, OpBuilder &builder,
                            Location loc, Type type, const LaneLayout &lanes) {
  Value vector = createTemporary(context, builder, loc, type);
  if (lanes.isBitPacked()) {
    Value zero = createAddressConstant(builder, loc, 0);
    Value size =
        createAddressConstant(builder, loc, context.getLayout().sizeOf(type));
    wami::MemoryFillOp::create(builder, loc, vector, zero, size);
  }
  return vector;
}

} // namespace mlir::cirtocore
