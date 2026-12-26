//===- PassedValues.cpp - Values crossing a call boundary -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PassedValues.h"
#include "ConversionUtils.h"
#include "MemoryAccess.h"
#include "VectorLanes.h"
#include "WAMI/WAMIOps.h"

namespace mlir::cirtocore {

static unsigned getIntegerWidth(Type type) {
  return cast<IntegerType>(type).getWidth();
}

/// Reads the whole of a single-element record. The bits of a narrow record
/// beyond its size are unspecified by the ABI; they are zero here.
static Value loadUnwrapped(ConversionContext &context, OpBuilder &builder,
                           Location loc, const ValuePassing &passing,
                           Value address) {
  Value loaded =
      wami::createLoad(builder, loc, passing.memoryType, address,
                       context.getLayout().alignOf(passing.sourceType));
  if (passing.memoryType == passing.abiType)
    return loaded;
  return resizeInteger(builder, loc, loaded, getIntegerWidth(passing.abiType),
                       /*signExtend=*/false);
}

static Value storeUnwrapped(ConversionContext &context, OpBuilder &builder,
                            Location loc, const ValuePassing &passing,
                            Value passed) {
  if (passing.memoryType != passing.abiType)
    passed =
        resizeInteger(builder, loc, passed, getIntegerWidth(passing.memoryType),
                      /*signExtend=*/false);
  Value object = createTemporary(context, builder, loc, passing.sourceType);
  wami::createStore(builder, loc, object, passed,
                    context.getLayout().alignOf(passing.sourceType));
  return object;
}

static Value resizeLane(OpBuilder &builder, Location loc, Value lane, Type type,
                        bool signExtend) {
  if (lane.getType() == type)
    return lane;
  return resizeInteger(builder, loc, lane, getIntegerWidth(type), signExtend);
}

static FailureOr<SmallVector<Value>> loadLanes(ConversionContext &context,
                                               OpBuilder &builder, Location loc,
                                               const ValuePassing &passing,
                                               Value vector) {
  FailureOr<LaneLayout> lanes = getLaneLayout(context, passing.vectorType, loc);
  if (failed(lanes))
    return failure();
  SmallVector<Value> passed;
  for (uint64_t index = 0; index < lanes->count; ++index) {
    FailureOr<Value> lane = loadLane(
        context, builder, loc, createLane(builder, loc, *lanes, vector, index));
    if (failed(lane))
      return failure();
    passed.push_back(
        resizeLane(builder, loc, *lane, passing.abiType, passing.signExtend));
  }
  return passed;
}

/// The sender leaves the bits of a narrow lane beyond its width unspecified.
static FailureOr<Value> storeLanes(ConversionContext &context,
                                   OpBuilder &builder, Location loc,
                                   const ValuePassing &passing,
                                   ValueRange passed) {
  FailureOr<LaneLayout> lanes = getLaneLayout(context, passing.vectorType, loc);
  if (failed(lanes))
    return failure();
  FailureOr<Type> laneType = context.convertType(lanes->elementType, loc);
  if (failed(laneType))
    return failure();
  Value object =
      createVectorTemporary(context, builder, loc, passing.sourceType, *lanes);
  for (auto [index, value] : llvm::enumerate(passed)) {
    Lane lane = createLane(builder, loc, *lanes, object, index);
    Value stored =
        resizeLane(builder, loc, value, *laneType, /*signExtend=*/false);
    if (failed(storeLane(context, builder, loc, lane, stored)))
      return failure();
  }
  return object;
}

FailureOr<SmallVector<Value>>
createPassedValues(ConversionContext &context, OpBuilder &builder, Location loc,
                   const ValuePassing &passing, Value value) {
  switch (passing.kind) {
  case PassingKind::Direct:
    return SmallVector<Value>{value};
  case PassingKind::Extend:
    return SmallVector<Value>{resizeInteger(builder, loc, value,
                                            getIntegerWidth(passing.abiType),
                                            passing.signExtend)};
  case PassingKind::Unwrap:
    return SmallVector<Value>{
        loadUnwrapped(context, builder, loc, passing, value)};
  case PassingKind::Lanes:
    return loadLanes(context, builder, loc, passing, value);
  case PassingKind::Indirect: {
    Value copy = createTemporary(context, builder, loc, passing.sourceType);
    copyObject(context, builder, loc, passing.sourceType, copy, value);
    return SmallVector<Value>{copy};
  }
  case PassingKind::Ignore:
    return SmallVector<Value>();
  case PassingKind::SRet:
    break;
  }
  llvm_unreachable("results returned through memory are not passed as values");
}

FailureOr<Value> createReceivedValue(ConversionContext &context,
                                     OpBuilder &builder, Location loc,
                                     const ValuePassing &passing,
                                     ValueRange passed) {
  switch (passing.kind) {
  case PassingKind::Direct:
  case PassingKind::Indirect:
    return passed.front();
  case PassingKind::Extend: {
    FailureOr<Type> type = context.convertType(passing.sourceType, loc);
    if (failed(type))
      return failure();
    return resizeInteger(builder, loc, passed.front(), getIntegerWidth(*type),
                         /*signExtend=*/false);
  }
  case PassingKind::Unwrap:
    return storeUnwrapped(context, builder, loc, passing, passed.front());
  case PassingKind::Lanes:
    return storeLanes(context, builder, loc, passing, passed);
  case PassingKind::Ignore:
    return createTemporary(context, builder, loc, passing.sourceType);
  case PassingKind::SRet:
    break;
  }
  llvm_unreachable("results returned through memory are not passed as values");
}

} // namespace mlir::cirtocore
