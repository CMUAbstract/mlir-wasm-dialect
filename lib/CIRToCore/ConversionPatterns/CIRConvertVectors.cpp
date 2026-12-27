//===- CIRConvertVectors.cpp - ClangIR vector patterns ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A vector value is the address of its first lane.
//
//===----------------------------------------------------------------------===//

#include "../ConversionSupport/ConversionUtils.h"
#include "../ConversionSupport/MemoryAccess.h"
#include "../ConversionSupport/VectorLanes.h"
#include "../Diagnostics.h"
#include "CIRConversionPatterns.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

/// Makes a pattern run before the scalar pattern of the same operation, which
/// may not expect vector operands.
static constexpr unsigned vectorBenefit = 2;

/// Replaces `op` by a vector whose lanes are `values`, given in converted form.
static LogicalResult replaceWithVector(ConversionContext &context,
                                       Operation *op,
                                       ConversionPatternRewriter &rewriter,
                                       ValueRange values) {
  Location loc = op->getLoc();
  Type type = op->getResult(0).getType();
  FailureOr<LaneLayout> lanes = getLaneLayout(context, type, loc);
  if (failed(lanes))
    return failure();
  Value vector = createVectorTemporary(context, rewriter, loc, type, *lanes);
  for (auto [index, value] : llvm::enumerate(values)) {
    Lane lane = createLane(rewriter, loc, *lanes, vector, index);
    if (failed(storeLane(context, rewriter, loc, lane, value)))
      return failure();
  }
  rewriter.replaceOp(op, vector);
  return success();
}

namespace {

struct VecCreateOpLowering : CIRToCorePattern<cir::VecCreateOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VecCreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    return replaceWithVector(context, op, rewriter, adaptor.getElements());
  }
};

/// Global initializers cannot describe single bits, so constant `bool` vectors
/// are built where they are used.
struct BoolVectorConstantOpLowering : CIRToCorePattern<cir::ConstantOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = dyn_cast<cir::VectorType>(op.getType());
    auto constant = dyn_cast<cir::ConstVectorAttr>(op.getValue());
    if (!type || !constant || !isa<cir::BoolType>(type.getElementType()))
      return rewriter.notifyMatchFailure(op, "not a constant bool vector");
    SmallVector<Value> lanes = llvm::map_to_vector(
        constant.getElts().getAsRange<cir::BoolAttr>(),
        [&](cir::BoolAttr lane) {
          return createIntegerConstant(rewriter, op.getLoc(),
                                       rewriter.getI1Type(), lane.getValue());
        });
    return replaceWithVector(context, op, rewriter, lanes);
  }
};

struct VecSplatOpLowering : CIRToCorePattern<cir::VecSplatOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VecSplatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<LaneLayout> lanes =
        getLaneLayout(context, op.getType(), op.getLoc());
    if (failed(lanes))
      return failure();
    SmallVector<Value> values(lanes->count, adaptor.getValue());
    return replaceWithVector(context, op, rewriter, values);
  }
};

struct VecExtractOpLowering : CIRToCorePattern<cir::VecExtractOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VecExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    FailureOr<LaneLayout> lanes =
        getLaneLayout(context, op.getVec().getType(), loc);
    if (failed(lanes))
      return failure();
    Lane lane = createDynamicLane(rewriter, loc, *lanes, adaptor.getVec(),
                                  adaptor.getIndex());
    FailureOr<Value> value = loadLane(context, rewriter, loc, lane);
    if (failed(value))
      return failure();
    rewriter.replaceOp(op, *value);
    return success();
  }
};

struct VecInsertOpLowering : CIRToCorePattern<cir::VecInsertOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VecInsertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type type = op.getType();
    FailureOr<LaneLayout> lanes = getLaneLayout(context, type, loc);
    if (failed(lanes))
      return failure();
    Value result = createTemporary(context, rewriter, loc, type);
    copyObject(context, rewriter, loc, type, result, adaptor.getVec());
    Lane lane =
        createDynamicLane(rewriter, loc, *lanes, result, adaptor.getIndex());
    if (failed(storeLane(context, rewriter, loc, lane, adaptor.getValue())))
      return failure();
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Indices count the lanes of both operands in sequence. A negative index
/// marks a result lane whose value does not matter and which is left as is.
struct VecShuffleOpLowering : CIRToCorePattern<cir::VecShuffleOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VecShuffleOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    FailureOr<LaneLayout> sourceLanes =
        getLaneLayout(context, op.getVec1().getType(), loc);
    FailureOr<LaneLayout> resultLanes =
        getLaneLayout(context, op.getType(), loc);
    if (failed(sourceLanes) || failed(resultLanes))
      return failure();
    int64_t sourceCount = sourceLanes->count;
    Value result = createVectorTemporary(context, rewriter, loc, op.getType(),
                                         *resultLanes);
    for (auto [lane, attribute] : llvm::enumerate(op.getIndices())) {
      int64_t index = cast<cir::IntAttr>(attribute).getSInt();
      if (index < 0)
        continue;
      if (index >= 2 * sourceCount)
        return unsupported(loc, "shuffle index beyond both operands");
      Value source =
          index < sourceCount ? adaptor.getVec1() : adaptor.getVec2();
      Lane sourceLane =
          createLane(rewriter, loc, *sourceLanes, source, index % sourceCount);
      Lane resultLane = createLane(rewriter, loc, *resultLanes, result, lane);
      if (failed(copyLane(rewriter, loc, sourceLane, resultLane)))
        return failure();
    }
    rewriter.replaceOp(op, result);
    return success();
  }

private:
  LogicalResult copyLane(OpBuilder &builder, Location loc, const Lane &source,
                         const Lane &destination) const {
    FailureOr<Value> value = loadLane(context, builder, loc, source);
    if (failed(value))
      return failure();
    return storeLane(context, builder, loc, destination, *value);
  }
};

struct VecShuffleDynamicOpLowering
    : CIRToCorePattern<cir::VecShuffleDynamicOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VecShuffleDynamicOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    FailureOr<LaneLayout> valueLanes =
        getLaneLayout(context, op.getVec().getType(), loc);
    FailureOr<LaneLayout> indexLanes =
        getLaneLayout(context, op.getIndices().getType(), loc);
    if (failed(valueLanes) || failed(indexLanes))
      return failure();
    SmallVector<Value> values;
    for (uint64_t lane = 0; lane < valueLanes->count; ++lane) {
      Lane indexLane =
          createLane(rewriter, loc, *indexLanes, adaptor.getIndices(), lane);
      FailureOr<Value> index = loadLane(context, rewriter, loc, indexLane);
      if (failed(index))
        return failure();
      Lane valueLane = createDynamicLane(rewriter, loc, *valueLanes,
                                         adaptor.getVec(), *index);
      FailureOr<Value> value = loadLane(context, rewriter, loc, valueLane);
      if (failed(value))
        return failure();
      values.push_back(*value);
    }
    return replaceWithVector(context, op, rewriter, values);
  }
};

/// Whether `vector` holds one `bool` for every bit of `integer`.
static bool hasLaneForEveryBit(Type vector, Type integer) {
  auto vectorType = dyn_cast<cir::VectorType>(vector);
  auto integerType = dyn_cast<cir::IntType>(integer);
  return vectorType && integerType &&
         isa<cir::BoolType>(vectorType.getElementType()) &&
         vectorType.getFixedSize() == integerType.getWidth();
}

/// The integer that fills the memory of `type`.
static cir::IntType getStorageInteger(ConversionContext &context, Type type) {
  return cir::IntType::get(type.getContext(),
                           8 * context.getLayout().sizeOf(type),
                           /*isSigned=*/false);
}

/// A bitcast reinterprets the memory of the vector. Every other cast between
/// vectors was split into lanes before the conversion.
struct VectorCastOpLowering : CIRToCorePattern<cir::CastOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::CastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    bool isFromVector = isa<cir::VectorType>(op.getSrc().getType());
    bool isToVector = isa<cir::VectorType>(op.getType());
    if (!isFromVector && !isToVector)
      return failure();
    if (op.getKind() != cir::CastKind::bitcast)
      return unsupported(op.getLoc(), "cast from " +
                                          describe(op.getSrc().getType()) +
                                          " to " + describe(op.getType()));
    FailureOr<Value> result = reinterpret(op, adaptor.getSrc(), rewriter);
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, *result);
    return success();
  }

private:
  FailureOr<Value> reinterpret(cir::CastOp op, Value source,
                               OpBuilder &builder) const;
  FailureOr<Value> packBools(cir::CastOp op, Value vector,
                             OpBuilder &builder) const;
  FailureOr<Value> unpackBools(cir::CastOp op, Value integer,
                               OpBuilder &builder) const;
  LogicalResult requireSameSize(cir::CastOp op) const;
};

LogicalResult VectorCastOpLowering::requireSameSize(cir::CastOp op) const {
  Location loc = op.getLoc();
  for (Type type : {op.getSrc().getType(), op.getType()}) {
    if (isa<cir::VectorType>(type)) {
      if (failed(getLaneLayout(context, type, loc)))
        return failure();
    } else if (isAggregateType(type) || !occupiesWholeBytes(type)) {
      return unsupported(loc, "bitcast between a vector and " + describe(type));
    }
  }
  CIRLayout &layout = context.getLayout();
  if (layout.sizeOf(op.getSrc().getType()) == layout.sizeOf(op.getType()))
    return success();
  return unsupported(loc, "bitcast between types of different sizes " +
                              describe(op.getSrc().getType()) + " and " +
                              describe(op.getType()));
}

/// A vector of `bool` can have fewer lanes than its memory has bits.
FailureOr<Value> VectorCastOpLowering::packBools(cir::CastOp op, Value vector,
                                                 OpBuilder &builder) const {
  Location loc = op.getLoc();
  FailureOr<Value> storage =
      loadValue(context, builder, loc,
                getStorageInteger(context, op.getSrc().getType()), vector);
  if (failed(storage))
    return failure();
  return resizeInteger(builder, loc, *storage,
                       cast<cir::IntType>(op.getType()).getWidth(),
                       /*signExtend=*/false);
}

FailureOr<Value> VectorCastOpLowering::unpackBools(cir::CastOp op,
                                                   Value integer,
                                                   OpBuilder &builder) const {
  Location loc = op.getLoc();
  cir::IntType storageType = getStorageInteger(context, op.getType());
  Value storage = resizeInteger(builder, loc, integer, storageType.getWidth(),
                                /*signExtend=*/false);
  Value vector = createTemporary(context, builder, loc, op.getType());
  if (failed(storeValue(context, builder, loc, storageType, storage, vector)))
    return failure();
  return vector;
}

FailureOr<Value> VectorCastOpLowering::reinterpret(cir::CastOp op, Value source,
                                                   OpBuilder &builder) const {
  Location loc = op.getLoc();
  Type sourceType = op.getSrc().getType();
  Type resultType = op.getType();
  if (hasLaneForEveryBit(sourceType, resultType))
    return packBools(op, source, builder);
  if (hasLaneForEveryBit(resultType, sourceType))
    return unpackBools(op, source, builder);
  if (failed(requireSameSize(op)))
    return failure();
  if (!isa<cir::VectorType>(resultType))
    return loadValue(context, builder, loc, resultType, source);
  if (isa<cir::VectorType>(sourceType))
    return source;
  Value result = createTemporary(context, builder, loc, resultType);
  if (failed(storeValue(context, builder, loc, sourceType, source, result)))
    return failure();
  return result;
}

} // namespace

void populateCIRConvertVectorsPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns) {
  MLIRContext *mlirContext = patterns.getContext();
  patterns.add<VecCreateOpLowering, VecSplatOpLowering, VecExtractOpLowering,
               VecInsertOpLowering, VecShuffleOpLowering,
               VecShuffleDynamicOpLowering>(context, mlirContext);
  patterns.add<VectorCastOpLowering, BoolVectorConstantOpLowering>(
      context, mlirContext, vectorBenefit);
}

} // namespace mlir::cirtocore
