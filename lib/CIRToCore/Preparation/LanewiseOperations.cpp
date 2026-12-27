//===- LanewiseOperations.cpp - Vector operations by lanes -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LanewiseOperations.h"
#include "../ConversionSupport/VectorLanes.h"
#include "../Diagnostics.h"

#include "mlir/IR/PatternMatch.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

#include "llvm/ADT/TypeSwitch.h"

namespace mlir::cirtocore {

static Value extractLane(OpBuilder &builder, Location loc, Value vector,
                         uint64_t lane) {
  auto indexType =
      cir::IntType::get(builder.getContext(), addressWidth, /*isSigned=*/true);
  Value index =
      cir::ConstantOp::create(builder, loc, cir::IntAttr::get(indexType, lane));
  return cir::VecExtractOp::create(builder, loc, vector, index);
}

static SmallVector<Value> extractLanes(OpBuilder &builder, Location loc,
                                       Value vector) {
  uint64_t count = cast<cir::VectorType>(vector.getType()).getFixedSize();
  return llvm::map_to_vector(llvm::seq(count), [&](uint64_t lane) {
    return extractLane(builder, loc, vector, lane);
  });
}

/// Replaces `op` by a vector whose lanes `buildLane` computes with scalar
/// ClangIR operations. `buildLane` receives one lane of every vector operand
/// and scalar operands unchanged.
static LogicalResult
replaceLanewise(ConversionContext &context, Operation *op, IRRewriter &rewriter,
                function_ref<Value(ValueRange)> buildLane) {
  Location loc = op->getLoc();
  Type resultType = op->getResult(0).getType();
  FailureOr<LaneLayout> resultLanes = getLaneLayout(context, resultType, loc);
  if (failed(resultLanes))
    return failure();
  for (Type operandType : op->getOperandTypes()) {
    if (!isa<cir::VectorType>(operandType))
      continue;
    FailureOr<LaneLayout> operandLanes =
        getLaneLayout(context, operandType, loc);
    if (failed(operandLanes))
      return failure();
    if (operandLanes->count != resultLanes->count)
      return unsupported(loc, "'" + op->getName().getStringRef() +
                                  "' on vectors with different lane counts");
  }

  SmallVector<Value> laneResults;
  for (uint64_t lane = 0; lane < resultLanes->count; ++lane) {
    SmallVector<Value> laneOperands;
    for (Value operand : op->getOperands())
      laneOperands.push_back(isa<cir::VectorType>(operand.getType())
                                 ? extractLane(rewriter, loc, operand, lane)
                                 : operand);
    laneResults.push_back(buildLane(laneOperands));
  }
  rewriter.replaceOpWithNewOp<cir::VecCreateOp>(op, resultType, laneResults);
  return success();
}

/// Repeats the operation itself, attributes included, on every lane.
static LogicalResult repeatOnLanes(ConversionContext &context, Operation *op,
                                   IRRewriter &rewriter) {
  auto resultType = cast<cir::VectorType>(op->getResult(0).getType());
  return replaceLanewise(
      context, op, rewriter, [&](ValueRange laneOperands) -> Value {
        Operation *laneOp = Operation::create(
            op->getLoc(), op->getName(), resultType.getElementType(),
            laneOperands, op->getDiscardableAttrDictionary(),
            op->getPropertiesStorage(), /*successors=*/BlockRange(),
            /*numRegions=*/0);
        return rewriter.insert(laneOp)->getResult(0);
      });
}

static LogicalResult splitTernary(ConversionContext &context,
                                  cir::VecTernaryOp op, IRRewriter &rewriter) {
  Location loc = op.getLoc();
  auto boolType = cir::BoolType::get(rewriter.getContext());
  return replaceLanewise(
      context, op, rewriter, [&](ValueRange operands) -> Value {
        Value isTrue = operands[0];
        if (isTrue.getType() != boolType)
          isTrue = cir::CastOp::create(rewriter, loc, boolType,
                                       cir::CastKind::int_to_bool, isTrue);
        return cir::SelectOp::create(rewriter, loc, isTrue, operands[1],
                                     operands[2]);
      });
}

/// Vector comparisons yield all ones in the lanes where they hold, or `true`
/// if their operands are `bool` vectors.
template <typename ScalarOp, typename SourceOp>
static LogicalResult splitComparison(ConversionContext &context, SourceOp op,
                                     IRRewriter &rewriter) {
  Location loc = op.getLoc();
  Type resultType = op.getType();
  Type elementType = cast<cir::VectorType>(resultType).getElementType();
  auto compareLane = [&](ValueRange operands) -> Value {
    return ScalarOp::create(rewriter, loc, op.getKind(), operands[0],
                            operands[1]);
  };
  if (isa<cir::BoolType>(elementType))
    return replaceLanewise(context, op, rewriter, compareLane);
  auto laneType = dyn_cast<cir::IntType>(elementType);
  if (!laneType)
    return unsupported(loc, "vector comparison to " + describe(resultType));
  APInt allOnes = APInt::getAllOnes(laneType.getWidth());
  APInt zero = APInt::getZero(laneType.getWidth());
  return replaceLanewise(
      context, op, rewriter, [&](ValueRange operands) -> Value {
        Value holds = compareLane(operands);
        Value whenTrue = cir::ConstantOp::create(
            rewriter, loc, cir::IntAttr::get(laneType, allOnes));
        Value whenFalse = cir::ConstantOp::create(
            rewriter, loc, cir::IntAttr::get(laneType, zero));
        return cir::SelectOp::create(rewriter, loc, holds, whenTrue, whenFalse);
      });
}

/// Combines the lanes of the input from the first to the last. `BoolOp` does to
/// `bool` lanes what `ScalarOp` does to one-bit integers.
template <typename ScalarOp, typename BoolOp = ScalarOp, typename SourceOp>
static LogicalResult splitReduction(ConversionContext &context, SourceOp op,
                                    IRRewriter &rewriter) {
  Location loc = op.getLoc();
  if (failed(getLaneLayout(context, op.getInput().getType(), loc)))
    return failure();
  bool isBool = isa<cir::BoolType>(op.getType());
  SmallVector<Value> lanes = extractLanes(rewriter, loc, op.getInput());
  Value reduced = lanes.front();
  for (Value lane : ArrayRef(lanes).drop_front())
    reduced = isBool ? Value(BoolOp::create(rewriter, loc, reduced, lane))
                     : Value(ScalarOp::create(rewriter, loc, reduced, lane));
  rewriter.replaceOp(op, reduced);
  return success();
}

template <typename ScalarOp, typename SourceOp>
static LogicalResult splitAccumulation(ConversionContext &context, SourceOp op,
                                       IRRewriter &rewriter) {
  Location loc = op.getLoc();
  if (failed(getLaneLayout(context, op.getInput().getType(), loc)))
    return failure();
  Value accumulated = op.getAccumulator();
  for (Value lane : extractLanes(rewriter, loc, op.getInput()))
    accumulated = ScalarOp::create(rewriter, loc, accumulated, lane);
  rewriter.replaceOp(op, accumulated);
  return success();
}

static bool isElementwise(cir::LLVMIntrinsicCallOp call) {
  StringRef name = call.getIntrinsicName();
  return name == "fptosi.sat" || name == "fptoui.sat" || name == "wasm.pmin" ||
         name == "wasm.pmax";
}

static bool isElementwise(Operation *op) {
  if (op->getNumResults() != 1 ||
      !isa<cir::VectorType>(op->getResult(0).getType()))
    return false;
  if (auto cast = dyn_cast<cir::CastOp>(op))
    return cast.getKind() != cir::CastKind::bitcast &&
           isa<cir::VectorType>(cast.getSrc().getType());
  if (auto call = dyn_cast<cir::LLVMIntrinsicCallOp>(op))
    return isElementwise(call);
  return isa<cir::AddOp, cir::SubOp, cir::MulOp, cir::DivOp, cir::RemOp,
             cir::AndOp, cir::OrOp, cir::XorOp, cir::MaxOp, cir::MinOp,
             cir::ShiftOp, cir::IncOp, cir::DecOp, cir::MinusOp, cir::NotOp>(
             op) ||
         isa<cir::FAddOp, cir::FSubOp, cir::FMulOp, cir::FDivOp, cir::FRemOp,
             cir::FNegOp, cir::FMulAddOp>(op) ||
         isa<cir::AddSatOp, cir::SubSatOp, cir::AbsOp, cir::BitClzOp,
             cir::BitCtzOp, cir::BitReverseOp, cir::FAbsOp, cir::SqrtOp,
             cir::FloorOp, cir::CeilOp, cir::TruncOp, cir::RoundOp,
             cir::RoundEvenOp, cir::RintOp, cir::NearbyintOp, cir::SinOp,
             cir::CosOp, cir::TanOp, cir::ASinOp, cir::ACosOp, cir::ATanOp,
             cir::SinhOp, cir::CoshOp, cir::TanhOp, cir::ExpOp, cir::Exp2Op,
             cir::Exp10Op, cir::LogOp, cir::Log2Op, cir::Log10Op,
             cir::CopysignOp, cir::FMaxNumOp, cir::FMinNumOp, cir::FMaximumOp,
             cir::FMinimumOp, cir::FModOp, cir::PowOp, cir::ATan2Op,
             cir::LdexpOp, cir::FMAOp>(op);
}

static LogicalResult splitOperation(ConversionContext &context, Operation *op,
                                    IRRewriter &rewriter) {
  if (isElementwise(op))
    return repeatOnLanes(context, op, rewriter);
  return llvm::TypeSwitch<Operation *, LogicalResult>(op)
      .Case([&](cir::VecTernaryOp ternary) {
        return splitTernary(context, ternary, rewriter);
      })
      .Case([&](cir::VecCmpOp compare) {
        return splitComparison<cir::CmpOp>(context, compare, rewriter);
      })
      .Case([&](cir::VecFCmpOp compare) {
        return splitComparison<cir::FCmpOp>(context, compare, rewriter);
      })
      .Case([&](cir::VecReduceAddOp reduce) {
        return splitReduction<cir::AddOp, cir::XorOp>(context, reduce,
                                                      rewriter);
      })
      .Case([&](cir::VecReduceMulOp reduce) {
        return splitReduction<cir::MulOp, cir::AndOp>(context, reduce,
                                                      rewriter);
      })
      .Case([&](cir::VecReduceAndOp reduce) {
        return splitReduction<cir::AndOp>(context, reduce, rewriter);
      })
      .Case([&](cir::VecReduceOrOp reduce) {
        return splitReduction<cir::OrOp>(context, reduce, rewriter);
      })
      .Case([&](cir::VecReduceXorOp reduce) {
        return splitReduction<cir::XorOp>(context, reduce, rewriter);
      })
      .Case([&](cir::VecReduceSMaxOp reduce) {
        return splitReduction<cir::MaxOp>(context, reduce, rewriter);
      })
      .Case([&](cir::VecReduceSMinOp reduce) {
        return splitReduction<cir::MinOp>(context, reduce, rewriter);
      })
      .Case([&](cir::VecReduceUMaxOp reduce) {
        return splitReduction<cir::MaxOp, cir::OrOp>(context, reduce, rewriter);
      })
      .Case([&](cir::VecReduceUMinOp reduce) {
        return splitReduction<cir::MinOp, cir::AndOp>(context, reduce,
                                                      rewriter);
      })
      .Case([&](cir::VecReduceFMaxOp reduce) {
        return splitReduction<cir::FMaxNumOp>(context, reduce, rewriter);
      })
      .Case([&](cir::VecReduceFMinOp reduce) {
        return splitReduction<cir::FMinNumOp>(context, reduce, rewriter);
      })
      .Case([&](cir::VecReduceFAddOp reduce) {
        return splitAccumulation<cir::FAddOp>(context, reduce, rewriter);
      })
      .Case([&](cir::VecReduceFMulOp reduce) {
        return splitAccumulation<cir::FMulOp>(context, reduce, rewriter);
      })
      .Default([](Operation *) { return success(); });
}

LogicalResult splitLanewiseOperations(ConversionContext &context) {
  SmallVector<Operation *> operations;
  context.getModule().walk([&](Operation *op) { operations.push_back(op); });
  IRRewriter rewriter(context.getModule().getContext());
  for (Operation *op : operations) {
    rewriter.setInsertionPoint(op);
    if (failed(splitOperation(context, op, rewriter)))
      return failure();
  }
  return success();
}

} // namespace mlir::cirtocore
