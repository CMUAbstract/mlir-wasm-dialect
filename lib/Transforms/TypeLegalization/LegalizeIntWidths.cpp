//===- LegalizeIntWidths.cpp - Widen unusual integer widths -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Representation: a value of original type iN lives zero-extended in its
// container. The alternative, leaving the unused bits unspecified, would
// require every consumer (including operations this pass does not know) to
// normalize its operands; with the zero-extended form only the finite list of
// producers below has to re-establish the invariant, and it matches both the
// 0/1 representation of i1 and the zero-extended case values that
// lift-cf-to-scf emits.
//
// Integer overflow and exactness flags are dropped from rewritten arithmetic:
// they describe the narrow operation, not the container operation.
//
//===----------------------------------------------------------------------===//

#include "Signedness.h"
#include "Transforms/TransformsPasses.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_LEGALIZEINTWIDTHS
#include "Transforms/TransformsPasses.h.inc"

namespace {

/// A scalar integer type this pass removes, together with its replacement.
struct NarrowInt {
  unsigned width;
  IntegerType container;

  static std::optional<NarrowInt> get(Type type) {
    auto integer = dyn_cast<IntegerType>(type);
    if (!integer)
      return std::nullopt;
    unsigned width = integer.getWidth();
    if (width == 1 || width == 32 || width >= 64)
      return std::nullopt;
    return NarrowInt{width,
                     IntegerType::get(type.getContext(), width < 32 ? 32 : 64)};
  }

  unsigned unusedBits() const { return container.getWidth() - width; }

  APInt valueMask() const {
    return APInt::getLowBitsSet(container.getWidth(), width);
  }
};

class IntWidthConverter : public TypeConverter {
public:
  IntWidthConverter() {
    addConversion([](Type type) { return type; });
    addConversion([](IntegerType type) -> std::optional<Type> {
      if (std::optional<NarrowInt> narrow = NarrowInt::get(type))
        return narrow->container;
      return std::nullopt;
    });
    addConversion([this](FunctionType type) -> std::optional<Type> {
      SmallVector<Type> inputs;
      SmallVector<Type> results;
      if (failed(convertTypes(type.getInputs(), inputs)) ||
          failed(convertTypes(type.getResults(), results)))
        return Type();
      return FunctionType::get(type.getContext(), inputs, results);
    });
  }
};

} // namespace

static bool isBoolean(Type type) { return type.isInteger(1); }

static Value integerConstant(OpBuilder &builder, Location loc, Type type,
                             const APInt &value) {
  return arith::ConstantOp::create(builder, loc, type,
                                   IntegerAttr::get(type, value));
}

static unsigned bitWidthOfIntegerOrIndex(Type type) {
  return type.isIndex() ? IndexType::kInternalStorageBitWidth
                        : type.getIntOrFloatBitWidth();
}

static Value integerConstant(OpBuilder &builder, Location loc, Type type,
                             uint64_t value) {
  return integerConstant(builder, loc, type,
                         APInt(bitWidthOfIntegerOrIndex(type), value));
}

static Value clearUnusedBits(OpBuilder &builder, Location loc, Value container,
                             const NarrowInt &narrow) {
  Value mask =
      integerConstant(builder, loc, narrow.container, narrow.valueMask());
  return arith::AndIOp::create(builder, loc, container, mask);
}

static Value signExtendInContainer(OpBuilder &builder, Location loc,
                                   Value container, const NarrowInt &narrow) {
  Value unusedBits =
      integerConstant(builder, loc, narrow.container, narrow.unusedBits());
  Value valueInTopBits =
      arith::ShLIOp::create(builder, loc, container, unusedBits);
  return arith::ShRSIOp::create(builder, loc, valueInTopBits, unusedBits);
}

/// Truncation to i1 keeps the least significant bit. Spelling it as a
/// comparison yields a 0/1 value in any representation of i1.
static Value isLowBitSet(OpBuilder &builder, Location loc, Value value) {
  Type type = value.getType();
  Value lowBit = arith::AndIOp::create(builder, loc, value,
                                       integerConstant(builder, loc, type, 1));
  return arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ne, lowBit,
                               integerConstant(builder, loc, type, 0));
}

static Value selectAllOnesOrZero(OpBuilder &builder, Location loc,
                                 Value condition, Type type,
                                 const APInt &allOnes) {
  Value ones = integerConstant(builder, loc, type, allOnes);
  Value zero = integerConstant(builder, loc, type, 0);
  return arith::SelectOp::create(builder, loc, condition, ones, zero);
}

/// As a signed 1-bit number `true` is -1, so it orders below `false`.
static arith::CmpIPredicate
unsignedPredicateForSignedBooleans(arith::CmpIPredicate predicate) {
  switch (predicate) {
  case arith::CmpIPredicate::slt:
    return arith::CmpIPredicate::ugt;
  case arith::CmpIPredicate::sle:
    return arith::CmpIPredicate::uge;
  case arith::CmpIPredicate::sgt:
    return arith::CmpIPredicate::ult;
  case arith::CmpIPredicate::sge:
    return arith::CmpIPredicate::ule;
  default:
    llvm_unreachable("not a signed predicate");
  }
}

namespace {

template <typename OpT>
struct RebuildWithConvertedTypes : public OpConversionPattern<OpT> {
  using OpConversionPattern<OpT>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OpT op, typename OpT::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    OperationState state(op.getLoc(), op->getName());
    state.addOperands(adaptor.getOperands());
    if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(),
                                                      state.types)))
      return rewriter.notifyMatchFailure(op, "cannot convert result types");
    state.addAttributes(op->getDiscardableAttrDictionary().getValue());
    state.propertiesAttr = op->getPropertiesAsAttribute();
    state.addSuccessors(op->getSuccessors());

    Operation *rebuilt = rewriter.create(state);
    rewriter.replaceOp(op, rebuilt->getResults());
    return success();
  }
};

struct ConstantPattern : public OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<NarrowInt> narrow = NarrowInt::get(op.getType());
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not a narrow integer");
    APInt value = cast<IntegerAttr>(op.getValue()).getValue();
    rewriter.replaceOp(
        op, integerConstant(rewriter, op.getLoc(), narrow->container,
                            value.zext(narrow->container.getWidth())));
    return success();
  }
};

struct PoisonPattern : public OpConversionPattern<ub::PoisonOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ub::PoisonOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<NarrowInt> narrow = NarrowInt::get(op.getType());
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not a narrow integer");
    rewriter.replaceOpWithNewOp<ub::PoisonOp>(op, narrow->container,
                                              op.getValue());
    return success();
  }
};

enum class Operands { AsStored, SignExtended };

/// Computes in the container and clears the bits the result may have set
/// beyond the narrow width.
template <typename OpT, Operands lhsKind, Operands rhsKind = lhsKind>
struct MaskedBinaryPattern : public OpConversionPattern<OpT> {
  using OpConversionPattern<OpT>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OpT op, typename OpT::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<NarrowInt> narrow = NarrowInt::get(op.getType());
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not a narrow integer");
    Location loc = op.getLoc();
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();
    if (lhsKind == Operands::SignExtended)
      lhs = signExtendInContainer(rewriter, loc, lhs, *narrow);
    if (rhsKind == Operands::SignExtended)
      rhs = signExtendInContainer(rewriter, loc, rhs, *narrow);
    Value wide = OpT::create(rewriter, loc, lhs, rhs);
    rewriter.replaceOp(op, clearUnusedBits(rewriter, loc, wide, *narrow));
    return success();
  }
};

/// On i1, modular arithmetic and signed ordering coincide with bitwise
/// operations, which unlike the originals are oblivious to how a backend
/// represents `true`.
template <typename OpT, typename BitwiseOpT>
struct BooleanBinaryPattern : public OpConversionPattern<OpT> {
  using OpConversionPattern<OpT>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OpT op, typename OpT::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isBoolean(op.getType()))
      return rewriter.notifyMatchFailure(op, "not an i1 operation");
    rewriter.replaceOpWithNewOp<BitwiseOpT>(op, adaptor.getLhs(),
                                            adaptor.getRhs());
    return success();
  }
};

/// The only bit of an i1 is a leading and a trailing zero exactly if it is not
/// set.
template <typename OpT>
struct BooleanZeroCountPattern : public OpConversionPattern<OpT> {
  using OpConversionPattern<OpT>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OpT op, typename OpT::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isBoolean(op.getType()))
      return rewriter.notifyMatchFailure(op, "not an i1 operation");
    Value isSet = arith::ConstantOp::create(rewriter, op.getLoc(),
                                            rewriter.getBoolAttr(true));
    rewriter.replaceOpWithNewOp<arith::XOrIOp>(op, adaptor.getOperand(), isSet);
    return success();
  }
};

/// The number of set bits of an i1 is the i1 itself.
struct BooleanPopulationCountPattern
    : public OpConversionPattern<math::CtPopOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::CtPopOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isBoolean(op.getType()))
      return rewriter.notifyMatchFailure(op, "not an i1 operation");
    rewriter.replaceOp(op, adaptor.getOperand());
    return success();
  }
};

struct CmpIPattern : public OpConversionPattern<arith::CmpIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::CmpIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type operandType = op.getLhs().getType();
    arith::CmpIPredicate predicate = op.getPredicate();
    Location loc = op.getLoc();
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();

    if (isBoolean(operandType) && isSignedPredicate(predicate)) {
      rewriter.replaceOpWithNewOp<arith::CmpIOp>(
          op, unsignedPredicateForSignedBooleans(predicate), lhs, rhs);
      return success();
    }

    std::optional<NarrowInt> narrow = NarrowInt::get(operandType);
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not a narrow comparison");
    if (isSignedPredicate(predicate)) {
      lhs = signExtendInContainer(rewriter, loc, lhs, *narrow);
      rhs = signExtendInContainer(rewriter, loc, rhs, *narrow);
    }
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(op, predicate, lhs, rhs);
    return success();
  }
};

struct AddUIExtendedPattern
    : public OpConversionPattern<arith::AddUIExtendedOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::AddUIExtendedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<NarrowInt> narrow = NarrowInt::get(op.getSum().getType());
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not a narrow integer");
    Location loc = op.getLoc();
    Value exactSum = arith::AddIOp::create(rewriter, loc, adaptor.getLhs(),
                                           adaptor.getRhs());
    Value largestNarrowValue =
        integerConstant(rewriter, loc, narrow->container, narrow->valueMask());
    Value overflow = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::ugt, exactSum, largestNarrowValue);
    rewriter.replaceOp(
        op, {clearUnusedBits(rewriter, loc, exactSum, *narrow), overflow});
    return success();
  }
};

struct SubUIExtendedPattern
    : public OpConversionPattern<arith::SubUIExtendedOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::SubUIExtendedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<NarrowInt> narrow = NarrowInt::get(op.getDiff().getType());
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not a narrow integer");
    Location loc = op.getLoc();
    Value difference = arith::SubIOp::create(rewriter, loc, adaptor.getLhs(),
                                             adaptor.getRhs());
    Value borrow =
        arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::ult,
                              adaptor.getLhs(), adaptor.getRhs());
    rewriter.replaceOp(
        op, {clearUnusedBits(rewriter, loc, difference, *narrow), borrow});
    return success();
  }
};

/// The container-wide extended multiplication yields the 2W-bit product as
/// (low, high). The narrow results are its bits [0, N) and [N, 2N).
template <typename OpT, Operands operandKind>
struct MulExtendedPattern : public OpConversionPattern<OpT> {
  using OpConversionPattern<OpT>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OpT op, typename OpT::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<NarrowInt> narrow = NarrowInt::get(op.getLow().getType());
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not a narrow integer");
    Location loc = op.getLoc();
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();
    if (operandKind == Operands::SignExtended) {
      lhs = signExtendInContainer(rewriter, loc, lhs, *narrow);
      rhs = signExtendInContainer(rewriter, loc, rhs, *narrow);
    }
    auto product = OpT::create(rewriter, loc, lhs, rhs);

    Value width =
        integerConstant(rewriter, loc, narrow->container, narrow->width);
    Value unusedBits =
        integerConstant(rewriter, loc, narrow->container, narrow->unusedBits());
    Value highFromLowWord =
        arith::ShRUIOp::create(rewriter, loc, product.getLow(), width);
    Value highFromHighWord =
        arith::ShLIOp::create(rewriter, loc, product.getHigh(), unusedBits);
    Value high =
        arith::OrIOp::create(rewriter, loc, highFromLowWord, highFromHighWord);
    rewriter.replaceOp(
        op, {clearUnusedBits(rewriter, loc, product.getLow(), *narrow),
             clearUnusedBits(rewriter, loc, high, *narrow)});
    return success();
  }
};

struct ExtUIPattern : public OpConversionPattern<arith::ExtUIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ExtUIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getType());
    Value in = adaptor.getIn();
    if (in.getType() == resultType)
      rewriter.replaceOp(op, in);
    else
      rewriter.replaceOpWithNewOp<arith::ExtUIOp>(op, resultType, in);
    return success();
  }
};

struct ExtSIPattern : public OpConversionPattern<arith::ExtSIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ExtSIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type sourceType = op.getIn().getType();
    Type resultType = getTypeConverter()->convertType(op.getType());
    std::optional<NarrowInt> narrowResult = NarrowInt::get(op.getType());
    Value in = adaptor.getIn();

    if (isBoolean(sourceType)) {
      APInt allOnes = APInt::getAllOnes(op.getType().getIntOrFloatBitWidth())
                          .zext(resultType.getIntOrFloatBitWidth());
      rewriter.replaceOp(
          op, selectAllOnesOrZero(rewriter, loc, in, resultType, allOnes));
      return success();
    }

    if (std::optional<NarrowInt> narrowSource = NarrowInt::get(sourceType))
      in = signExtendInContainer(rewriter, loc, in, *narrowSource);
    if (in.getType() != resultType)
      in = arith::ExtSIOp::create(rewriter, loc, resultType, in);
    if (narrowResult)
      in = clearUnusedBits(rewriter, loc, in, *narrowResult);
    rewriter.replaceOp(op, in);
    return success();
  }
};

struct TruncIPattern : public OpConversionPattern<arith::TruncIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::TruncIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value in = adaptor.getIn();
    if (isBoolean(op.getType())) {
      rewriter.replaceOp(op, isLowBitSet(rewriter, loc, in));
      return success();
    }

    Type resultType = getTypeConverter()->convertType(op.getType());
    if (in.getType() != resultType)
      in = arith::TruncIOp::create(rewriter, loc, resultType, in);
    if (std::optional<NarrowInt> narrowResult = NarrowInt::get(op.getType()))
      in = clearUnusedBits(rewriter, loc, in, *narrowResult);
    rewriter.replaceOp(op, in);
    return success();
  }
};

struct SIToFPPattern : public OpConversionPattern<arith::SIToFPOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::SIToFPOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type sourceType = op.getIn().getType();
    Type resultType = op.getType();

    if (isBoolean(sourceType)) {
      Value minusOne = arith::ConstantOp::create(
          rewriter, loc, resultType, rewriter.getFloatAttr(resultType, -1.0));
      Value zero = arith::ConstantOp::create(
          rewriter, loc, resultType, rewriter.getFloatAttr(resultType, 0.0));
      rewriter.replaceOpWithNewOp<arith::SelectOp>(op, adaptor.getIn(),
                                                   minusOne, zero);
      return success();
    }

    std::optional<NarrowInt> narrow = NarrowInt::get(sourceType);
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not a narrow integer");
    rewriter.replaceOpWithNewOp<arith::SIToFPOp>(
        op, resultType,
        signExtendInContainer(rewriter, loc, adaptor.getIn(), *narrow));
    return success();
  }
};

/// Converts to the container and keeps the low bits. For every input whose
/// narrow conversion is defined this is the same value; out-of-range inputs
/// are poison in the original.
template <typename OpT>
struct FPToIntPattern : public OpConversionPattern<OpT> {
  using OpConversionPattern<OpT>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OpT op, typename OpT::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (isBoolean(op.getType())) {
      Value wide =
          OpT::create(rewriter, loc, rewriter.getI32Type(), adaptor.getIn());
      rewriter.replaceOp(op, isLowBitSet(rewriter, loc, wide));
      return success();
    }

    std::optional<NarrowInt> narrow = NarrowInt::get(op.getType());
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not a narrow integer");
    Value wide = OpT::create(rewriter, loc, narrow->container, adaptor.getIn());
    rewriter.replaceOp(op, clearUnusedBits(rewriter, loc, wide, *narrow));
    return success();
  }
};

template <typename OpT, Signedness signedness>
struct IndexCastPattern : public OpConversionPattern<OpT> {
  using OpConversionPattern<OpT>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OpT op, typename OpT::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type sourceType = op.getIn().getType();
    Type resultType = op.getType();
    Value in = adaptor.getIn();

    if (isBoolean(resultType)) {
      rewriter.replaceOp(op, isLowBitSet(rewriter, loc, in));
      return success();
    }
    if (std::optional<NarrowInt> narrowResult = NarrowInt::get(resultType)) {
      Value wide = OpT::create(rewriter, loc, narrowResult->container, in);
      rewriter.replaceOp(op,
                         clearUnusedBits(rewriter, loc, wide, *narrowResult));
      return success();
    }

    if (isBoolean(sourceType) && signedness == Signedness::Signed) {
      rewriter.replaceOp(
          op, selectAllOnesOrZero(
                  rewriter, loc, in, resultType,
                  APInt::getAllOnes(bitWidthOfIntegerOrIndex(resultType))));
      return success();
    }
    std::optional<NarrowInt> narrowSource = NarrowInt::get(sourceType);
    if (!narrowSource)
      return rewriter.notifyMatchFailure(op, "not a narrow integer");
    if (signedness == Signedness::Signed)
      in = signExtendInContainer(rewriter, loc, in, *narrowSource);
    rewriter.replaceOpWithNewOp<OpT>(op, resultType, in);
    return success();
  }
};

struct CountLeadingZerosPattern
    : public OpConversionPattern<math::CountLeadingZerosOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::CountLeadingZerosOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<NarrowInt> narrow = NarrowInt::get(op.getType());
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not a narrow integer");
    Location loc = op.getLoc();
    Value countInContainer =
        math::CountLeadingZerosOp::create(rewriter, loc, adaptor.getOperand());
    rewriter.replaceOpWithNewOp<arith::SubIOp>(
        op, countInContainer,
        integerConstant(rewriter, loc, narrow->container,
                        narrow->unusedBits()));
    return success();
  }
};

/// A sentinel bit just above the narrow value makes the count of a zero input
/// stop at the narrow width.
struct CountTrailingZerosPattern
    : public OpConversionPattern<math::CountTrailingZerosOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::CountTrailingZerosOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<NarrowInt> narrow = NarrowInt::get(op.getType());
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not a narrow integer");
    Location loc = op.getLoc();
    APInt sentinel =
        APInt::getOneBitSet(narrow->container.getWidth(), narrow->width);
    Value withSentinel = arith::OrIOp::create(
        rewriter, loc, adaptor.getOperand(),
        integerConstant(rewriter, loc, narrow->container, sentinel));
    rewriter.replaceOpWithNewOp<math::CountTrailingZerosOp>(op, withSentinel);
    return success();
  }
};

struct AbsIPattern : public OpConversionPattern<math::AbsIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::AbsIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<NarrowInt> narrow = NarrowInt::get(op.getType());
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not a narrow integer");
    Location loc = op.getLoc();
    Value magnitude = math::AbsIOp::create(
        rewriter, loc,
        signExtendInContainer(rewriter, loc, adaptor.getOperand(), *narrow));
    rewriter.replaceOp(op, clearUnusedBits(rewriter, loc, magnitude, *narrow));
    return success();
  }
};

struct FuncPattern : public OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &converter = *getTypeConverter();
    auto convertedType =
        cast<FunctionType>(converter.convertType(op.getFunctionType()));
    if (failed(rewriter.convertRegionTypes(&op.getBody(), converter)))
      return rewriter.notifyMatchFailure(op, "cannot convert block arguments");
    rewriter.modifyOpInPlace(op, [&] { op.setType(convertedType); });
    return success();
  }
};

/// lift-cf-to-scf zero-extends case values as well, so a switch converted
/// before the lift and one converted after it select the same cases.
struct SwitchPattern : public OpConversionPattern<cf::SwitchOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cf::SwitchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<APInt> caseValues;
    if (std::optional<DenseIntElementsAttr> originalValues =
            op.getCaseValues()) {
      unsigned flagWidth = adaptor.getFlag().getType().getIntOrFloatBitWidth();
      for (const APInt &value : originalValues->getValues<APInt>())
        caseValues.push_back(value.zext(flagWidth));
    }
    SmallVector<ValueRange> caseOperands;
    for (unsigned caseIndex = 0; caseIndex < caseValues.size(); ++caseIndex)
      caseOperands.push_back(adaptor.getCaseOperands()[caseIndex]);

    rewriter.replaceOpWithNewOp<cf::SwitchOp>(
        op, adaptor.getFlag(), op.getDefaultDestination(),
        adaptor.getDefaultOperands(), caseValues, op.getCaseDestinations(),
        caseOperands);
    return success();
  }
};

struct LoadPattern : public OpConversionPattern<wami::ScalarLoadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(wami::ScalarLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<NarrowInt> narrow = NarrowInt::get(op.getType());
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not an i8 or i16 access");
    rewriter.replaceOpWithNewOp<wami::LoadOp>(
        op, narrow->container, adaptor.getAddress(),
        TypeAttr::get(op.getType()), op.getAlignment(), op.getIsVolatile());
    return success();
  }
};

struct StorePattern : public OpConversionPattern<wami::ScalarStoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(wami::ScalarStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<NarrowInt> narrow = NarrowInt::get(op.getValue().getType());
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "not an i8 or i16 access");
    rewriter.replaceOpWithNewOp<wami::StoreOp>(
        op, adaptor.getAddress(), adaptor.getValue(),
        TypeAttr::get(op.getValue().getType()), op.getAlignment(),
        op.getIsVolatile());
    return success();
  }
};

} // namespace

static void populateLegalizeIntWidthsPatterns(const TypeConverter &converter,
                                              RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();

  patterns.add<RebuildWithConvertedTypes<arith::AndIOp>,
               RebuildWithConvertedTypes<arith::OrIOp>,
               RebuildWithConvertedTypes<arith::XOrIOp>,
               RebuildWithConvertedTypes<arith::DivUIOp>,
               RebuildWithConvertedTypes<arith::CeilDivUIOp>,
               RebuildWithConvertedTypes<arith::RemUIOp>,
               RebuildWithConvertedTypes<arith::ShRUIOp>,
               RebuildWithConvertedTypes<arith::MinUIOp>,
               RebuildWithConvertedTypes<arith::MaxUIOp>,
               RebuildWithConvertedTypes<arith::SelectOp>,
               RebuildWithConvertedTypes<arith::UIToFPOp>,
               RebuildWithConvertedTypes<math::CtPopOp>,
               RebuildWithConvertedTypes<func::CallOp>,
               RebuildWithConvertedTypes<func::CallIndirectOp>,
               RebuildWithConvertedTypes<func::ConstantOp>,
               RebuildWithConvertedTypes<func::ReturnOp>,
               RebuildWithConvertedTypes<wami::ReturnOp>,
               RebuildWithConvertedTypes<cf::BranchOp>,
               RebuildWithConvertedTypes<cf::CondBranchOp>>(converter, context);

  patterns.add<ConstantPattern, PoisonPattern>(converter, context);

  patterns.add<MaskedBinaryPattern<arith::AddIOp, Operands::AsStored>,
               MaskedBinaryPattern<arith::SubIOp, Operands::AsStored>,
               MaskedBinaryPattern<arith::MulIOp, Operands::AsStored>,
               MaskedBinaryPattern<arith::ShLIOp, Operands::AsStored>,
               MaskedBinaryPattern<arith::ShRSIOp, Operands::SignExtended,
                                   Operands::AsStored>,
               MaskedBinaryPattern<arith::DivSIOp, Operands::SignExtended>,
               MaskedBinaryPattern<arith::CeilDivSIOp, Operands::SignExtended>,
               MaskedBinaryPattern<arith::FloorDivSIOp, Operands::SignExtended>,
               MaskedBinaryPattern<arith::RemSIOp, Operands::SignExtended>,
               MaskedBinaryPattern<arith::MinSIOp, Operands::SignExtended>,
               MaskedBinaryPattern<arith::MaxSIOp, Operands::SignExtended>>(
      converter, context);

  patterns.add<BooleanBinaryPattern<arith::AddIOp, arith::XOrIOp>,
               BooleanBinaryPattern<arith::SubIOp, arith::XOrIOp>,
               BooleanBinaryPattern<arith::MulIOp, arith::AndIOp>,
               BooleanBinaryPattern<arith::MinSIOp, arith::OrIOp>,
               BooleanBinaryPattern<arith::MaxSIOp, arith::AndIOp>>(converter,
                                                                    context);

  patterns
      .add<CmpIPattern, AddUIExtendedPattern, SubUIExtendedPattern,
           MulExtendedPattern<arith::MulUIExtendedOp, Operands::AsStored>,
           MulExtendedPattern<arith::MulSIExtendedOp, Operands::SignExtended>>(
          converter, context);

  patterns.add<ExtUIPattern, ExtSIPattern, TruncIPattern, SIToFPPattern,
               FPToIntPattern<arith::FPToSIOp>, FPToIntPattern<arith::FPToUIOp>,
               IndexCastPattern<arith::IndexCastOp, Signedness::Signed>,
               IndexCastPattern<arith::IndexCastUIOp, Signedness::Unsigned>>(
      converter, context);

  patterns.add<CountLeadingZerosPattern, CountTrailingZerosPattern, AbsIPattern,
               BooleanPopulationCountPattern,
               BooleanZeroCountPattern<math::CountLeadingZerosOp>,
               BooleanZeroCountPattern<math::CountTrailingZerosOp>>(converter,
                                                                    context);

  patterns.add<FuncPattern, SwitchPattern, LoadPattern, StorePattern>(converter,
                                                                      context);

  scf::populateSCFStructuralTypeConversions(converter, patterns);
}

/// Operations on i1 whose result depends on reading `true` as -1 or on
/// wrap-around at one bit. A backend that keeps i1 as 0/1 in a wider register
/// computes them wrongly, so they must not survive this pass.
static bool isSensitiveToBooleanRepresentation(Operation *op) {
  if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::MinSIOp,
          arith::MaxSIOp, arith::DivSIOp, arith::RemSIOp, arith::CeilDivSIOp,
          arith::FloorDivSIOp, arith::AddUIExtendedOp, arith::SubUIExtendedOp,
          arith::MulSIExtendedOp, arith::MulUIExtendedOp,
          math::CountLeadingZerosOp, math::CountTrailingZerosOp, math::CtPopOp,
          math::AbsIOp>(op))
    return isBoolean(op->getResult(0).getType());
  if (auto compare = dyn_cast<arith::CmpIOp>(op))
    return isBoolean(compare.getLhs().getType()) &&
           isSignedPredicate(compare.getPredicate());
  if (isa<arith::ExtSIOp, arith::SIToFPOp, arith::IndexCastOp>(op) &&
      isBoolean(op->getOperand(0).getType()))
    return true;
  if (isa<arith::TruncIOp, arith::FPToSIOp, arith::FPToUIOp, arith::IndexCastOp,
          arith::IndexCastUIOp>(op))
    return isBoolean(op->getResult(0).getType());
  return false;
}

static bool mentionsNarrowInt(Operation *op, const TypeConverter &converter) {
  if (!converter.isLegal(op))
    return true;
  for (Region &region : op->getRegions())
    for (Block &block : region)
      if (!converter.isLegal(block.getArgumentTypes()))
        return true;
  if (auto function = dyn_cast<FunctionOpInterface>(op))
    return !converter.isLegal(function.getFunctionType());
  return false;
}

static bool isLegalized(Operation *op, const TypeConverter &converter) {
  return !mentionsNarrowInt(op, converter) &&
         !isSensitiveToBooleanRepresentation(op);
}

/// Rejects the inputs for which converting types one-to-one would change the
/// meaning of the program without any operation failing to legalize.
static LogicalResult checkConvertible(Operation *root,
                                      const TypeConverter &converter) {
  LogicalResult result = success();
  root->walk([&](Operation *op) {
    if (auto function = dyn_cast<func::FuncOp>(op)) {
      bool isPrivateDefinition = function.isPrivate() && !function.isExternal();
      if (!isPrivateDefinition &&
          !converter.isLegal(function.getFunctionType())) {
        function.emitError()
            << "narrow integer in the signature of a function that is not a "
               "private definition: how it is extended at the boundary is "
               "an ABI decision the frontend has to make";
        result = failure();
      }
      return;
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (!converter.isLegal(loop.getInductionVar().getType())) {
        loop.emitError()
            << "scf.for with a narrow integer induction variable is not "
               "supported: its wrap-around and signed bound comparison do "
               "not carry over to a wider type";
        result = failure();
      }
    }
  });
  return result;
}

namespace {

struct LegalizeIntWidths final
    : impl::LegalizeIntWidthsBase<LegalizeIntWidths> {
  using LegalizeIntWidthsBase::LegalizeIntWidthsBase;

  void runOnOperation() override {
    Operation *module = getOperation();
    IntWidthConverter converter;
    if (failed(checkConvertible(module, converter)))
      return signalPassFailure();

    ConversionTarget target(getContext());
    target.markUnknownOpDynamicallyLegal(
        [&](Operation *op) { return isLegalized(op, converter); });

    RewritePatternSet patterns(&getContext());
    populateLegalizeIntWidthsPatterns(converter, patterns);

    ConversionConfig config;
    config.foldingMode = DialectConversionFoldingMode::Never;
    if (failed(applyPartialConversion(module, target, std::move(patterns),
                                      config)))
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::transforms
