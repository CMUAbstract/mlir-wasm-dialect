//===- ExpandWideInts.cpp - Integers wider than 64 bits as two i64 --------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Expands every integer of 65 to 128 bits into two i64 words (lo, hi). The
// bits of `hi` above the integer's width are always zero.
//
//===----------------------------------------------------------------------===//

#include "Signedness.h"
#include "Transforms/TransformsPasses.h"
#include "WAMI/WAMIOps.h"
#include "WordPairExpansion.h"

#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_EXPANDWIDEINTS
#include "Transforms/TransformsPasses.h.inc"

static bool isWiderThanWord(Type type) {
  auto integer = dyn_cast<IntegerType>(type);
  return integer && integer.getWidth() > wordBits;
}

static bool isWideInteger(Type type) {
  return isWiderThanWord(type) &&
         cast<IntegerType>(type).getWidth() <= pairBits;
}

static bool isWiderThanPair(Type type) {
  return isWiderThanWord(type) && !isWideInteger(type);
}

static unsigned wideWidth(Type type) {
  assert(isWideInteger(type));
  return cast<IntegerType>(type).getWidth();
}

static bool isWordOrNarrower(Type type) {
  return isa<IntegerType>(type) && !isWiderThanWord(type);
}

static Value clearBitsAboveWidth(WordBuilder &words, Value hi, unsigned width) {
  if (width == pairBits)
    return hi;
  return words.bitAnd(
      hi, words.constant(llvm::maskTrailingOnes<uint64_t>(width - wordBits)));
}

static WordPair clearBitsAboveWidth(WordBuilder &words, WordPair value,
                                    unsigned width) {
  return {value.lo, clearBitsAboveWidth(words, value.hi, width)};
}

static WordPair signExtendToPair(WordBuilder &words, WordPair value,
                                 unsigned width) {
  if (width == pairBits)
    return value;
  unsigned unusedBits = pairBits - width;
  return {value.lo, words.ashr(words.shl(value.hi, unusedBits), unusedBits)};
}

static Value signWord(WordBuilder &words, Value word) {
  return words.ashr(word, wordBits - 1);
}

static arith::CmpIPredicate unsignedPredicate(arith::CmpIPredicate predicate) {
  switch (predicate) {
  case arith::CmpIPredicate::slt:
    return arith::CmpIPredicate::ult;
  case arith::CmpIPredicate::sle:
    return arith::CmpIPredicate::ule;
  case arith::CmpIPredicate::sgt:
    return arith::CmpIPredicate::ugt;
  case arith::CmpIPredicate::sge:
    return arith::CmpIPredicate::uge;
  default:
    return predicate;
  }
}

static Value compare(WordBuilder &words, arith::CmpIPredicate predicate,
                     WordPair lhs, WordPair rhs, unsigned width) {
  if (predicate == arith::CmpIPredicate::eq ||
      predicate == arith::CmpIPredicate::ne) {
    Value lowDifference = words.bitXor(lhs.lo, rhs.lo);
    Value highDifference = words.bitXor(lhs.hi, rhs.hi);
    Value difference = words.bitOr(lowDifference, highDifference);
    return words.cmp(predicate, difference, words.constant(0));
  }
  if (isSignedPredicate(predicate)) {
    lhs = signExtendToPair(words, lhs, width);
    rhs = signExtendToPair(words, rhs, width);
  }
  Value highWordsEqual = words.cmp(arith::CmpIPredicate::eq, lhs.hi, rhs.hi);
  Value lowComparison = words.cmp(unsignedPredicate(predicate), lhs.lo, rhs.lo);
  Value highComparison = words.cmp(predicate, lhs.hi, rhs.hi);
  return words.select(highWordsEqual, lowComparison, highComparison);
}

static WordPair addPairs(WordBuilder &words, WordPair lhs, WordPair rhs) {
  Value lo = words.add(lhs.lo, rhs.lo);
  Value carry = words.zeroExtend(
      words.cmp(arith::CmpIPredicate::ult, lo, lhs.lo), lo.getType());
  return {lo, words.add(words.add(lhs.hi, rhs.hi), carry)};
}

static WordPair subtractPairs(WordBuilder &words, WordPair lhs, WordPair rhs) {
  Value borrow = words.zeroExtend(
      words.cmp(arith::CmpIPredicate::ult, lhs.lo, rhs.lo), lhs.lo.getType());
  return {words.sub(lhs.lo, rhs.lo),
          words.sub(words.sub(lhs.hi, rhs.hi), borrow)};
}

static std::optional<APInt> constantPairValue(WordPair value) {
  APInt lo;
  APInt hi;
  if (!matchPattern(value.lo, m_ConstantInt(&lo)) ||
      !matchPattern(value.hi, m_ConstantInt(&hi)))
    return std::nullopt;
  return (hi.zext(pairBits) << wordBits) | lo.zext(pairBits);
}

namespace {

enum class ShiftKind { Left, LogicalRight, ArithmeticRight };

} // namespace

static WordPair shiftLeftByConstant(WordBuilder &words, WordPair value,
                                    unsigned amount) {
  if (amount == 0)
    return value;
  if (amount == wordBits)
    return {words.constant(0), value.lo};
  if (amount > wordBits)
    return {words.constant(0), words.shl(value.lo, amount - wordBits)};
  Value lo = words.shl(value.lo, amount);
  Value keptHigh = words.shl(value.hi, amount);
  Value crossingBits = words.lshr(value.lo, wordBits - amount);
  return {lo, words.bitOr(keptHigh, crossingBits)};
}

static WordPair shiftRightByConstant(WordBuilder &words, WordPair value,
                                     unsigned amount, bool isArithmetic) {
  auto shiftHigh = [&](unsigned highAmount) {
    return isArithmetic ? words.ashr(value.hi, highAmount)
                        : words.lshr(value.hi, highAmount);
  };
  auto vacatedHigh = [&] {
    return isArithmetic ? signWord(words, value.hi) : words.constant(0);
  };
  if (amount == 0)
    return value;
  if (amount == wordBits)
    return {value.hi, vacatedHigh()};
  if (amount > wordBits)
    return {shiftHigh(amount - wordBits), vacatedHigh()};
  Value keptLow = words.lshr(value.lo, amount);
  Value crossingBits = words.shl(value.hi, wordBits - amount);
  Value lo = words.bitOr(keptLow, crossingBits);
  return {lo, shiftHigh(amount)};
}

static WordPair shiftByConstant(WordBuilder &words, ShiftKind kind,
                                WordPair value, unsigned amount) {
  if (kind == ShiftKind::Left)
    return shiftLeftByConstant(words, value, amount);
  return shiftRightByConstant(words, value, amount,
                              kind == ShiftKind::ArithmeticRight);
}

static StringRef shiftRuntimeFunction(ShiftKind kind) {
  switch (kind) {
  case ShiftKind::Left:
    return "__ashlti3";
  case ShiftKind::LogicalRight:
    return "__lshrti3";
  case ShiftKind::ArithmeticRight:
    return "__ashrti3";
  }
  llvm_unreachable("unknown shift kind");
}

namespace {

struct ExpandConstant : OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto value = dyn_cast<IntegerAttr>(op.getValue());
    if (!value || !isWideInteger(op.getType()))
      return rewriter.notifyMatchFailure(op, "not a wide integer constant");
    WordBuilder words(rewriter, op.getLoc());
    return replaceWithPair(rewriter, op, words.constantPair(value.getValue()));
  }
};

template <typename Op> struct ExpandBitwise : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Op op, typename ExpandBitwise::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordPair lhs = asWordPair(adaptor.getLhs());
    WordPair rhs = asWordPair(adaptor.getRhs());
    Value lo = Op::create(rewriter, op.getLoc(), lhs.lo, rhs.lo);
    Value hi = Op::create(rewriter, op.getLoc(), lhs.hi, rhs.hi);
    return replaceWithPair(rewriter, op, WordPair{lo, hi});
  }
};

template <typename Op, WordPair (*expand)(WordBuilder &, WordPair, WordPair)>
struct ExpandAddSub : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Op op, typename ExpandAddSub::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    WordPair lhs = asWordPair(adaptor.getLhs());
    WordPair rhs = asWordPair(adaptor.getRhs());
    return replaceWithPair(rewriter, op,
                           clearBitsAboveWidth(words, expand(words, lhs, rhs),
                                               wideWidth(op.getType())));
  }
};

template <typename Op> struct ExpandToRuntimeBinary : RuntimeCallPattern<Op> {
  ExpandToRuntimeBinary(const TypeConverter &converter, MLIRContext *context,
                        RuntimeFunctions &runtimeFunctions, StringRef callee,
                        Signedness signedness)
      : RuntimeCallPattern<Op>(converter, context, runtimeFunctions),
        callee(callee), signedness(signedness) {}

  LogicalResult
  matchAndRewrite(Op op,
                  typename ExpandToRuntimeBinary::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    unsigned width = wideWidth(op.getType());
    WordPair lhs = asWordPair(adaptor.getLhs());
    WordPair rhs = asWordPair(adaptor.getRhs());
    if (signedness == Signedness::Signed) {
      lhs = signExtendToPair(words, lhs, width);
      rhs = signExtendToPair(words, rhs, width);
    }
    RuntimeCallBuilder calls = this->runtimeCalls(words);
    FailureOr<WordPair> result =
        calls.callReturningPair(callee, {lhs.lo, lhs.hi, rhs.lo, rhs.hi});
    if (failed(result))
      return failure();
    return replaceWithPair(rewriter, op,
                           clearBitsAboveWidth(words, *result, width));
  }

  StringRef callee;
  Signedness signedness;
};

template <typename Op, ShiftKind kind>
struct ExpandShift : RuntimeCallPattern<Op> {
  using RuntimeCallPattern<Op>::RuntimeCallPattern;

  LogicalResult
  matchAndRewrite(Op op, typename ExpandShift::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    unsigned width = wideWidth(op.getType());
    WordPair value = asWordPair(adaptor.getLhs());
    WordPair amount = asWordPair(adaptor.getRhs());
    if (kind == ShiftKind::ArithmeticRight)
      value = signExtendToPair(words, value, width);

    FailureOr<WordPair> shifted = shift(words, value, amount, width);
    if (failed(shifted))
      return failure();
    return replaceWithPair(rewriter, op,
                           clearBitsAboveWidth(words, *shifted, width));
  }

  // A shift by at least the width is poison; any value refines it.
  static WordPair oversizedShiftResult(WordBuilder &words) {
    return {words.constant(0), words.constant(0)};
  }

  FailureOr<WordPair> shift(WordBuilder &words, WordPair value, WordPair amount,
                            unsigned width) const {
    if (std::optional<APInt> constantAmount = constantPairValue(amount)) {
      if (constantAmount->uge(width))
        return oversizedShiftResult(words);
      return shiftByConstant(words, kind, value,
                             constantAmount->getZExtValue());
    }
    RuntimeCallBuilder calls = this->runtimeCalls(words);
    Value amountI32 =
        words.truncate(amount.lo, words.getBuilder().getI32Type());
    return calls.callReturningPair(shiftRuntimeFunction(kind),
                                   {value.lo, value.hi, amountI32});
  }
};

struct ExpandCmpI : OpConversionPattern<arith::CmpIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::CmpIOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    return replaceWithValue(rewriter, op,
                            compare(words, op.getPredicate(),
                                    asWordPair(adaptor.getLhs()),
                                    asWordPair(adaptor.getRhs()),
                                    wideWidth(op.getLhs().getType())));
  }
};

template <typename Op, arith::CmpIPredicate keepLhsWhen>
struct ExpandMinMax : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Op op, typename ExpandMinMax::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    WordPair lhs = asWordPair(adaptor.getLhs());
    WordPair rhs = asWordPair(adaptor.getRhs());
    Value keepLhs =
        compare(words, keepLhsWhen, lhs, rhs, wideWidth(op.getType()));
    return replaceWithPair(rewriter, op, words.select(keepLhs, lhs, rhs));
  }
};

struct ExpandTruncI : OpConversionPattern<arith::TruncIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::TruncIOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    WordPair source = asWordPair(adaptor.getIn());
    if (isWordOrNarrower(op.getType()))
      return replaceWithValue(rewriter, op,
                              words.truncate(source.lo, op.getType()));
    return replaceWithPair(
        rewriter, op,
        clearBitsAboveWidth(words, source, wideWidth(op.getType())));
  }
};

struct ExpandExtUI : OpConversionPattern<arith::ExtUIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ExtUIOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getIn().size() == 2)
      return replaceWithPair(rewriter, op, asWordPair(adaptor.getIn()));
    WordBuilder words(rewriter, op.getLoc());
    Value lo = words.zeroExtend(adaptor.getIn().front(), rewriter.getI64Type());
    return replaceWithPair(rewriter, op, WordPair{lo, words.constant(0)});
  }
};

struct ExpandExtSI : OpConversionPattern<arith::ExtSIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ExtSIOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    return replaceWithPair(
        rewriter, op,
        clearBitsAboveWidth(words, signExtendedSource(words, op, adaptor),
                            wideWidth(op.getType())));
  }

  static WordPair signExtendedSource(WordBuilder &words, arith::ExtSIOp op,
                                     OneToNOpAdaptor adaptor) {
    if (adaptor.getIn().size() == 2)
      return signExtendToPair(words, asWordPair(adaptor.getIn()),
                              wideWidth(op.getIn().getType()));
    Value lo = words.signExtend(adaptor.getIn().front(),
                                words.getBuilder().getI64Type());
    return {lo, signWord(words, lo)};
  }
};

struct ExpandCtPop : OpConversionPattern<math::CtPopOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::CtPopOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    WordPair value = asWordPair(adaptor.getOperand());
    Value lowCount = math::CtPopOp::create(rewriter, op.getLoc(), value.lo);
    Value highCount = math::CtPopOp::create(rewriter, op.getLoc(), value.hi);
    Value count = words.add(lowCount, highCount);
    return replaceWithPair(rewriter, op, WordPair{count, words.constant(0)});
  }
};

struct ExpandCtLz : OpConversionPattern<math::CountLeadingZerosOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::CountLeadingZerosOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    Location loc = op.getLoc();
    WordPair value = asWordPair(adaptor.getOperand());
    Value highIsZero =
        words.cmp(arith::CmpIPredicate::eq, value.hi, words.constant(0));
    Value inLow = math::CountLeadingZerosOp::create(rewriter, loc, value.lo);
    Value throughLow = words.add(inLow, words.constant(wordBits));
    Value inHigh = math::CountLeadingZerosOp::create(rewriter, loc, value.hi);
    Value inPair = words.select(highIsZero, throughLow, inHigh);
    unsigned bitsAboveWidth = pairBits - wideWidth(op.getType());
    Value count = words.sub(inPair, words.constant(bitsAboveWidth));
    return replaceWithPair(rewriter, op, WordPair{count, words.constant(0)});
  }
};

struct ExpandCtTz : OpConversionPattern<math::CountTrailingZerosOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::CountTrailingZerosOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    Location loc = op.getLoc();
    WordPair value = asWordPair(adaptor.getOperand());
    unsigned width = wideWidth(op.getType());
    Value boundedHigh = value.hi;
    if (width < pairBits)
      boundedHigh = words.bitOr(
          value.hi, words.constant(uint64_t(1) << (width - wordBits)));
    Value lowIsZero =
        words.cmp(arith::CmpIPredicate::eq, value.lo, words.constant(0));
    Value inHigh =
        math::CountTrailingZerosOp::create(rewriter, loc, boundedHigh);
    Value throughHigh = words.add(inHigh, words.constant(wordBits));
    Value inLow = math::CountTrailingZerosOp::create(rewriter, loc, value.lo);
    Value count = words.select(lowIsZero, throughHigh, inLow);
    return replaceWithPair(rewriter, op, WordPair{count, words.constant(0)});
  }
};

struct ExpandAbsI : OpConversionPattern<math::AbsIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::AbsIOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    unsigned width = wideWidth(op.getType());
    WordPair value =
        signExtendToPair(words, asWordPair(adaptor.getOperand()), width);
    Value sign = signWord(words, value.hi);
    WordPair signPair = {sign, sign};
    WordPair flipped = {words.bitXor(value.lo, sign),
                        words.bitXor(value.hi, sign)};
    return replaceWithPair(
        rewriter, op,
        clearBitsAboveWidth(words, subtractPairs(words, flipped, signPair),
                            width));
  }
};

} // namespace

static StringRef intToFloatRuntimeFunction(Type floatType, Signedness sign) {
  bool isSigned = sign == Signedness::Signed;
  if (floatType.isF32())
    return isSigned ? "__floattisf" : "__floatuntisf";
  if (floatType.isF64())
    return isSigned ? "__floattidf" : "__floatuntidf";
  if (floatType.isF128())
    return isSigned ? "__floattitf" : "__floatuntitf";
  return {};
}

static StringRef floatToIntRuntimeFunction(Type floatType, Signedness sign) {
  bool isSigned = sign == Signedness::Signed;
  if (floatType.isF32())
    return isSigned ? "__fixsfti" : "__fixunssfti";
  if (floatType.isF64())
    return isSigned ? "__fixdfti" : "__fixunsdfti";
  if (floatType.isF128())
    return isSigned ? "__fixtfti" : "__fixunstfti";
  return {};
}

static WordPair wordsOfF128(WordBuilder &words, Value value) {
  Value temporary = words.allocatePair();
  wami::createStore(words.getBuilder(), words.getLoc(), temporary, value);
  return words.loadPair(temporary);
}

static Value f128FromWords(WordBuilder &words, WordPair value) {
  Value temporary = words.allocatePair();
  words.storePair(temporary, value);
  return wami::createLoad(words.getBuilder(), words.getLoc(),
                          words.getBuilder().getF128Type(), temporary);
}

namespace {

template <typename Op, Signedness signedness>
struct ExpandIntToFloat : RuntimeCallPattern<Op> {
  using RuntimeCallPattern<Op>::RuntimeCallPattern;

  LogicalResult
  matchAndRewrite(Op op, typename ExpandIntToFloat::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type floatType = op.getType();
    StringRef callee = intToFloatRuntimeFunction(floatType, signedness);
    if (callee.empty())
      return rewriter.notifyMatchFailure(op, "unsupported float type");

    WordBuilder words(rewriter, op.getLoc());
    WordPair source = asWordPair(adaptor.getIn());
    if (signedness == Signedness::Signed)
      source = signExtendToPair(words, source, wideWidth(op.getIn().getType()));
    RuntimeCallBuilder calls = this->runtimeCalls(words);
    if (!floatType.isF128())
      return replaceWithValue(
          rewriter, op,
          calls.callReturningScalar(callee, {source.lo, source.hi}, floatType));
    FailureOr<Value> resultAddress =
        calls.callReturningThroughMemory(callee, {source.lo, source.hi});
    if (failed(resultAddress))
      return failure();
    rewriter.replaceOp(
        op, wami::createLoad(rewriter, op.getLoc(), floatType, *resultAddress));
    return success();
  }
};

template <typename Op, Signedness signedness>
struct ExpandFloatToInt : RuntimeCallPattern<Op> {
  using RuntimeCallPattern<Op>::RuntimeCallPattern;

  LogicalResult
  matchAndRewrite(Op op, typename ExpandFloatToInt::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value source = adaptor.getIn().front();
    Type floatType = source.getType();
    StringRef callee = floatToIntRuntimeFunction(floatType, signedness);
    if (callee.empty())
      return rewriter.notifyMatchFailure(op, "unsupported float type");

    WordBuilder words(rewriter, op.getLoc());
    SmallVector<Value, 2> arguments = {source};
    if (floatType.isF128()) {
      WordPair sourceWords = wordsOfF128(words, source);
      arguments = {sourceWords.lo, sourceWords.hi};
    }
    RuntimeCallBuilder calls = this->runtimeCalls(words);
    FailureOr<WordPair> result = calls.callReturningPair(callee, arguments);
    if (failed(result))
      return failure();
    return replaceWithPair(
        rewriter, op,
        clearBitsAboveWidth(words, *result, wideWidth(op.getType())));
  }
};

struct ExpandBitcast : OpConversionPattern<arith::BitcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::BitcastOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    if (op.getType().isF128())
      return replaceWithValue(
          rewriter, op, f128FromWords(words, asWordPair(adaptor.getIn())));
    if (op.getIn().getType().isF128())
      return replaceWithPair(rewriter, op,
                             wordsOfF128(words, adaptor.getIn().front()));
    return rewriter.notifyMatchFailure(op, "not a cast between i128 and f128");
  }
};

} // namespace

static void populateWideIntPatterns(RewritePatternSet &patterns,
                                    const TypeConverter &converter,
                                    RuntimeFunctions &runtimeFunctions) {
  MLIRContext *context = patterns.getContext();
  patterns.add<ExpandConstant, ExpandBitwise<arith::AndIOp>,
               ExpandBitwise<arith::OrIOp>, ExpandBitwise<arith::XOrIOp>,
               ExpandAddSub<arith::AddIOp, addPairs>,
               ExpandAddSub<arith::SubIOp, subtractPairs>, ExpandCmpI,
               ExpandMinMax<arith::MaxSIOp, arith::CmpIPredicate::sgt>,
               ExpandMinMax<arith::MaxUIOp, arith::CmpIPredicate::ugt>,
               ExpandMinMax<arith::MinSIOp, arith::CmpIPredicate::slt>,
               ExpandMinMax<arith::MinUIOp, arith::CmpIPredicate::ult>,
               ExpandTruncI, ExpandExtUI, ExpandExtSI, ExpandCtPop, ExpandCtLz,
               ExpandCtTz, ExpandAbsI, ExpandBitcast>(converter, context);

  patterns.add<ExpandShift<arith::ShLIOp, ShiftKind::Left>,
               ExpandShift<arith::ShRUIOp, ShiftKind::LogicalRight>,
               ExpandShift<arith::ShRSIOp, ShiftKind::ArithmeticRight>,
               ExpandIntToFloat<arith::SIToFPOp, Signedness::Signed>,
               ExpandIntToFloat<arith::UIToFPOp, Signedness::Unsigned>,
               ExpandFloatToInt<arith::FPToSIOp, Signedness::Signed>,
               ExpandFloatToInt<arith::FPToUIOp, Signedness::Unsigned>>(
      converter, context, runtimeFunctions);

  patterns.add<ExpandToRuntimeBinary<arith::MulIOp>>(
      converter, context, runtimeFunctions, "__multi3", Signedness::Unsigned);
  patterns.add<ExpandToRuntimeBinary<arith::DivSIOp>>(
      converter, context, runtimeFunctions, "__divti3", Signedness::Signed);
  patterns.add<ExpandToRuntimeBinary<arith::DivUIOp>>(
      converter, context, runtimeFunctions, "__udivti3", Signedness::Unsigned);
  patterns.add<ExpandToRuntimeBinary<arith::RemSIOp>>(
      converter, context, runtimeFunctions, "__modti3", Signedness::Signed);
  patterns.add<ExpandToRuntimeBinary<arith::RemUIOp>>(
      converter, context, runtimeFunctions, "__umodti3", Signedness::Unsigned);
}

namespace {

struct ExpandWideInts final : impl::ExpandWideIntsBase<ExpandWideInts> {
  using ExpandWideIntsBase::ExpandWideIntsBase;

  void runOnOperation() override {
    WordPairTypeConverter converter(isWideInteger, isWiderThanPair);
    auto populate = [&](RewritePatternSet &patterns,
                        RuntimeFunctions &runtimeFunctions) {
      populateWideIntPatterns(patterns, converter, runtimeFunctions);
    };
    if (failed(expandToWordPairs(getOperation(), converter, populate)))
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::transforms
