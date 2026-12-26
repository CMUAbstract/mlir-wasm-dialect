//===- ExpandF128.cpp - IEEE binary128 values as two i64 ------------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Expands every f128 value into the two i64 words (lo, hi) of its IEEE
// binary128 bit pattern and maps f128 arithmetic to the soft-float routines of
// compiler-rt and the long double functions of the C library.
//
//===----------------------------------------------------------------------===//

#include "Signedness.h"
#include "Transforms/TransformsPasses.h"
#include "WAMI/WAMIOps.h"
#include "WordPairExpansion.h"

#include "mlir/Dialect/Math/IR/Math.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_EXPANDF128
#include "Transforms/TransformsPasses.h.inc"

static constexpr uint64_t signBitOfHighWord = uint64_t(1) << 63;
static constexpr uint64_t magnitudeOfHighWord = ~signBitOfHighWord;
static constexpr uint64_t exponentOfHighWord = 0x7fff000000000000;

static bool isF128(Type type) { return type.isF128(); }
static bool rejectNothing(Type) { return false; }

static Value magnitudeOfHigh(WordBuilder &words, WordPair value) {
  return words.bitAnd(value.hi, words.constant(magnitudeOfHighWord));
}

namespace {

struct ExpandConstant : OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto value = dyn_cast<FloatAttr>(op.getValue());
    if (!value || !isF128(op.getType()))
      return rewriter.notifyMatchFailure(op, "not an f128 constant");
    WordBuilder words(rewriter, op.getLoc());
    return replaceWithPair(
        rewriter, op, words.constantPair(value.getValue().bitcastToAPInt()));
  }
};

template <typename Op> struct ExpandToRuntimeCall : RuntimeCallPattern<Op> {
  ExpandToRuntimeCall(const TypeConverter &converter, MLIRContext *context,
                      RuntimeFunctions &runtimeFunctions, StringRef callee)
      : RuntimeCallPattern<Op>(converter, context, runtimeFunctions),
        callee(callee) {}

  LogicalResult
  matchAndRewrite(Op op, typename ExpandToRuntimeCall::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    for (Value operand : op->getOperands())
      if (!isF128(operand.getType()) && !operand.getType().isInteger(32))
        return rewriter.notifyMatchFailure(op, "unsupported operand type");
    WordBuilder words(rewriter, op.getLoc());
    RuntimeCallBuilder calls = this->runtimeCalls(words);
    return replaceWithPair(
        rewriter, op,
        calls.callReturningPair(callee, flattenValues(adaptor.getOperands())));
  }

  StringRef callee;
};

struct ExpandNeg : OpConversionPattern<arith::NegFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::NegFOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    WordPair value = asWordPair(adaptor.getOperand());
    Value hi = words.bitXor(value.hi, words.constant(signBitOfHighWord));
    return replaceWithPair(rewriter, op, WordPair{value.lo, hi});
  }
};

struct ExpandAbs : OpConversionPattern<math::AbsFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::AbsFOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    WordPair value = asWordPair(adaptor.getOperand());
    return replaceWithPair(rewriter, op,
                           WordPair{value.lo, magnitudeOfHigh(words, value)});
  }
};

struct ExpandCopySign : OpConversionPattern<math::CopySignOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::CopySignOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    WordPair magnitude = asWordPair(adaptor.getLhs());
    WordPair sign = asWordPair(adaptor.getRhs());
    Value magnitudeBits = magnitudeOfHigh(words, magnitude);
    Value signBit = words.bitAnd(sign.hi, words.constant(signBitOfHighWord));
    Value hi = words.bitOr(magnitudeBits, signBit);
    return replaceWithPair(rewriter, op, WordPair{magnitude.lo, hi});
  }
};

/// One compiler-rt comparison call and the test of its i32 result against 0.
///
/// __eqtf2, __netf2, __lttf2 and __letf2 return -1 (less), 0 (equal) or 1
/// (greater or unordered); __gttf2 and __getf2 return -1 (less or unordered),
/// 0 or 1; __unordtf2 returns non-zero iff an operand is a NaN.
struct RuntimeComparison {
  StringRef callee;
  arith::CmpIPredicate resultAgainstZero;
};

enum class Combination { Single, Conjunction, Disjunction };

struct ComparisonPlan {
  Combination combination;
  RuntimeComparison first;
  RuntimeComparison second = {};
};

} // namespace

static std::optional<ComparisonPlan>
comparisonPlan(arith::CmpFPredicate predicate) {
  using P = arith::CmpIPredicate;
  RuntimeComparison isUnordered = {"__unordtf2", P::ne};
  RuntimeComparison isOrdered = {"__unordtf2", P::eq};
  switch (predicate) {
  case arith::CmpFPredicate::OEQ:
    return ComparisonPlan{Combination::Single, {"__eqtf2", P::eq}};
  case arith::CmpFPredicate::OGT:
    return ComparisonPlan{Combination::Single, {"__gttf2", P::sgt}};
  case arith::CmpFPredicate::OGE:
    return ComparisonPlan{Combination::Single, {"__getf2", P::sge}};
  case arith::CmpFPredicate::OLT:
    return ComparisonPlan{Combination::Single, {"__lttf2", P::slt}};
  case arith::CmpFPredicate::OLE:
    return ComparisonPlan{Combination::Single, {"__letf2", P::sle}};
  case arith::CmpFPredicate::ONE:
    return ComparisonPlan{
        Combination::Conjunction, isOrdered, {"__eqtf2", P::ne}};
  case arith::CmpFPredicate::ORD:
    return ComparisonPlan{Combination::Single, isOrdered};
  case arith::CmpFPredicate::UEQ:
    return ComparisonPlan{
        Combination::Disjunction, isUnordered, {"__eqtf2", P::eq}};
  case arith::CmpFPredicate::UGT:
    return ComparisonPlan{Combination::Single, {"__letf2", P::sgt}};
  case arith::CmpFPredicate::UGE:
    return ComparisonPlan{Combination::Single, {"__lttf2", P::sge}};
  case arith::CmpFPredicate::ULT:
    return ComparisonPlan{Combination::Single, {"__getf2", P::slt}};
  case arith::CmpFPredicate::ULE:
    return ComparisonPlan{Combination::Single, {"__gttf2", P::sle}};
  case arith::CmpFPredicate::UNE:
    return ComparisonPlan{Combination::Single, {"__netf2", P::ne}};
  case arith::CmpFPredicate::UNO:
    return ComparisonPlan{Combination::Single, isUnordered};
  case arith::CmpFPredicate::AlwaysFalse:
  case arith::CmpFPredicate::AlwaysTrue:
    return std::nullopt;
  }
  llvm_unreachable("unknown comparison predicate");
}

namespace {

struct ExpandCmp : RuntimeCallPattern<arith::CmpFOp> {
  using RuntimeCallPattern::RuntimeCallPattern;

  LogicalResult
  matchAndRewrite(arith::CmpFOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    std::optional<ComparisonPlan> plan = comparisonPlan(op.getPredicate());
    if (!plan) {
      bool result = op.getPredicate() == arith::CmpFPredicate::AlwaysTrue;
      return replaceWithValue(rewriter, op,
                              words.constantOfType(op.getType(), result));
    }

    WordPair lhs = asWordPair(adaptor.getLhs());
    WordPair rhs = asWordPair(adaptor.getRhs());
    FailureOr<Value> first = test(words, plan->first, lhs, rhs);
    if (failed(first) || plan->combination == Combination::Single)
      return replaceWithValue(rewriter, op, first);
    FailureOr<Value> second = test(words, plan->second, lhs, rhs);
    if (failed(second))
      return failure();
    return replaceWithValue(rewriter, op,
                            plan->combination == Combination::Conjunction
                                ? words.bitAnd(*first, *second)
                                : words.bitOr(*first, *second));
  }

  FailureOr<Value> test(WordBuilder &words, RuntimeComparison comparison,
                        WordPair lhs, WordPair rhs) const {
    RuntimeCallBuilder calls = runtimeCalls(words);
    FailureOr<Value> ordering = calls.callReturningScalar(
        comparison.callee, {lhs.lo, lhs.hi, rhs.lo, rhs.hi},
        words.getBuilder().getI32Type());
    if (failed(ordering))
      return failure();
    return words.cmp(comparison.resultAgainstZero, *ordering,
                     words.constantI32(0));
  }
};

struct ExpandExt : RuntimeCallPattern<arith::ExtFOp> {
  using RuntimeCallPattern::RuntimeCallPattern;

  LogicalResult
  matchAndRewrite(arith::ExtFOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value source = adaptor.getIn().front();
    StringRef callee = source.getType().isF32()   ? "__extendsftf2"
                       : source.getType().isF64() ? "__extenddftf2"
                                                  : "";
    if (callee.empty())
      return rewriter.notifyMatchFailure(op, "unsupported source type");
    WordBuilder words(rewriter, op.getLoc());
    RuntimeCallBuilder calls = runtimeCalls(words);
    return replaceWithPair(rewriter, op,
                           calls.callReturningPair(callee, {source}));
  }
};

struct ExpandTrunc : RuntimeCallPattern<arith::TruncFOp> {
  using RuntimeCallPattern::RuntimeCallPattern;

  LogicalResult
  matchAndRewrite(arith::TruncFOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    StringRef callee = op.getType().isF32()   ? "__trunctfsf2"
                       : op.getType().isF64() ? "__trunctfdf2"
                                              : "";
    if (callee.empty() || op.getRoundingmode())
      return rewriter.notifyMatchFailure(op, "unsupported truncation");
    WordBuilder words(rewriter, op.getLoc());
    RuntimeCallBuilder calls = runtimeCalls(words);
    WordPair source = asWordPair(adaptor.getIn());
    return replaceWithValue(rewriter, op,
                            calls.callReturningScalar(
                                callee, {source.lo, source.hi}, op.getType()));
  }
};

enum class RuntimeIntKind { I32, I64, I128 };

} // namespace

static std::optional<RuntimeIntKind> runtimeIntKind(Type type) {
  auto integer = dyn_cast<IntegerType>(type);
  if (!integer || integer.getWidth() > pairBits)
    return std::nullopt;
  if (integer.getWidth() <= 32)
    return RuntimeIntKind::I32;
  if (integer.getWidth() <= wordBits)
    return RuntimeIntKind::I64;
  return RuntimeIntKind::I128;
}

static Type runtimeIntType(Builder &builder, RuntimeIntKind kind) {
  switch (kind) {
  case RuntimeIntKind::I32:
    return builder.getI32Type();
  case RuntimeIntKind::I64:
    return builder.getI64Type();
  case RuntimeIntKind::I128:
    return builder.getIntegerType(pairBits);
  }
  llvm_unreachable("unknown runtime integer kind");
}

static StringRef intToF128RuntimeFunction(RuntimeIntKind kind,
                                          Signedness sign) {
  bool isSigned = sign == Signedness::Signed;
  switch (kind) {
  case RuntimeIntKind::I32:
    return isSigned ? "__floatsitf" : "__floatunsitf";
  case RuntimeIntKind::I64:
    return isSigned ? "__floatditf" : "__floatunditf";
  case RuntimeIntKind::I128:
    return isSigned ? "__floattitf" : "__floatuntitf";
  }
  llvm_unreachable("unknown runtime integer kind");
}

static StringRef f128ToIntRuntimeFunction(RuntimeIntKind kind,
                                          Signedness sign) {
  bool isSigned = sign == Signedness::Signed;
  switch (kind) {
  case RuntimeIntKind::I32:
    return isSigned ? "__fixtfsi" : "__fixunstfsi";
  case RuntimeIntKind::I64:
    return isSigned ? "__fixtfdi" : "__fixunstfdi";
  case RuntimeIntKind::I128:
    return isSigned ? "__fixtfti" : "__fixunstfti";
  }
  llvm_unreachable("unknown runtime integer kind");
}

static WordPair wordsOfI128(WordBuilder &words, Value value) {
  Type word = words.getBuilder().getI64Type();
  return {words.truncate(value, word),
          words.truncate(words.lshr(value, wordBits), word)};
}

static Value i128FromWords(WordBuilder &words, WordPair value) {
  Type i128 = words.getBuilder().getIntegerType(pairBits);
  Value highBits = words.shl(words.zeroExtend(value.hi, i128), wordBits);
  Value lowBits = words.zeroExtend(value.lo, i128);
  return words.bitOr(highBits, lowBits);
}

namespace {

template <typename Op, Signedness signedness>
struct ExpandIntToF128 : RuntimeCallPattern<Op> {
  using RuntimeCallPattern<Op>::RuntimeCallPattern;

  LogicalResult
  matchAndRewrite(Op op, typename ExpandIntToF128::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value source = adaptor.getIn().front();
    std::optional<RuntimeIntKind> kind = runtimeIntKind(source.getType());
    if (!kind)
      return rewriter.notifyMatchFailure(op, "unsupported integer type");

    WordBuilder words(rewriter, op.getLoc());
    Type runtimeType = runtimeIntType(rewriter, *kind);
    Value extended = signedness == Signedness::Signed
                         ? words.signExtend(source, runtimeType)
                         : words.zeroExtend(source, runtimeType);
    SmallVector<Value, 2> arguments = {extended};
    if (*kind == RuntimeIntKind::I128) {
      WordPair extendedWords = wordsOfI128(words, extended);
      arguments = {extendedWords.lo, extendedWords.hi};
    }
    RuntimeCallBuilder calls = this->runtimeCalls(words);
    return replaceWithPair(
        rewriter, op,
        calls.callReturningPair(intToF128RuntimeFunction(*kind, signedness),
                                arguments));
  }
};

template <typename Op, Signedness signedness>
struct ExpandF128ToInt : RuntimeCallPattern<Op> {
  using RuntimeCallPattern<Op>::RuntimeCallPattern;

  LogicalResult
  matchAndRewrite(Op op, typename ExpandF128ToInt::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<RuntimeIntKind> kind = runtimeIntKind(op.getType());
    if (!kind)
      return rewriter.notifyMatchFailure(op, "unsupported integer type");

    WordBuilder words(rewriter, op.getLoc());
    WordPair source = asWordPair(adaptor.getIn());
    FailureOr<Value> converted = convert(words, *kind, source);
    if (failed(converted))
      return failure();
    return replaceWithValue(rewriter, op,
                            words.truncate(*converted, op.getType()));
  }

  FailureOr<Value> convert(WordBuilder &words, RuntimeIntKind kind,
                           WordPair source) const {
    RuntimeCallBuilder calls = this->runtimeCalls(words);
    StringRef callee = f128ToIntRuntimeFunction(kind, signedness);
    Type runtimeType = runtimeIntType(words.getBuilder(), kind);
    if (kind != RuntimeIntKind::I128)
      return calls.callReturningScalar(callee, {source.lo, source.hi},
                                       runtimeType);
    FailureOr<Value> resultAddress =
        calls.callReturningThroughMemory(callee, {source.lo, source.hi});
    if (failed(resultAddress))
      return failure();
    return wami::createLoad(words.getBuilder(), words.getLoc(), runtimeType,
                            *resultAddress);
  }
};

struct ExpandBitcast : OpConversionPattern<arith::BitcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::BitcastOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    if (op.getType().isInteger(pairBits))
      return replaceWithValue(
          rewriter, op, i128FromWords(words, asWordPair(adaptor.getIn())));
    if (op.getIn().getType().isInteger(pairBits))
      return replaceWithPair(rewriter, op,
                             wordsOfI128(words, adaptor.getIn().front()));
    return rewriter.notifyMatchFailure(op, "not a cast between f128 and i128");
  }
};

} // namespace

static Value compareWithInfinityHigh(WordBuilder &words,
                                     arith::CmpIPredicate predicate,
                                     WordPair value) {
  Value magnitude = magnitudeOfHigh(words, value);
  Value infinity = words.constant(exponentOfHighWord);
  return words.cmp(predicate, magnitude, infinity);
}

static Value compareLowWithZero(WordBuilder &words,
                                arith::CmpIPredicate predicate,
                                WordPair value) {
  return words.cmp(predicate, value.lo, words.constant(0));
}

namespace {

struct ExpandIsNaN : OpConversionPattern<math::IsNaNOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::IsNaNOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    using P = arith::CmpIPredicate;
    WordBuilder words(rewriter, op.getLoc());
    WordPair value = asWordPair(adaptor.getOperand());
    Value hasMaximumExponentOnly = compareWithInfinityHigh(words, P::eq, value);
    Value lowIsNonzero = compareLowWithZero(words, P::ne, value);
    Value payloadInLow = words.bitAnd(hasMaximumExponentOnly, lowIsNonzero);
    Value payloadInHigh = compareWithInfinityHigh(words, P::ugt, value);
    return replaceWithValue(rewriter, op,
                            words.bitOr(payloadInHigh, payloadInLow));
  }
};

struct ExpandIsInf : OpConversionPattern<math::IsInfOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::IsInfOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    using P = arith::CmpIPredicate;
    WordBuilder words(rewriter, op.getLoc());
    WordPair value = asWordPair(adaptor.getOperand());
    Value highIsInfinite = compareWithInfinityHigh(words, P::eq, value);
    Value lowIsZero = compareLowWithZero(words, P::eq, value);
    return replaceWithValue(rewriter, op,
                            words.bitAnd(highIsInfinite, lowIsZero));
  }
};

struct ExpandIsFinite : OpConversionPattern<math::IsFiniteOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::IsFiniteOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    return replaceWithValue(
        rewriter, op,
        compareWithInfinityHigh(words, arith::CmpIPredicate::ult,
                                asWordPair(adaptor.getOperand())));
  }
};

} // namespace

template <typename Op>
static void
addRuntimeCall(RewritePatternSet &patterns, const TypeConverter &converter,
               RuntimeFunctions &runtimeFunctions, StringRef callee) {
  patterns.add<ExpandToRuntimeCall<Op>>(converter, patterns.getContext(),
                                        runtimeFunctions, callee);
}

static void populateRuntimeCallPatterns(RewritePatternSet &patterns,
                                        const TypeConverter &converter,
                                        RuntimeFunctions &runtime) {
  addRuntimeCall<arith::AddFOp>(patterns, converter, runtime, "__addtf3");
  addRuntimeCall<arith::SubFOp>(patterns, converter, runtime, "__subtf3");
  addRuntimeCall<arith::MulFOp>(patterns, converter, runtime, "__multf3");
  addRuntimeCall<arith::DivFOp>(patterns, converter, runtime, "__divtf3");
  addRuntimeCall<math::FPowIOp>(patterns, converter, runtime, "__powitf2");

  addRuntimeCall<arith::RemFOp>(patterns, converter, runtime, "fmodl");
  addRuntimeCall<arith::MaxNumFOp>(patterns, converter, runtime, "fmaxl");
  addRuntimeCall<arith::MinNumFOp>(patterns, converter, runtime, "fminl");
  addRuntimeCall<math::SqrtOp>(patterns, converter, runtime, "sqrtl");
  addRuntimeCall<math::CbrtOp>(patterns, converter, runtime, "cbrtl");
  addRuntimeCall<math::FloorOp>(patterns, converter, runtime, "floorl");
  addRuntimeCall<math::CeilOp>(patterns, converter, runtime, "ceill");
  addRuntimeCall<math::TruncOp>(patterns, converter, runtime, "truncl");
  addRuntimeCall<math::RoundOp>(patterns, converter, runtime, "roundl");
  addRuntimeCall<math::ExpOp>(patterns, converter, runtime, "expl");
  addRuntimeCall<math::Exp2Op>(patterns, converter, runtime, "exp2l");
  addRuntimeCall<math::ExpM1Op>(patterns, converter, runtime, "expm1l");
  addRuntimeCall<math::LogOp>(patterns, converter, runtime, "logl");
  addRuntimeCall<math::Log2Op>(patterns, converter, runtime, "log2l");
  addRuntimeCall<math::Log10Op>(patterns, converter, runtime, "log10l");
  addRuntimeCall<math::Log1pOp>(patterns, converter, runtime, "log1pl");
  addRuntimeCall<math::SinOp>(patterns, converter, runtime, "sinl");
  addRuntimeCall<math::CosOp>(patterns, converter, runtime, "cosl");
  addRuntimeCall<math::TanOp>(patterns, converter, runtime, "tanl");
  addRuntimeCall<math::AsinOp>(patterns, converter, runtime, "asinl");
  addRuntimeCall<math::AcosOp>(patterns, converter, runtime, "acosl");
  addRuntimeCall<math::AtanOp>(patterns, converter, runtime, "atanl");
  addRuntimeCall<math::SinhOp>(patterns, converter, runtime, "sinhl");
  addRuntimeCall<math::CoshOp>(patterns, converter, runtime, "coshl");
  addRuntimeCall<math::TanhOp>(patterns, converter, runtime, "tanhl");
  addRuntimeCall<math::AsinhOp>(patterns, converter, runtime, "asinhl");
  addRuntimeCall<math::AcoshOp>(patterns, converter, runtime, "acoshl");
  addRuntimeCall<math::AtanhOp>(patterns, converter, runtime, "atanhl");
  addRuntimeCall<math::ErfOp>(patterns, converter, runtime, "erfl");
  addRuntimeCall<math::ErfcOp>(patterns, converter, runtime, "erfcl");
  addRuntimeCall<math::Atan2Op>(patterns, converter, runtime, "atan2l");
  addRuntimeCall<math::PowFOp>(patterns, converter, runtime, "powl");
  addRuntimeCall<math::FmaOp>(patterns, converter, runtime, "fmal");
}

static void populateF128Patterns(RewritePatternSet &patterns,
                                 const TypeConverter &converter,
                                 RuntimeFunctions &runtimeFunctions) {
  MLIRContext *context = patterns.getContext();
  patterns.add<ExpandConstant, ExpandNeg, ExpandAbs, ExpandCopySign,
               ExpandBitcast, ExpandIsNaN, ExpandIsInf, ExpandIsFinite>(
      converter, context);
  patterns.add<ExpandCmp, ExpandExt, ExpandTrunc,
               ExpandIntToF128<arith::SIToFPOp, Signedness::Signed>,
               ExpandIntToF128<arith::UIToFPOp, Signedness::Unsigned>,
               ExpandF128ToInt<arith::FPToSIOp, Signedness::Signed>,
               ExpandF128ToInt<arith::FPToUIOp, Signedness::Unsigned>>(
      converter, context, runtimeFunctions);
  populateRuntimeCallPatterns(patterns, converter, runtimeFunctions);
}

namespace {

struct ExpandF128 final : impl::ExpandF128Base<ExpandF128> {
  using ExpandF128Base::ExpandF128Base;

  void runOnOperation() override {
    WordPairTypeConverter converter(isF128, rejectNothing);
    auto populate = [&](RewritePatternSet &patterns,
                        RuntimeFunctions &runtimeFunctions) {
      populateF128Patterns(patterns, converter, runtimeFunctions);
    };
    if (failed(expandToWordPairs(getOperation(), converter, populate)))
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::transforms
