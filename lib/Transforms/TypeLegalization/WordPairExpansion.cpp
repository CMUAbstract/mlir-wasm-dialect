//===- WordPairExpansion.cpp - 128-bit values as two i64 words ------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "WordPairExpansion.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/UB/IR/UBOps.h"

namespace mlir::transforms {

WordPair asWordPair(ValueRange words) {
  assert(words.size() == 2 && "expected a value expanded to (lo, hi)");
  return {words[0], words[1]};
}

SmallVector<Value> flattenValues(ArrayRef<ValueRange> values) {
  SmallVector<Value> flat;
  for (ValueRange range : values)
    llvm::append_range(flat, range);
  return flat;
}

LogicalResult replaceWithPair(ConversionPatternRewriter &rewriter,
                              Operation *op, FailureOr<WordPair> words) {
  if (failed(words))
    return failure();
  rewriter.replaceOpWithMultiple(op, {ValueRange{words->lo, words->hi}});
  return success();
}

LogicalResult replaceWithValue(ConversionPatternRewriter &rewriter,
                               Operation *op, FailureOr<Value> value) {
  if (failed(value))
    return failure();
  rewriter.replaceOp(op, *value);
  return success();
}

WordPairTypeConverter::WordPairTypeConverter(TypePredicate isExpanded,
                                             TypePredicate isRejected) {
  addConversion([](Type type) { return type; });
  addConversion(
      [isExpanded, isRejected](Type type, SmallVectorImpl<Type> &converted)
          -> std::optional<LogicalResult> {
        if (isRejected(type))
          return failure();
        if (!isExpanded(type))
          return std::nullopt;
        Type word = IntegerType::get(type.getContext(), wordBits);
        converted.append({word, word});
        return success();
      });
}

Value WordBuilder::constantOfType(Type type, uint64_t value) {
  unsigned width = cast<IntegerType>(type).getWidth();
  assert(width >= wordBits || llvm::isUIntN(width, value));
  return arith::ConstantOp::create(builder, loc,
                                   IntegerAttr::get(type, APInt(width, value)));
}

Value WordBuilder::constant(uint64_t value) {
  return constantOfType(builder.getI64Type(), value);
}

Value WordBuilder::constantI32(uint32_t value) {
  return constantOfType(builder.getI32Type(), value);
}

WordPair WordBuilder::constantPair(const APInt &value) {
  APInt bits = value.zext(pairBits);
  return {constant(bits.extractBitsAsZExtValue(wordBits, 0)),
          constant(bits.extractBitsAsZExtValue(wordBits, wordBits))};
}

Value WordBuilder::add(Value lhs, Value rhs) {
  return arith::AddIOp::create(builder, loc, lhs, rhs);
}

Value WordBuilder::sub(Value lhs, Value rhs) {
  return arith::SubIOp::create(builder, loc, lhs, rhs);
}

Value WordBuilder::bitAnd(Value lhs, Value rhs) {
  return arith::AndIOp::create(builder, loc, lhs, rhs);
}

Value WordBuilder::bitOr(Value lhs, Value rhs) {
  return arith::OrIOp::create(builder, loc, lhs, rhs);
}

Value WordBuilder::bitXor(Value lhs, Value rhs) {
  return arith::XOrIOp::create(builder, loc, lhs, rhs);
}

Value WordBuilder::shl(Value value, unsigned amount) {
  assert(amount < value.getType().getIntOrFloatBitWidth());
  return arith::ShLIOp::create(builder, loc, value,
                               constantOfType(value.getType(), amount));
}

Value WordBuilder::lshr(Value value, unsigned amount) {
  assert(amount < value.getType().getIntOrFloatBitWidth());
  return arith::ShRUIOp::create(builder, loc, value,
                                constantOfType(value.getType(), amount));
}

Value WordBuilder::ashr(Value value, unsigned amount) {
  assert(amount < value.getType().getIntOrFloatBitWidth());
  return arith::ShRSIOp::create(builder, loc, value,
                                constantOfType(value.getType(), amount));
}

Value WordBuilder::cmp(arith::CmpIPredicate predicate, Value lhs, Value rhs) {
  return arith::CmpIOp::create(builder, loc, predicate, lhs, rhs);
}

Value WordBuilder::select(Value condition, Value ifTrue, Value ifFalse) {
  return arith::SelectOp::create(builder, loc, condition, ifTrue, ifFalse);
}

WordPair WordBuilder::select(Value condition, WordPair ifTrue,
                             WordPair ifFalse) {
  return {select(condition, ifTrue.lo, ifFalse.lo),
          select(condition, ifTrue.hi, ifFalse.hi)};
}

Value WordBuilder::zeroExtend(Value value, Type type) {
  if (value.getType() == type)
    return value;
  return arith::ExtUIOp::create(builder, loc, type, value);
}

Value WordBuilder::signExtend(Value value, Type type) {
  if (value.getType() == type)
    return value;
  return arith::ExtSIOp::create(builder, loc, type, value);
}

Value WordBuilder::truncate(Value value, Type type) {
  if (value.getType() == type)
    return value;
  return arith::TruncIOp::create(builder, loc, type, value);
}

Value WordBuilder::addressOfHighWord(Value address) {
  return add(address, constantI32(wordBytes));
}

Value WordBuilder::allocatePair() {
  return wami::AllocaOp::create(builder, loc, pairBytes, pairBytes);
}

static std::optional<uint64_t>
wordAlignment(std::optional<uint64_t> pairAlignment) {
  if (!pairAlignment || *pairAlignment >= wordBytes)
    return std::nullopt;
  return pairAlignment;
}

WordPair WordBuilder::loadPair(Value address,
                               std::optional<uint64_t> pairAlignment,
                               bool isVolatile) {
  Type word = builder.getI64Type();
  std::optional<uint64_t> alignment = wordAlignment(pairAlignment);
  Value lo =
      wami::LoadOp::create(builder, loc, word, address, alignment, isVolatile);
  Value hi = wami::LoadOp::create(
      builder, loc, word, addressOfHighWord(address), alignment, isVolatile);
  return {lo, hi};
}

void WordBuilder::storePair(Value address, WordPair words,
                            std::optional<uint64_t> pairAlignment,
                            bool isVolatile) {
  std::optional<uint64_t> alignment = wordAlignment(pairAlignment);
  wami::StoreOp::create(builder, loc, address, words.lo, alignment, isVolatile);
  wami::StoreOp::create(builder, loc, addressOfHighWord(address), words.hi,
                        alignment, isVolatile);
}

FunctionType RuntimeFunctions::convertedSignature(FunctionType type) const {
  SmallVector<Type> inputs;
  SmallVector<Type> results;
  if (failed(converter.convertTypes(type.getInputs(), inputs)) ||
      failed(converter.convertTypes(type.getResults(), results)))
    return FunctionType();
  return FunctionType::get(type.getContext(), inputs, results);
}

FailureOr<func::FuncOp> RuntimeFunctions::lookUpOrDeclare(OpBuilder &builder,
                                                          Location loc,
                                                          StringRef name,
                                                          FunctionType type) {
  Operation *existing = module.lookupSymbol(name);
  if (!existing) {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToEnd(module.getBody());
    func::FuncOp declaration = func::FuncOp::create(builder, loc, name, type);
    declaration.setPrivate();
    return declaration;
  }
  auto function = dyn_cast<func::FuncOp>(existing);
  if (!function)
    return existing->emitError()
           << "symbol '" << name
           << "' must be a function: it names a runtime library function";
  return function;
}

FailureOr<func::FuncOp> RuntimeFunctions::getOrDeclare(OpBuilder &builder,
                                                       Location loc,
                                                       StringRef name,
                                                       FunctionType type) {
  auto entry = known.find(name);
  if (entry == known.end())
    entry = known.try_emplace(name, lookUpOrDeclare(builder, loc, name, type))
                .first;
  FailureOr<func::FuncOp> function = entry->second;
  if (failed(function))
    return failure();
  if (convertedSignature(function->getFunctionType()) != type)
    return function->emitError() << "runtime library function '" << name
                                 << "' must have type " << type;
  return function;
}

FailureOr<func::CallOp> RuntimeCallBuilder::call(StringRef name,
                                                 ArrayRef<Value> arguments,
                                                 TypeRange resultTypes) {
  OpBuilder &builder = words.getBuilder();
  SmallVector<Type> argumentTypes;
  for (Value argument : arguments)
    argumentTypes.push_back(argument.getType());
  FunctionType type =
      FunctionType::get(builder.getContext(), argumentTypes, resultTypes);
  if (failed(functions.getOrDeclare(builder, words.getLoc(), name, type)))
    return failure();
  return func::CallOp::create(builder, words.getLoc(), name, resultTypes,
                              arguments);
}

FailureOr<Value> RuntimeCallBuilder::callReturningScalar(
    StringRef name, ArrayRef<Value> arguments, Type resultType) {
  FailureOr<func::CallOp> callOp = call(name, arguments, resultType);
  if (failed(callOp))
    return failure();
  return callOp->getResult(0);
}

FailureOr<Value>
RuntimeCallBuilder::callReturningThroughMemory(StringRef name,
                                               ArrayRef<Value> arguments) {
  Value resultAddress = words.allocatePair();
  SmallVector<Value> allArguments = {resultAddress};
  llvm::append_range(allArguments, arguments);
  if (failed(call(name, allArguments, {})))
    return failure();
  return resultAddress;
}

FailureOr<WordPair>
RuntimeCallBuilder::callReturningPair(StringRef name,
                                      ArrayRef<Value> arguments) {
  FailureOr<Value> resultAddress = callReturningThroughMemory(name, arguments);
  if (failed(resultAddress))
    return failure();
  return words.loadPair(*resultAddress);
}

namespace {

struct ExpandSelect : OpConversionPattern<arith::SelectOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::SelectOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getTrueValue().size() != 2 ||
        adaptor.getCondition().size() != 1)
      return rewriter.notifyMatchFailure(op, "not a select of expanded values");
    WordBuilder words(rewriter, op.getLoc());
    return replaceWithPair(rewriter, op,
                           words.select(adaptor.getCondition().front(),
                                        asWordPair(adaptor.getTrueValue()),
                                        asWordPair(adaptor.getFalseValue())));
  }
};

struct ExpandPoison : OpConversionPattern<ub::PoisonOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ub::PoisonOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type word = rewriter.getI64Type();
    Value lo = ub::PoisonOp::create(rewriter, op.getLoc(), word);
    Value hi = ub::PoisonOp::create(rewriter, op.getLoc(), word);
    return replaceWithPair(rewriter, op, WordPair{lo, hi});
  }
};

struct ExpandLoad : OpConversionPattern<wami::ScalarLoadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(wami::ScalarLoadOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    return replaceWithPair(rewriter, op,
                           words.loadPair(adaptor.getAddress().front(),
                                          op.getAlignment(),
                                          op.getIsVolatile()));
  }
};

struct ExpandStore : OpConversionPattern<wami::ScalarStoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(wami::ScalarStoreOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    WordBuilder words(rewriter, op.getLoc());
    words.storePair(adaptor.getAddress().front(),
                    asWordPair(adaptor.getValue()), op.getAlignment(),
                    op.getIsVolatile());
    rewriter.eraseOp(op);
    return success();
  }
};

struct FlattenIndirectCallArguments
    : OpConversionPattern<wami::CallIndirectOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(wami::CallIndirectOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<wami::CallIndirectOp>(
        op, op.getResultTypes(), adaptor.getCallee().front(),
        flattenValues(adaptor.getArgs()));
    return success();
  }
};

} // namespace

static bool isConvertible(Type type, const TypeConverter &types) {
  SmallVector<Type, 2> converted;
  return succeeded(types.convertType(type, converted));
}

static LogicalResult rejectInconvertibleValues(ModuleOp module,
                                               const TypeConverter &types) {
  LogicalResult status = success();
  auto check = [&](Operation *op, Type type) {
    if (isConvertible(type, types))
      return;
    op->emitError() << "values of type " << type << " are not supported";
    status = failure();
  };
  module.walk([&](Operation *op) {
    for (Type type : op->getResultTypes())
      check(op, type);
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (Type type : block.getArgumentTypes())
          check(op, type);
  });
  return status;
}

static LogicalResult rejectExpandedFunctionResults(ModuleOp module,
                                                   const TypeConverter &types) {
  LogicalResult status = success();
  module.walk(
      [&](func::FuncOp function) {
        for (Type result : function.getFunctionType().getResults()) {
          if (types.isLegal(result))
            continue;
          function.emitError()
              << "result of type " << result
              << " is not supported: the C ABI returns it through memory";
          status = failure();
        }
      });
  return status;
}

static bool isFullyExpanded(Operation *op, const TypeConverter &types) {
  if (auto function = dyn_cast<func::FuncOp>(op))
    return types.isSignatureLegal(function.getFunctionType()) &&
           types.isLegal(&function.getBody());
  return types.isLegal(op);
}

LogicalResult expandToWordPairs(ModuleOp module,
                                const WordPairTypeConverter &converter,
                                PopulatePatternsFn populateValuePatterns) {
  if (failed(rejectInconvertibleValues(module, converter)) ||
      failed(rejectExpandedFunctionResults(module, converter)))
    return failure();

  MLIRContext *context = module.getContext();
  ConversionTarget target(*context);
  target.markUnknownOpDynamicallyLegal(
      [&](Operation *op) { return isFullyExpanded(op, converter); });

  RewritePatternSet patterns(context);
  scf::populateSCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                       target);
  populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns,
                                                                 converter);
  populateCallOpTypeConversionPattern(patterns, converter);
  populateReturnOpTypeConversionPattern(patterns, converter);
  patterns.add<ExpandSelect, ExpandPoison, ExpandLoad, ExpandStore,
               FlattenIndirectCallArguments>(converter, context);

  RuntimeFunctions runtimeFunctions(module, converter);
  populateValuePatterns(patterns, runtimeFunctions);

  ConversionConfig config;
  config.foldingMode = DialectConversionFoldingMode::Never;
  return applyFullConversion(module.getOperation(), target, std::move(patterns),
                             config);
}

} // namespace mlir::transforms
