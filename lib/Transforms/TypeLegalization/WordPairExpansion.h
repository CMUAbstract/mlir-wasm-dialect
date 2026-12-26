//===- WordPairExpansion.h - 128-bit values as two i64 words ----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Shared infrastructure of the passes that expand a 128-bit SSA value into a
// little-endian pair of i64 words (lo, hi): the 1:N conversion driver, the
// type-agnostic patterns, and the builders for runtime library calls.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_TRANSFORMS_TYPELEGALIZATION_WORDPAIREXPANSION_H
#define LIB_TRANSFORMS_TYPELEGALIZATION_WORDPAIREXPANSION_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/StringMap.h"

#include <optional>

namespace mlir::transforms {

inline constexpr unsigned wordBits = 64;
inline constexpr unsigned pairBits = 2 * wordBits;
inline constexpr uint64_t wordBytes = wordBits / 8;
inline constexpr uint64_t pairBytes = pairBits / 8;

struct WordPair {
  Value lo;
  Value hi;
};

WordPair asWordPair(ValueRange words);

class WordPairTypeConverter : public TypeConverter {
public:
  using TypePredicate = bool (*)(Type);
  WordPairTypeConverter(TypePredicate isExpanded, TypePredicate isRejected);
};

class WordBuilder {
public:
  WordBuilder(OpBuilder &builder, Location loc) : builder(builder), loc(loc) {}

  OpBuilder &getBuilder() { return builder; }
  Location getLoc() { return loc; }

  Value constant(uint64_t value);
  Value constantI32(uint32_t value);
  Value constantOfType(Type type, uint64_t value);
  WordPair constantPair(const APInt &value);

  Value add(Value lhs, Value rhs);
  Value sub(Value lhs, Value rhs);
  Value bitAnd(Value lhs, Value rhs);
  Value bitOr(Value lhs, Value rhs);
  Value bitXor(Value lhs, Value rhs);
  Value shl(Value value, unsigned amount);
  Value lshr(Value value, unsigned amount);
  Value ashr(Value value, unsigned amount);
  Value cmp(arith::CmpIPredicate predicate, Value lhs, Value rhs);
  Value select(Value condition, Value ifTrue, Value ifFalse);
  WordPair select(Value condition, WordPair ifTrue, WordPair ifFalse);
  Value zeroExtend(Value value, Type type);
  Value signExtend(Value value, Type type);
  Value truncate(Value value, Type type);

  Value addressOfHighWord(Value address);
  Value allocatePair();
  WordPair loadPair(Value address,
                    std::optional<uint64_t> pairAlignment = std::nullopt,
                    bool isVolatile = false);
  void storePair(Value address, WordPair words,
                 std::optional<uint64_t> pairAlignment = std::nullopt,
                 bool isVolatile = false);

private:
  OpBuilder &builder;
  Location loc;
};

class RuntimeFunctions {
public:
  RuntimeFunctions(ModuleOp module, const TypeConverter &converter)
      : module(module), converter(converter) {}

  FailureOr<func::FuncOp> getOrDeclare(OpBuilder &builder, Location loc,
                                       StringRef name, FunctionType type);

private:
  FailureOr<func::FuncOp> lookUpOrDeclare(OpBuilder &builder, Location loc,
                                          StringRef name, FunctionType type);
  FunctionType convertedSignature(FunctionType type) const;

  ModuleOp module;
  const TypeConverter &converter;
  llvm::StringMap<FailureOr<func::FuncOp>> known;
};

/// The callees follow the wasm32 C ABI for 128-bit scalars: an argument is
/// passed as two i64 (lo, hi) and a result is written through a leading i32
/// pointer to 16 bytes owned by the caller.
class RuntimeCallBuilder {
public:
  RuntimeCallBuilder(RuntimeFunctions &functions, WordBuilder &words)
      : functions(functions), words(words) {}

  FailureOr<Value> callReturningScalar(StringRef name,
                                       ArrayRef<Value> arguments,
                                       Type resultType);
  FailureOr<Value> callReturningThroughMemory(StringRef name,
                                              ArrayRef<Value> arguments);
  FailureOr<WordPair> callReturningPair(StringRef name,
                                        ArrayRef<Value> arguments);

private:
  FailureOr<func::CallOp> call(StringRef name, ArrayRef<Value> arguments,
                               TypeRange resultTypes);

  RuntimeFunctions &functions;
  WordBuilder &words;
};

/// Base of the patterns that call the runtime library.
template <typename Op>
class RuntimeCallPattern : public OpConversionPattern<Op> {
public:
  RuntimeCallPattern(const TypeConverter &converter, MLIRContext *context,
                     RuntimeFunctions &runtimeFunctions)
      : OpConversionPattern<Op>(converter, context),
        runtimeFunctions(runtimeFunctions) {}

protected:
  RuntimeCallBuilder runtimeCalls(WordBuilder &words) const {
    return {runtimeFunctions, words};
  }

private:
  RuntimeFunctions &runtimeFunctions;
};

SmallVector<Value> flattenValues(ArrayRef<ValueRange> values);

LogicalResult replaceWithPair(ConversionPatternRewriter &rewriter,
                              Operation *op, FailureOr<WordPair> words);
LogicalResult replaceWithValue(ConversionPatternRewriter &rewriter,
                               Operation *op, FailureOr<Value> value);

using PopulatePatternsFn =
    function_ref<void(RewritePatternSet &, RuntimeFunctions &)>;

/// Besides the patterns added by `populateValuePatterns`, this converts the
/// operations that only forward or store expanded values: func.func
/// signatures, func.call, func.return, wami.call_indirect, the scf region
/// operations, arith.select, ub.poison, wami.scalar_load and
/// wami.scalar_store.
LogicalResult expandToWordPairs(ModuleOp module,
                                const WordPairTypeConverter &converter,
                                PopulatePatternsFn populateValuePatterns);

} // namespace mlir::transforms

#endif // LIB_TRANSFORMS_TYPELEGALIZATION_WORDPAIREXPANSION_H
