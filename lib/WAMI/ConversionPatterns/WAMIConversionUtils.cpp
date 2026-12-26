//===- WAMIConversionUtils.cpp - Shared conversion helpers -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "WAMIConversionUtils.h"
#include "../WasmNumericTypes.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"

#include "llvm/ADT/TypeSwitch.h"

namespace mlir::wami {

IntegerAttr getArithConstantIntegerAttr(Value v) {
  if (auto constOp = v.getDefiningOp<arith::ConstantOp>())
    return dyn_cast<IntegerAttr>(constOp.getValue());
  return {};
}

Value ensureI32Condition(Value cond, Location loc,
                         ConversionPatternRewriter &rewriter) {
  return normalizeToType(cond, rewriter.getI32Type(), loc, rewriter);
}

Value normalizeToType(Value input, Type targetType, Location loc,
                      ConversionPatternRewriter &rewriter) {
  Type inputType = input.getType();
  if (inputType == targetType)
    return input;

  auto srcInt = dyn_cast<IntegerType>(inputType);
  auto dstInt = dyn_cast<IntegerType>(targetType);
  if (srcInt && dstInt && srcInt.isSignless() && dstInt.isSignless()) {
    if (srcInt.getWidth() < dstInt.getWidth())
      return arith::ExtUIOp::create(rewriter, loc, targetType, input);
    return arith::TruncIOp::create(rewriter, loc, targetType, input);
  }

  if ((isa<IndexType>(inputType) && dstInt) ||
      (srcInt && isa<IndexType>(targetType)))
    return arith::IndexCastOp::create(rewriter, loc, targetType, input);

  if (inputType.isF32() && targetType.isF64())
    return arith::ExtFOp::create(rewriter, loc, targetType, input,
                                 arith::FastMathFlagsAttr());
  if (inputType.isF64() && targetType.isF32())
    return arith::TruncFOp::create(rewriter, loc, targetType, input);

  return UnrealizedConversionCastOp::create(rewriter, loc, targetType, input)
      .getResult(0);
}

SmallVector<Value>
normalizeOperandsToTypes(ValueRange inputs, TypeRange targetTypes, Location loc,
                         ConversionPatternRewriter &rewriter) {
  assert(inputs.size() == targetTypes.size() && "operand/type arity mismatch");
  SmallVector<Value> normalized;
  for (auto [input, targetType] : llvm::zip_equal(inputs, targetTypes))
    normalized.push_back(normalizeToType(input, targetType, loc, rewriter));
  return normalized;
}

Value createZeroConstant(Type type, Location loc, OpBuilder &builder) {
  assert(isWasmNumericType(type) && "only numeric types have a zero");
  return wasmssa::ConstOp::create(builder, loc, builder.getZeroAttr(type));
}

static std::optional<FunctionType> getFunctionSymbolType(Operation *symbol) {
  return llvm::TypeSwitch<Operation *, std::optional<FunctionType>>(symbol)
      .Case<func::FuncOp, wasmssa::FuncOp, FuncAliasOp>(
          [](auto function) { return function.getFunctionType(); })
      .Case([](wasmssa::FuncImportOp import) { return import.getType(); })
      .Default(std::nullopt);
}

FailureOr<SmallVector<Value>>
createRuntimeCall(ConversionPatternRewriter &rewriter, Operation *anchor,
                  StringRef name, FunctionType signature,
                  ValueRange arguments) {
  Location loc = anchor->getLoc();
  Operation *symbolTable = SymbolTable::getNearestSymbolTable(anchor);
  Operation *callee = SymbolTable::lookupSymbolIn(symbolTable, name);
  if (callee && getFunctionSymbolType(callee) != signature)
    return rewriter.notifyMatchFailure(anchor, [&](Diagnostic &diagnostic) {
      diagnostic << "runtime function '" << name
                 << "' is already declared with another signature";
    });

  if (!callee) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(&symbolTable->getRegion(0).front());
    auto declaration = func::FuncOp::create(rewriter, loc, name, signature);
    declaration.setPrivate();
    callee = declaration;
  }

  Operation *call;
  if (isa<func::FuncOp>(callee))
    call = func::CallOp::create(rewriter, loc, name, signature.getResults(),
                                arguments);
  else
    call = wasmssa::FuncCallOp::create(rewriter, loc, signature.getResults(),
                                       name, arguments);
  return SmallVector<Value>(call->getResults());
}

} // namespace mlir::wami
