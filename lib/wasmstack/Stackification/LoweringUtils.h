//===- LoweringUtils.h - Shared WasmStack lowering helpers ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Helpers shared by the convert-to-wasmstack pass and its emitter.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WASMSTACK_STACKIFICATION_LOWERINGUTILS_H
#define LIB_WASMSTACK_STACKIFICATION_LOWERINGUTILS_H

#include "WAMI/WAMITypes.h"
#include "wasmstack/WasmStackOps.h"

#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/SmallVectorExtras.h"

namespace mlir::wasmstack {

/// Symbols that every C object resolves against the linker-provided runtime.
namespace runtime {
inline constexpr llvm::StringLiteral importModule = "env";
inline constexpr llvm::StringLiteral stackPointerSymbol = "__stack_pointer";
inline constexpr llvm::StringLiteral indirectFunctionTableSymbol =
    "__indirect_function_table";
} // namespace runtime

/// Maps a source type to the type its values have on the stack. A local
/// reference maps to the type of the local, `index` to the 32-bit address type;
/// other value types are shared by all dialects.
inline Type toWasmStackType(Type type) {
  if (auto localRef = dyn_cast<wasmssa::LocalRefType>(type))
    return toWasmStackType(localRef.getElementType());
  if (isa<IndexType>(type))
    return IntegerType::get(type.getContext(), 32);
  if (auto cont = dyn_cast<wami::ContType>(type)) {
    if (cont.getNullable())
      return ContRefType::get(type.getContext(), cont.getTypeName());
    return ContRefNonNullType::get(type.getContext(), cont.getTypeName());
  }
  if (auto func = dyn_cast<wami::FuncRefType>(type))
    return FuncRefType::get(type.getContext(), func.getFuncName());
  return type;
}

inline FunctionType toWasmStackFunctionType(MLIRContext *ctx, TypeRange inputs,
                                            TypeRange results) {
  auto convert = [](Type type) { return toWasmStackType(type); };
  return FunctionType::get(ctx, llvm::map_to_vector(inputs, convert),
                           llvm::map_to_vector(results, convert));
}

/// Fails for attribute types other than i32/i64/f32/f64.
inline LogicalResult emitWasmStackConst(OpBuilder &builder, Location loc,
                                        TypedAttr valueAttr) {
  if (auto intAttr = dyn_cast<IntegerAttr>(valueAttr)) {
    unsigned bitWidth = intAttr.getType().getIntOrFloatBitWidth();
    if (bitWidth == 32) {
      I32ConstOp::create(
          builder, loc,
          builder.getI32IntegerAttr(static_cast<int32_t>(intAttr.getInt())));
      return success();
    }
    if (bitWidth == 64) {
      I64ConstOp::create(builder, loc,
                         builder.getI64IntegerAttr(intAttr.getInt()));
      return success();
    }
    return failure();
  }

  if (auto floatAttr = dyn_cast<FloatAttr>(valueAttr)) {
    if (floatAttr.getType().isF32()) {
      F32ConstOp::create(builder, loc, floatAttr);
      return success();
    }
    if (floatAttr.getType().isF64()) {
      F64ConstOp::create(builder, loc, floatAttr);
      return success();
    }
    return failure();
  }

  return failure();
}

} // namespace mlir::wasmstack

#endif // LIB_WASMSTACK_STACKIFICATION_LOWERINGUTILS_H
