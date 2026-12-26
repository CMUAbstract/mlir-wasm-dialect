//===- WAMITypeConverter.h - WAMI type converter ----------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the type converter for converting MLIR types to
// WebAssembly-compatible types used by the WasmSSA dialect.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WAMI_WAMITYPECONVERTER_H
#define LIB_WAMI_WAMITYPECONVERTER_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::wami {

/// Type converter for converting MLIR types to WasmSSA-compatible types.
/// WebAssembly only supports i32, i64, f32, f64 as numeric types.
class WAMITypeConverter : public TypeConverter {
public:
  WAMITypeConverter(MLIRContext *ctx) {
    // Note: TypeConverter tries conversions in reverse order (LIFO), so
    // registering identity conversion FIRST gives it LOWEST priority.
    // It acts as a fallback for types that don't need conversion
    // (FunctionType, LocalRefType, etc.).
    // Exclude IntegerType, IndexType, and FloatType as they have specific
    // conversions registered below.
    addConversion([](Type type) -> std::optional<Type> {
      if (isa<IntegerType, IndexType, FloatType>(type))
        return std::nullopt;
      return type;
    });

    // Integer types: WebAssembly only supports i32 and i64
    addConversion([](IntegerType type) -> Type {
      unsigned width = type.getWidth();
      if (width <= 32)
        return IntegerType::get(type.getContext(), 32);
      return IntegerType::get(type.getContext(), 64);
    });

    // Index type is converted to i32 (32-bit addressing in Wasm32)
    addConversion(
        [ctx](IndexType type) -> Type { return IntegerType::get(ctx, 32); });

    // Float types: WebAssembly only supports f32 and f64
    addConversion([](FloatType type) -> std::optional<Type> {
      if (type.isF32() || type.isF64())
        return type;
      // Reject unsupported float types (f16, bf16, f80, f128, etc.)
      return std::nullopt;
    });

    // MemRef types are converted to i32 (memory pointers in WebAssembly)
    addConversion(
        [ctx](MemRefType type) -> Type { return IntegerType::get(ctx, 32); });

    // Source materialization: convert from converted types back to source types
    // This handles LocalRefType -> value type conversion via local_get
    addSourceMaterialization([](OpBuilder &builder, Type type,
                                ValueRange inputs, Location loc) -> Value {
      if (inputs.size() != 1)
        return nullptr;

      Value input = inputs[0];
      Type inputType = input.getType();

      // If input is a LocalRefType and we need a value type, insert local_get
      if (auto localRefType = dyn_cast<wasmssa::LocalRefType>(inputType)) {
        Type innerType = localRefType.getElementType();

        // Case 1: innerType exactly matches requested type - use local_get
        if (innerType == type) {
          return wasmssa::LocalGetOp::create(builder, loc, input);
        }

        // Case 2: innerType is the converted form of requested type
        // e.g., LocalRefType(i32) -> i1, where i1 converts to i32
        // Check if type is a small integer that would convert to innerType
        if (auto intType = dyn_cast<IntegerType>(type)) {
          Type expectedConverted = IntegerType::get(
              type.getContext(), intType.getWidth() <= 32 ? 32 : 64);
          if (innerType == expectedConverted) {
            // Extract via local_get, then create a reconcilable cast
            Value extracted = wasmssa::LocalGetOp::create(builder, loc, input);
            return UnrealizedConversionCastOp::create(builder, loc, type,
                                                      extracted)
                .getResult(0);
          }
        }

        // Case 3: type is MemRefType whose converted form matches innerType
        // e.g., LocalRefType(i32) -> memref<?x30xf64>, where memref -> i32
        // This arises in the split pipeline: memref conversion runs before
        // func conversion, creating memref->i32 casts. When func conversion
        // later wraps parameters in LocalRefType, the materializer must
        // produce a reconcilable i32->memref cast (not local_ref->memref).
        if (isa<MemRefType>(type) &&
            innerType == IntegerType::get(type.getContext(), 32)) {
          Value extracted = wasmssa::LocalGetOp::create(builder, loc, input);
          return UnrealizedConversionCastOp::create(builder, loc, type,
                                                    extracted)
              .getResult(0);
        }
      }

      // If input is a constant, create a constant of the target type directly
      // instead of wrapping in unrealized_conversion_cast.
      if (auto constOp = input.getDefiningOp<arith::ConstantOp>()) {
        if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue())) {
          int64_t val = intAttr.getValue().getSExtValue();
          if (auto intType = dyn_cast<IntegerType>(type))
            return arith::ConstantOp::create(
                builder, loc, builder.getIntegerAttr(intType, val));
          if (isa<IndexType>(type))
            return arith::ConstantOp::create(builder, loc,
                                             builder.getIndexAttr(val));
        }
      }

      return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
          .getResult(0);
    });

    // Target materialization: convert to target type when needed
    addTargetMaterialization([](OpBuilder &builder, Type type,
                                ValueRange inputs, Location loc) -> Value {
      if (inputs.size() != 1)
        return nullptr;

      Value input = inputs[0];
      Type inputType = input.getType();

      // If input is a LocalRefType and we need a value type, insert local_get
      if (auto localRefType = dyn_cast<wasmssa::LocalRefType>(inputType)) {
        Type innerType = localRefType.getElementType();

        // Case 1: innerType exactly matches requested type - use local_get
        if (innerType == type) {
          return wasmssa::LocalGetOp::create(builder, loc, input);
        }

        // Case 2: innerType is the converted form of requested type
        // Check if type is a small integer that would convert to innerType
        if (auto intType = dyn_cast<IntegerType>(type)) {
          Type expectedConverted = IntegerType::get(
              type.getContext(), intType.getWidth() <= 32 ? 32 : 64);
          if (innerType == expectedConverted) {
            Value extracted = wasmssa::LocalGetOp::create(builder, loc, input);
            return UnrealizedConversionCastOp::create(builder, loc, type,
                                                      extracted)
                .getResult(0);
          }
        }

        // Case 3: type is MemRefType whose converted form matches innerType
        if (isa<MemRefType>(type) &&
            innerType == IntegerType::get(type.getContext(), 32)) {
          Value extracted = wasmssa::LocalGetOp::create(builder, loc, input);
          return UnrealizedConversionCastOp::create(builder, loc, type,
                                                    extracted)
              .getResult(0);
        }
      }

      // If input is a constant, create a constant of the target type directly
      // instead of wrapping in unrealized_conversion_cast.
      if (auto constOp = input.getDefiningOp<arith::ConstantOp>()) {
        if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue())) {
          int64_t val = intAttr.getValue().getSExtValue();
          if (auto intType = dyn_cast<IntegerType>(type))
            return arith::ConstantOp::create(
                builder, loc, builder.getIntegerAttr(intType, val));
          if (isa<IndexType>(type))
            return arith::ConstantOp::create(builder, loc,
                                             builder.getIndexAttr(val));
        }
      }

      return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
          .getResult(0);
    });
  }
};

} // namespace mlir::wami

#endif // LIB_WAMI_WAMITYPECONVERTER_H
