//===- WAMITypeConverter.cpp - WAMI type converter --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "WAMITypeConverter.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"

namespace mlir::wami {

/// Returns the smallest WebAssembly integer type that holds `type`, or null if
/// it is wider than 64 bits.
static IntegerType wasmIntegerTypeFor(IntegerType type) {
  if (type.getWidth() > 64)
    return {};
  return IntegerType::get(type.getContext(), type.getWidth() <= 32 ? 32 : 64);
}

/// Returns true if a local of `localType` holds values whose source type is
/// `sourceType`, e.g. an i32 local holds an i1 or a memref.
///
/// The memref case arises in the split pipeline: memref conversion runs before
/// func conversion and leaves memref->i32 casts. When func conversion later
/// wraps parameters in LocalRefType, the materialization must produce a
/// reconcilable i32->memref cast (not local_ref->memref).
static bool isLocalOfSourceType(Type localType, Type sourceType) {
  if (auto intType = dyn_cast<IntegerType>(sourceType))
    return localType == wasmIntegerTypeFor(intType);
  return isa<MemRefType>(sourceType) &&
         localType == IntegerType::get(sourceType.getContext(), 32);
}

static Value materializeWasmValue(OpBuilder &builder, Type type,
                                  ValueRange inputs, Location loc) {
  if (inputs.size() != 1)
    return nullptr;
  Value input = inputs[0];

  if (auto localRefType = dyn_cast<wasmssa::LocalRefType>(input.getType())) {
    Type localType = localRefType.getElementType();
    if (localType == type)
      return wasmssa::LocalGetOp::create(builder, loc, input);
    if (isLocalOfSourceType(localType, type)) {
      Value local = wasmssa::LocalGetOp::create(builder, loc, input);
      return UnrealizedConversionCastOp::create(builder, loc, type, local)
          .getResult(0);
    }
  }

  // An integer constant is re-created in the requested type rather than
  // wrapped in an unrealized_conversion_cast.
  if (auto constOp = input.getDefiningOp<arith::ConstantOp>()) {
    if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue())) {
      // WebAssembly represents true as 1, not as -1.
      const APInt &value = intAttr.getValue();
      int64_t val = intAttr.getType().isInteger(1) ? value.getZExtValue()
                                                   : value.getSExtValue();
      if (auto intType = dyn_cast<IntegerType>(type))
        return arith::ConstantOp::create(builder, loc,
                                         builder.getIntegerAttr(intType, val));
      if (isa<IndexType>(type))
        return arith::ConstantOp::create(builder, loc,
                                         builder.getIndexAttr(val));
    }
  }

  return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
      .getResult(0);
}

WAMITypeConverter::WAMITypeConverter(MLIRContext *ctx) {
  // TypeConverter tries conversions in reverse order of registration, so this
  // identity conversion is the fallback for types that need no conversion
  // (FunctionType, LocalRefType, etc.).
  addConversion([](Type type) -> std::optional<Type> {
    if (isa<IntegerType, IndexType, FloatType>(type))
      return std::nullopt;
    return type;
  });

  addConversion(
      [](IntegerType type) -> Type { return wasmIntegerTypeFor(type); });

  // Wasm32 uses 32-bit addressing.
  addConversion(
      [ctx](IndexType type) -> Type { return IntegerType::get(ctx, 32); });

  // WebAssembly only supports f32 and f64.
  addConversion([](FloatType type) -> std::optional<Type> {
    if (type.isF32() || type.isF64())
      return type;
    return std::nullopt;
  });

  // A memref is a pointer into linear memory.
  addConversion(
      [ctx](MemRefType type) -> Type { return IntegerType::get(ctx, 32); });

  addSourceMaterialization(materializeWasmValue);
  addTargetMaterialization(materializeWasmValue);
}

} // namespace mlir::wami
