//===- MemoryAccess.cpp - Loads, stores and temporaries ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "MemoryAccess.h"
#include "../Diagnostics.h"
#include "ConversionUtils.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

namespace mlir::cirtocore {

Value createTemporary(ConversionContext &context, OpBuilder &builder,
                      Location loc, Type type) {
  CIRLayout &layout = context.getLayout();
  return wami::AllocaOp::create(builder, loc, layout.sizeOf(type),
                                layout.alignOf(type));
}

void copyObject(ConversionContext &context, OpBuilder &builder, Location loc,
                Type type, Value destination, Value source) {
  Value size =
      createAddressConstant(builder, loc, context.getLayout().sizeOf(type));
  wami::MemoryCopyOp::create(builder, loc, destination, source, size);
}

static bool isWasmAccessSize(uint64_t bytes) {
  return bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8 || bytes == 16;
}

/// Returns the type a scalar of `type` has while it is in memory. It differs
/// from the value type for `bool` (a byte) and for integers narrower than
/// their storage.
static FailureOr<Type> getMemoryType(ConversionContext &context, Type type,
                                     Location loc) {
  if (isa<cir::BoolType>(type))
    return Type(IntegerType::get(type.getContext(), 8));
  if (isa<cir::IntType>(type)) {
    uint64_t bytes = context.getLayout().accessSizeOf(type);
    if (!isWasmAccessSize(bytes))
      return unsupported(loc, "memory access of " + describe(type) +
                                  ", which needs a byte-exact split");
    return Type(IntegerType::get(type.getContext(), bytes * 8));
  }
  return context.convertType(type, loc);
}

FailureOr<Value> loadValue(ConversionContext &context, OpBuilder &builder,
                           Location loc, Type type, Value address,
                           AccessFlags flags) {
  if (isAggregateType(type)) {
    Value temporary = createTemporary(context, builder, loc, type);
    copyObject(context, builder, loc, type, temporary, address);
    return temporary;
  }
  FailureOr<Type> memoryType = getMemoryType(context, type, loc);
  FailureOr<Type> valueType = context.convertType(type, loc);
  if (failed(memoryType) || failed(valueType))
    return failure();
  Value loaded = wami::createLoad(builder, loc, *memoryType, address,
                                  flags.alignment, flags.isVolatile);
  if (*memoryType == *valueType)
    return loaded;
  return Value(arith::TruncIOp::create(builder, loc, *valueType, loaded));
}

LogicalResult storeValue(ConversionContext &context, OpBuilder &builder,
                         Location loc, Type type, Value value, Value address,
                         AccessFlags flags) {
  if (isAggregateType(type)) {
    copyObject(context, builder, loc, type, address, value);
    return success();
  }
  FailureOr<Type> memoryType = getMemoryType(context, type, loc);
  if (failed(memoryType))
    return failure();
  if (auto memoryInteger = dyn_cast<IntegerType>(*memoryType))
    value = resizeInteger(builder, loc, value, memoryInteger.getWidth(),
                          isSignedInteger(type));
  wami::createStore(builder, loc, address, value, flags.alignment,
                    flags.isVolatile);
  return success();
}

} // namespace mlir::cirtocore
