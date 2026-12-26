//===- CIRToCoreTypeConverter.h - ClangIR to core types ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_CIRTOCORETYPECONVERTER_H
#define LIB_CIRTOCORE_CIRTOCORETYPECONVERTER_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"

#include "clang/CIR/Dialect/IR/CIRTypes.h"

namespace mlir::cirtocore {

/// Width of an address of wasm32 linear memory.
constexpr unsigned addressWidth = 32;

/// Widest integer the contract carries as an SSA value.
constexpr unsigned maxIntegerWidth = 128;

/// Whether values of `type` live in memory and are represented by their
/// address.
inline bool isAggregateType(Type type) {
  return isa<cir::RecordType, cir::ArrayType, cir::ComplexType,
             cir::VectorType>(type);
}

/// Maps ClangIR value types to the types of the core contract: integers lose
/// their signedness, pointers become i32 addresses and aggregates are
/// represented by the i32 address of the memory that holds them. Function
/// types are not converted here; signatures come from the ABI lowering.
class CIRToCoreTypeConverter : public TypeConverter {
public:
  CIRToCoreTypeConverter();

  static IntegerType getAddressType(MLIRContext *context) {
    return IntegerType::get(context, addressWidth);
  }
};

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_CIRTOCORETYPECONVERTER_H
