//===- CIRToCoreTypeConverter.cpp - ClangIR to core types -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CIRToCoreTypeConverter.h"

namespace mlir::cirtocore {

template <typename CIRType>
static void addAddressConversion(TypeConverter &converter) {
  converter.addConversion([](CIRType type) -> Type {
    return CIRToCoreTypeConverter::getAddressType(type.getContext());
  });
}

template <typename CIRType> static void addRejection(TypeConverter &converter) {
  converter.addConversion([](CIRType) -> Type { return nullptr; });
}

CIRToCoreTypeConverter::CIRToCoreTypeConverter() {
  addConversion([](Type type) { return type; });
  addConversion([](cir::IntType type) -> Type {
    if (type.getWidth() > maxIntegerWidth)
      return nullptr;
    return IntegerType::get(type.getContext(), type.getWidth());
  });
  addConversion([](cir::BoolType type) -> Type {
    return IntegerType::get(type.getContext(), 1);
  });
  addConversion([](cir::SingleType type) -> Type {
    return Float32Type::get(type.getContext());
  });
  addConversion([](cir::DoubleType type) -> Type {
    return Float64Type::get(type.getContext());
  });
  addConversion([](cir::FP128Type type) -> Type {
    return Float128Type::get(type.getContext());
  });
  addConversion([this](cir::LongDoubleType type) -> Type {
    return convertType(type.getUnderlying());
  });

  addAddressConversion<cir::PointerType>(*this);
  addAddressConversion<cir::ArrayType>(*this);
  addAddressConversion<cir::ComplexType>(*this);
  addAddressConversion<cir::VectorType>(*this);
  addAddressConversion<cir::StructType>(*this);
  addAddressConversion<cir::UnionType>(*this);

  addRejection<cir::FP16Type>(*this);
  addRejection<cir::BF16Type>(*this);
  addRejection<cir::FP80Type>(*this);
  addRejection<cir::VoidType>(*this);
  addRejection<cir::FuncType>(*this);
}

} // namespace mlir::cirtocore
