//===- TypeEncoding.cpp - WasmStack type to binary encoding ---------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Target/WasmStack/TypeEncoding.h"
#include "Target/WasmStack/BinaryWriter.h"
#include "Target/WasmStack/IndexSpace.h"
#include "wasmstack/WasmStackTypes.h"

using namespace mlir;
using namespace mlir::wasmstack;
namespace wc = mlir::wasmstack::wasm;

LogicalResult wasmstack::writeHeapType(BinaryWriter &writer, Type type,
                                       const IndexSpace &indexSpace) {
  if (isa<FuncRefType>(type)) {
    writer.writeByte(wc::ValType::FuncRef);
    return success();
  }
  if (isa<ExternRefType>(type)) {
    writer.writeByte(wc::ValType::ExternRef);
    return success();
  }

  FlatSymbolRefAttr contTypeName;
  if (auto contRef = dyn_cast<ContRefType>(type))
    contTypeName = contRef.getTypeName();
  else if (auto contRefNonNull = dyn_cast<ContRefNonNullType>(type))
    contTypeName = contRefNonNull.getTypeName();
  else
    return failure();
  auto contTypeIdx = indexSpace.tryGetContTypeIndex(contTypeName.getValue());
  if (!contTypeIdx)
    return failure();
  writer.writeSLEB128(*contTypeIdx);
  return success();
}

LogicalResult wasmstack::writeValType(BinaryWriter &writer, Type type,
                                      const IndexSpace &indexSpace) {
  std::optional<wc::ValType> numericType;
  if (type.isInteger(32))
    numericType = wc::ValType::I32;
  else if (type.isInteger(64))
    numericType = wc::ValType::I64;
  else if (type.isF32())
    numericType = wc::ValType::F32;
  else if (type.isF64())
    numericType = wc::ValType::F64;
  if (numericType) {
    writer.writeByte(*numericType);
    return success();
  }

  if (isa<ContRefType>(type))
    writer.writeByte(wc::RefType::RefNull);
  else if (isa<ContRefNonNullType>(type))
    writer.writeByte(wc::RefType::Ref);
  return writeHeapType(writer, type, indexSpace);
}
