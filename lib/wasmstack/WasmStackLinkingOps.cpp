//===- WasmStackLinkingOps.cpp - Object-file level ops ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "wasmstack/WasmStackAttrs.h"
#include "wasmstack/WasmStackOps.h"

#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::wasmstack;

static constexpr uint64_t relocationSlotSize = 4;

bool DataObjectOp::isZeroInitialized() {
  if (hasRelocations())
    return false;
  std::optional<StringRef> payload = getData();
  return !payload ||
         llvm::all_of(*payload, [](char byte) { return byte == 0; });
}

static std::optional<uint32_t> getRelocationOffset(Attribute relocation) {
  if (auto address = dyn_cast<AddressRelocAttr>(relocation))
    return address.getOffset();
  if (auto function = dyn_cast<FunctionRelocAttr>(relocation))
    return function.getOffset();
  return std::nullopt;
}

LogicalResult DataObjectOp::verify() {
  if (getLocal() && getWeak())
    return emitOpError("cannot be both local and weak");

  if (!llvm::isUInt<32>(getSize()))
    return emitOpError("size must fit in 32 bits");

  if (!llvm::isPowerOf2_64(getAlignment()))
    return emitOpError("alignment must be a power of two, but got ")
           << getAlignment();

  if (getData() && getData()->size() != getSize())
    return emitOpError("payload has ")
           << getData()->size() << " bytes but size is " << getSize();

  if (!hasRelocations())
    return success();

  if (!getData())
    return emitOpError("relocations require an explicit payload");

  uint64_t firstFreeOffset = 0;
  for (Attribute relocation : getRelocationList()) {
    std::optional<uint32_t> offset = getRelocationOffset(relocation);
    if (!offset)
      return emitOpError("relocations must be #wasmstack.address_reloc or "
                         "#wasmstack.function_reloc attributes, but got ")
             << relocation;
    if (*offset < firstFreeOffset)
      return emitOpError("relocations must be sorted by offset and must not "
                         "overlap");
    if (*offset + relocationSlotSize > getSize())
      return emitOpError("relocation at offset ")
             << *offset << " does not fit in " << getSize() << " bytes";
    firstFreeOffset = *offset + relocationSlotSize;
  }
  return success();
}

LogicalResult AliasOp::verify() {
  if (getLocal() && getWeak())
    return emitOpError("cannot be both local and weak");
  return success();
}

LogicalResult AliasOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  Operation *target =
      symbolTable.lookupNearestSymbolFrom(getOperation(), getTargetAttr());
  if (!isa_and_nonnull<FuncOp, DataObjectOp>(target))
    return emitOpError("target ")
           << getTargetAttr()
           << " does not reference a wasmstack.func or wasmstack.data_object";
  return success();
}
