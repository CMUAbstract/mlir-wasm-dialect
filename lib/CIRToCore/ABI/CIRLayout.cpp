//===- CIRLayout.cpp - Memory layout of ClangIR types -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CIRLayout.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

#include "llvm/Support/MathExtras.h"

namespace mlir::cirtocore {

/// The C alignment of a `_BitInt` stops at this many bits on wasm32. ClangIR's
/// data layout reports the alignment of LLVM's storage type, which does not.
static constexpr uint64_t maxBitIntAlignmentBits = 64;

CIRLayout::CIRLayout(ModuleOp module) : module(module), dataLayout(module) {}

uint64_t CIRLayout::sizeOf(Type type) {
  if (isa<cir::VoidType, cir::FuncType>(type))
    return 1;
  return llvm::alignTo(dataLayout.getTypeSize(type),
                       dataLayout.getTypeABIAlignment(type));
}

uint64_t CIRLayout::accessSizeOf(Type type) {
  return dataLayout.getTypeSize(type);
}

uint64_t CIRLayout::alignOf(Type type) {
  auto cached = alignments.find(type);
  if (cached != alignments.end())
    return cached->second;
  uint64_t alignment = computeAlignOf(type);
  alignments[type] = alignment;
  return alignment;
}

cir::RecordLayoutAttr
CIRLayout::lookupRecordLayout(cir::RecordType record) const {
  if (!record.getName())
    return nullptr;
  return cir::tryGetRecordLayout(module, record.getName());
}

uint64_t CIRLayout::computeAlignOf(Type type) {
  if (isa<cir::VoidType, cir::FuncType>(type))
    return 1;
  if (auto array = dyn_cast<cir::ArrayType>(type))
    return alignOf(array.getElementType());
  if (auto integer = dyn_cast<cir::IntType>(type);
      integer && integer.isBitInt())
    return integer.getBitIntAlignRequirement(maxBitIntAlignmentBits);
  if (auto record = dyn_cast<cir::RecordType>(type))
    if (cir::RecordLayoutAttr recordLayout = lookupRecordLayout(record))
      return recordLayout.getRecordAlign();
  return dataLayout.getTypeABIAlignment(type);
}

bool CIRLayout::isTransparentUnion(cir::RecordType record) const {
  if (!record.isUnion())
    return false;
  cir::RecordLayoutAttr recordLayout = lookupRecordLayout(record);
  return recordLayout && recordLayout.getTransparentUnion();
}

bool CIRLayout::isAtomicMember(cir::RecordType record,
                               unsigned memberIndex) const {
  cir::RecordLayoutAttr recordLayout = lookupRecordLayout(record);
  return recordLayout &&
         llvm::is_contained(recordLayout.getAtomicMembers(), memberIndex);
}

uint64_t CIRLayout::memberOffset(cir::RecordType record, unsigned memberIndex) {
  SmallVector<uint64_t> &offsets = memberOffsets[record];
  if (offsets.empty())
    for (unsigned index = 0, count = record.getNumElements(); index < count;
         ++index)
      offsets.push_back(record.getElementOffset(dataLayout, index));
  return offsets[memberIndex];
}

} // namespace mlir::cirtocore
