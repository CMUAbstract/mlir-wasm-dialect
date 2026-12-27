//===- RecordABI.cpp - How the C ABI sees record types ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RecordABI.h"
#include "../CIRToCoreTypeConverter.h"

namespace mlir::cirtocore {

static bool isFlexibleArrayMember(Type type, cir::RecordMemberKind kind) {
  auto array = dyn_cast<cir::ArrayType>(type);
  return array && array.getSize() == 0 && kind == cir::RecordMemberKind::Data;
}

static bool isEmptyMember(Type type, cir::RecordMemberKind kind) {
  switch (kind) {
  case cir::RecordMemberKind::Pad:
  case cir::RecordMemberKind::Empty:
    return true;
  case cir::RecordMemberKind::BitField:
    return false;
  case cir::RecordMemberKind::Data:
    break;
  }
  if (isFlexibleArrayMember(type, kind))
    return false;
  while (auto array = dyn_cast<cir::ArrayType>(type)) {
    if (array.getSize() == 0)
      return true;
    type = array.getElementType();
  }
  auto record = dyn_cast<cir::RecordType>(type);
  return record && isEmptyRecord(record);
}

bool isEmptyRecord(cir::RecordType record) {
  return llvm::all_of(
      llvm::zip_equal(record.getMembers(), record.getMemberKinds()),
      [](auto member) {
        auto [type, kind] = member;
        return isEmptyMember(type, kind);
      });
}

/// Appends the types of the source-level fields `member` stands for. A
/// bit-field access unit stands for every named bit-field in it.
static void appendFieldTypes(Type member, SmallVectorImpl<Type> &fields) {
  auto unit = dyn_cast<cir::BitFieldType>(member);
  if (!unit) {
    fields.push_back(member);
    return;
  }
  for (cir::BitFieldDeclAttr field : unit.getFields())
    if (!field.getIsUnnamed())
      fields.push_back(field.getDeclaredType());
}

Type getSingleElement(cir::RecordType record, CIRLayout &layout) {
  SmallVector<Type> fields;
  bool isAtomic = false;
  for (auto [index, type, kind] :
       llvm::enumerate(record.getMembers(), record.getMemberKinds())) {
    if (isEmptyMember(type, kind))
      continue;
    appendFieldTypes(type, fields);
    isAtomic |= layout.isAtomicMember(record, index);
  }
  if (fields.size() != 1)
    return nullptr;

  Type element = fields.front();
  for (auto array = dyn_cast<cir::ArrayType>(element);
       array && array.getSize() == 1; array = dyn_cast<cir::ArrayType>(element))
    element = array.getElementType();
  if (auto nested = dyn_cast<cir::RecordType>(element))
    element = isAtomic ? Type() : getSingleElement(nested, layout);
  if (!element || (isAggregateType(element) && !isa<cir::VectorType>(element)))
    return nullptr;
  return layout.sizeOf(element) == layout.sizeOf(record) ? element : nullptr;
}

} // namespace mlir::cirtocore
