//===- CIRLayout.h - Memory layout of ClangIR types -------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_ABI_CIRLAYOUT_H
#define LIB_CIRTOCORE_ABI_CIRLAYOUT_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"

#include "clang/CIR/Dialect/IR/CIRTypes.h"

#include "llvm/ADT/DenseMap.h"

namespace mlir::cirtocore {

/// Answers layout questions about ClangIR types of one module. Answers are
/// memoized: ClangIR recomputes record layouts on every query.
class CIRLayout {
public:
  explicit CIRLayout(ModuleOp module);

  /// Bytes one object of `type` occupies in an array, padding included. `void`
  /// and function types count one byte, as in GNU C pointer arithmetic.
  uint64_t sizeOf(Type type);

  /// Bytes a load or store of a scalar of `type` accesses.
  uint64_t accessSizeOf(Type type);

  /// Alignment of the C type in bytes. That of a record comes from the module's
  /// record layout table, because the type itself does not show over-alignment.
  uint64_t alignOf(Type type);

  /// Whether `record` is passed as its first member because it was declared
  /// with `__attribute__((transparent_union))`.
  bool isTransparentUnion(cir::RecordType record) const;

  /// Whether a member of `record` was declared `_Atomic`, or as an array of
  /// `_Atomic` elements. Its type does not tell.
  bool isAtomicMember(cir::RecordType record, unsigned memberIndex) const;

  uint64_t memberOffset(cir::RecordType record, unsigned memberIndex);

private:
  uint64_t computeAlignOf(Type type);
  /// Returns null if the module has no layout attribute for `record`.
  cir::RecordLayoutAttr lookupRecordLayout(cir::RecordType record) const;

  ModuleOp module;
  DataLayout dataLayout;
  llvm::DenseMap<Type, uint64_t> alignments;
  llvm::DenseMap<Type, SmallVector<uint64_t>> memberOffsets;
};

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_ABI_CIRLAYOUT_H
