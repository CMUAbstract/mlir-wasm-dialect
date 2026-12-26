//===- RelocationTracker.h - Track relocations for object files -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_TARGET_WASMSTACK_RELOCATIONTRACKER_H
#define LIB_TARGET_WASMSTACK_RELOCATIONTRACKER_H

#include "WasmBinaryConstants.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::wasmstack {

struct RelocationEntry {
  wasm::RelocType type;
  uint32_t offset; // within the contents of the relocated section
  uint32_t index;  // symbol index, or type index for R_WASM_TYPE_INDEX_LEB
  int32_t addend = 0;

  bool hasAddend() const {
    return type == wasm::RelocType::R_WASM_MEMORY_ADDR_SLEB ||
           type == wasm::RelocType::R_WASM_MEMORY_ADDR_I32;
  }
};

class RelocationTracker {
public:
  void addCodeRelocation(RelocationEntry reloc) { codeRelocs.push_back(reloc); }
  void addDataRelocation(RelocationEntry reloc) { dataRelocs.push_back(reloc); }

  /// Code relocations are recorded relative to their function body. Once the
  /// position of the body in the code section is known, this moves the
  /// relocations recorded since `first` there.
  void rebaseCodeRelocationsFrom(size_t first, uint32_t bodyOffset) {
    for (RelocationEntry &reloc : MutableArrayRef(codeRelocs).drop_front(first))
      reloc.offset += bodyOffset;
  }

  ArrayRef<RelocationEntry> getCodeRelocations() const { return codeRelocs; }
  ArrayRef<RelocationEntry> getDataRelocations() const { return dataRelocs; }

private:
  SmallVector<RelocationEntry> codeRelocs;
  SmallVector<RelocationEntry> dataRelocs;
};

} // namespace mlir::wasmstack

#endif // LIB_TARGET_WASMSTACK_RELOCATIONTRACKER_H
