//===- RelocationTracker.h - Track relocations for object files -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TARGET_WASMSTACK_RELOCATIONTRACKER_H
#define TARGET_WASMSTACK_RELOCATIONTRACKER_H

#include "Target/WasmStack/WasmBinaryConstants.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::wasmstack {

/// A single relocation entry for a wasm object file.
struct RelocationEntry {
  wasm::RelocType type;
  uint32_t offset; // within the contents of the relocated section
  uint32_t index;  // symbol index, or type index for R_WASM_TYPE_INDEX_LEB
  int32_t addend;  // only encoded for R_WASM_MEMORY_ADDR_* types
};

inline bool relocTypeHasAddend(wasm::RelocType type) {
  return type == wasm::RelocType::R_WASM_MEMORY_ADDR_SLEB ||
         type == wasm::RelocType::R_WASM_MEMORY_ADDR_I32;
}

/// Tracks relocation entries during code and data section emission.
class RelocationTracker {
public:
  void addCodeRelocation(wasm::RelocType type, uint32_t offset,
                         uint32_t index) {
    codeRelocs.push_back({type, offset, index, /*addend=*/0});
  }

  void addDataRelocation(wasm::RelocType type, uint32_t offset,
                         uint32_t symbolIndex, int32_t addend) {
    dataRelocs.push_back({type, offset, symbolIndex, addend});
  }

  /// Code relocations are recorded relative to their function body. Once the
  /// position of the body in the code section is known, this moves the
  /// relocations recorded since `first` there.
  void rebaseCodeRelocationsFrom(size_t first, uint32_t bodyOffset) {
    for (RelocationEntry &reloc :
         llvm::MutableArrayRef(codeRelocs).drop_front(first))
      reloc.offset += bodyOffset;
  }

  llvm::ArrayRef<RelocationEntry> getCodeRelocations() const {
    return codeRelocs;
  }

  llvm::ArrayRef<RelocationEntry> getDataRelocations() const {
    return dataRelocs;
  }

private:
  llvm::SmallVector<RelocationEntry> codeRelocs;
  llvm::SmallVector<RelocationEntry> dataRelocs;
};

} // namespace mlir::wasmstack

#endif // TARGET_WASMSTACK_RELOCATIONTRACKER_H
