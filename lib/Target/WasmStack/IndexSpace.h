//===- IndexSpace.h - WebAssembly index space assignment --------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TARGET_WASMSTACK_INDEXSPACE_H
#define TARGET_WASMSTACK_INDEXSPACE_H

#include "Target/WasmStack/WasmBinaryConstants.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include <optional>

namespace mlir::wasmstack {

class ModuleOp;

/// Assigns WebAssembly index-space indices to module elements.
/// Type indices are de-duplicated; function, global, memory and tag indices
/// are assigned in declaration order, imported functions first.
class IndexSpace {
public:
  /// A function signature for de-duplication in the type section.
  struct FuncSig {
    llvm::SmallVector<Type> params;
    llvm::SmallVector<Type> results;

    static FuncSig get(FunctionType type);
    static FuncSig get(ArrayAttr paramTypes, ArrayAttr resultTypes);

    bool operator==(const FuncSig &other) const {
      return params == other.params && results == other.results;
    }
  };

  /// Symbol information for the linking section symbol table.
  struct SymbolInfo {
    wasm::SymtabKind kind;
    std::string name;
    uint32_t elementIndex;
    uint32_t flags;
    uint32_t dataSegment = 0;
    uint32_t dataSize = 0;
  };

  /// Populates the index spaces. Fails when declaration references are
  /// invalid.
  LogicalResult analyze(ModuleOp module);

  /// Builds the linking symbol table from the index spaces of `analyze`.
  void buildSymbolTable(ModuleOp module);

  static std::string dataSegmentSymbolName(uint32_t segmentIndex) {
    return (".data." + llvm::Twine(segmentIndex)).str();
  }

  /// The `tryGet*` lookups serve references that the input may leave
  /// unresolved; the `get*` lookups serve elements the analysis itself
  /// registered.
  std::optional<uint32_t> tryGetTypeIndex(const FuncSig &sig) const;
  uint32_t getTypeIndex(const FuncSig &sig) const {
    return registered(tryGetTypeIndex(sig));
  }
  std::optional<uint32_t> tryGetFuncIndex(llvm::StringRef name) const {
    return lookup(funcIndexMap, name);
  }
  uint32_t getFuncIndex(llvm::StringRef name) const {
    return registered(tryGetFuncIndex(name));
  }
  std::optional<uint32_t> tryGetGlobalIndex(llvm::StringRef name) const {
    return lookup(globalIndexMap, name);
  }
  uint32_t getGlobalIndex(llvm::StringRef name) const {
    return registered(tryGetGlobalIndex(name));
  }
  std::optional<uint32_t> tryGetTagIndex(llvm::StringRef name) const {
    return lookup(tagIndexMap, name);
  }
  uint32_t getTagIndex(llvm::StringRef name) const {
    return registered(tryGetTagIndex(name));
  }
  uint32_t getMemoryIndex(llvm::StringRef name) const {
    return registered(lookup(memoryIndexMap, name));
  }
  uint32_t getSymbolIndex(llvm::StringRef name) const {
    return registered(lookup(symbolIndexMap, name));
  }
  /// Type index of a declared `wasmstack.type.cont`.
  std::optional<uint32_t> tryGetContTypeIndex(llvm::StringRef name) const {
    return lookup(contTypeIndexMap, name);
  }

  /// Type-section layout: the first `getPreContTypeCount()` signatures, then
  /// one continuation type per `getContFuncTypeIndices()` entry, then the
  /// remaining signatures.
  ArrayRef<FuncSig> getTypes() const { return types; }
  uint32_t getPreContTypeCount() const { return preContTypeCount; }
  ArrayRef<uint32_t> getContFuncTypeIndices() const {
    return contFuncTypeIndices;
  }

  /// Sorted indices of the functions that need a declarative element segment
  /// because `wasmstack.ref.func` refers to them.
  ArrayRef<uint32_t> getRefFuncDeclarationIndices() const {
    return refFuncDeclarationIndices;
  }

  ArrayRef<SymbolInfo> getSymbols() const { return symbols; }

private:
  static std::optional<uint32_t> lookup(const llvm::StringMap<uint32_t> &map,
                                        llvm::StringRef name) {
    auto it = map.find(name);
    if (it == map.end())
      return std::nullopt;
    return it->second;
  }

  static uint32_t registered(std::optional<uint32_t> index) {
    assert(index && "element was not registered by the analysis");
    return *index;
  }

  /// Returns the position of `sig` in `types`, appending it when new.
  uint32_t internSignature(const FuncSig &sig);

  llvm::SmallVector<FuncSig> types;
  uint32_t preContTypeCount = 0;
  llvm::SmallVector<uint32_t> contFuncTypeIndices;

  llvm::StringMap<uint32_t> funcIndexMap;
  llvm::StringMap<uint32_t> globalIndexMap;
  llvm::StringMap<uint32_t> memoryIndexMap;
  llvm::StringMap<uint32_t> tagIndexMap;
  llvm::StringMap<uint32_t> contTypeIndexMap;
  llvm::SmallVector<uint32_t> refFuncDeclarationIndices;

  llvm::SmallVector<SymbolInfo> symbols;
  llvm::StringMap<uint32_t> symbolIndexMap;
};

} // namespace mlir::wasmstack

#endif // TARGET_WASMSTACK_INDEXSPACE_H
