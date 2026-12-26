//===- IndexSpace.h - WebAssembly index space assignment --------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_TARGET_WASMSTACK_INDEXSPACE_H
#define LIB_TARGET_WASMSTACK_INDEXSPACE_H

#include "WasmBinaryConstants.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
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
    SmallVector<Type> params;
    SmallVector<Type> results;

    static FuncSig get(FunctionType type);
    static FuncSig get(ArrayAttr paramTypes, ArrayAttr resultTypes);

    bool operator==(const FuncSig &other) const {
      return params == other.params && results == other.results;
    }
  };

  /// An entry of the type section: the continuation type over the function
  /// type `contFuncTypeIndex` if that is set, else the function type `sig`.
  struct TypeDef {
    FuncSig sig;
    std::optional<uint32_t> contFuncTypeIndex;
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

  /// Populates the index spaces.
  void analyze(ModuleOp module);

  /// Builds the linking symbol table from the index spaces of `analyze`.
  void buildSymbolTable(ModuleOp module);

  static std::string dataSegmentSymbolName(uint32_t segmentIndex) {
    return (".data." + Twine(segmentIndex)).str();
  }

  /// The `tryGet*` lookups serve references that the input may leave
  /// unresolved; the `get*` lookups serve elements the analysis itself
  /// registered.
  uint32_t getTypeIndex(const FuncSig &sig) const {
    return registered(tryGetTypeIndex(sig));
  }
  std::optional<uint32_t> tryGetFuncIndex(StringRef name) const {
    return lookup(funcIndexMap, name);
  }
  uint32_t getFuncIndex(StringRef name) const {
    return registered(tryGetFuncIndex(name));
  }
  std::optional<uint32_t> tryGetGlobalIndex(StringRef name) const {
    return lookup(globalIndexMap, name);
  }
  uint32_t getGlobalIndex(StringRef name) const {
    return registered(tryGetGlobalIndex(name));
  }
  std::optional<uint32_t> tryGetTagIndex(StringRef name) const {
    return lookup(tagIndexMap, name);
  }
  uint32_t getTagIndex(StringRef name) const {
    return registered(tryGetTagIndex(name));
  }
  uint32_t getMemoryIndex(StringRef name) const {
    return registered(lookup(memoryIndexMap, name));
  }
  uint32_t getSymbolIndex(StringRef name) const {
    return registered(lookup(symbolIndexMap, name));
  }
  uint32_t getDataSymbolIndex(uint32_t segmentIndex) const {
    return firstDataSymbolIndex + segmentIndex;
  }
  /// The symbol of the synthetic table follows those of `getSymbols`.
  uint32_t getSyntheticTableSymbolIndex() const { return symbols.size(); }
  /// Type index of a declared `wasmstack.type.cont`.
  std::optional<uint32_t> tryGetContTypeIndex(StringRef name) const {
    return lookup(contTypeIndexMap, name);
  }

  /// The types in the order of their indices.
  ArrayRef<TypeDef> getTypes() const { return types; }

  /// The types in [begin, end) refer to each other and form one recursion
  /// group, unless the range is empty.
  uint32_t getRecGroupBegin() const { return recGroupBegin; }
  uint32_t getRecGroupEnd() const { return recGroupEnd; }

  /// Sorted indices of the functions that need a declarative element segment
  /// because `wasmstack.ref.func` refers to them.
  ArrayRef<uint32_t> getRefFuncDeclarationIndices() const {
    return refFuncDeclarationIndices;
  }

  ArrayRef<SymbolInfo> getSymbols() const { return symbols; }

private:
  static std::optional<uint32_t> lookup(const llvm::StringMap<uint32_t> &map,
                                        StringRef name) {
    auto it = map.find(name);
    if (it == map.end())
      return std::nullopt;
    return it->second;
  }

  static uint32_t registered(std::optional<uint32_t> index) {
    assert(index && "element was not registered by the analysis");
    return *index;
  }

  /// Declares the `wasmstack.type.func` and `wasmstack.type.cont` types.
  void declareNamedTypes(Block &body);

  std::optional<uint32_t> tryGetTypeIndex(const FuncSig &sig) const;

  /// Returns the type index of `sig`, adding the type when it is new.
  uint32_t internSignature(const FuncSig &sig);

  SmallVector<TypeDef> types;
  uint32_t recGroupBegin = 0;
  uint32_t recGroupEnd = 0;

  llvm::StringMap<uint32_t> funcIndexMap;
  llvm::StringMap<uint32_t> globalIndexMap;
  llvm::StringMap<uint32_t> memoryIndexMap;
  llvm::StringMap<uint32_t> tagIndexMap;
  llvm::StringMap<uint32_t> contTypeIndexMap;
  SmallVector<uint32_t> refFuncDeclarationIndices;

  SmallVector<SymbolInfo> symbols;
  llvm::StringMap<uint32_t> symbolIndexMap;
  uint32_t firstDataSymbolIndex = 0;
};

} // namespace mlir::wasmstack

#endif // LIB_TARGET_WASMSTACK_INDEXSPACE_H
