//===- IndexSpace.cpp - WebAssembly index space assignment ----------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "IndexSpace.h"
#include "TypeEncoding.h"
#include "wasmstack/WasmStackOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include <utility>

namespace mlir::wasmstack {

IndexSpace::FuncSig IndexSpace::FuncSig::get(FunctionType type) {
  return {llvm::to_vector(type.getInputs()),
          llvm::to_vector(type.getResults())};
}

IndexSpace::FuncSig IndexSpace::FuncSig::get(ArrayAttr paramTypes,
                                             ArrayAttr resultTypes) {
  return {llvm::to_vector(paramTypes.getAsValueRange<TypeAttr>()),
          llvm::to_vector(resultTypes.getAsValueRange<TypeAttr>())};
}

/// Module-level declarations are symbols of the module's symbol table, so
/// their names are unique.
static void assignNextIndex(llvm::StringMap<uint32_t> &indexMap,
                            StringRef name) {
  [[maybe_unused]] bool isNew =
      indexMap.try_emplace(name, indexMap.size()).second;
  assert(isNew && "duplicate symbol in wasmstack.module");
}

/// A type may only refer to earlier types or to types of its own recursion
/// group. The declarations are therefore ordered by their references, and
/// those that form or depend on a reference cycle become one recursion group.
void IndexSpace::declareNamedTypes(Block &body) {
  llvm::StringMap<uint32_t> typeFuncIndexMap;
  auto refersOnlyToDeclaredTypes = [&](Operation *decl) {
    if (auto cont = dyn_cast<TypeContOp>(decl))
      return typeFuncIndexMap.contains(cont.getFuncType());
    FunctionType type = cast<TypeFuncOp>(decl).getType();
    return llvm::all_of(
        llvm::concat<const Type>(type.getInputs(), type.getResults()),
        [&](Type valueType) {
          FlatSymbolRefAttr contType = getContTypeName(valueType);
          return !contType || contTypeIndexMap.contains(contType.getValue());
        });
  };
  auto declare = [&](Operation *decl) {
    if (auto typeFunc = dyn_cast<TypeFuncOp>(decl)) {
      typeFuncIndexMap[typeFunc.getSymName()] =
          internSignature(FuncSig::get(typeFunc.getType()));
      return;
    }
    auto cont = cast<TypeContOp>(decl);
    contTypeIndexMap[cont.getSymName()] = types.size();
    types.push_back({/*sig=*/{}, typeFuncIndexMap.at(cont.getFuncType())});
  };

  SmallVector<Operation *> pending;
  llvm::append_range(pending, body.getOps<TypeFuncOp>());
  llvm::append_range(pending, body.getOps<TypeContOp>());
  size_t numPending;
  do {
    numPending = pending.size();
    for (Operation *decl : std::exchange(pending, {})) {
      if (refersOnlyToDeclaredTypes(decl))
        declare(decl);
      else
        pending.push_back(decl);
    }
  } while (pending.size() < numPending);

  recGroupBegin = types.size();
  llvm::for_each(pending, declare);
  recGroupEnd = types.size();
}

void IndexSpace::analyze(ModuleOp module) {
  assert(types.empty() && funcIndexMap.empty() &&
         "analyze() must run once, on a fresh IndexSpace");
  Block &body = module.getBody().front();

  declareNamedTypes(body);

  auto registerFunction = [&](StringRef name, FunctionType type) {
    internSignature(FuncSig::get(type));
    assignNextIndex(funcIndexMap, name);
  };
  for (FuncImportOp import : body.getOps<FuncImportOp>())
    registerFunction(import.getSymName(), import.getFuncType());
  for (FuncOp func : body.getOps<FuncOp>())
    registerFunction(func.getSymName(), func.getFuncType());

  for (TagOp tag : body.getOps<TagOp>()) {
    internSignature(FuncSig::get(tag.getType()));
    assignNextIndex(tagIndexMap, tag.getSymName());
  }
  for (TableOp table : body.getOps<TableOp>())
    assignNextIndex(tableIndexMap, table.getSymName());
  for (GlobalOp global : body.getOps<GlobalOp>())
    assignNextIndex(globalIndexMap, global.getSymName());
  for (MemoryOp memory : body.getOps<MemoryOp>())
    assignNextIndex(memoryIndexMap, memory.getSymName());

  module->walk([&](Operation *op) {
    llvm::TypeSwitch<Operation *>(op)
        .Case<BlockOp, LoopOp, IfOp>([&](auto controlOp) {
          ArrayAttr params = controlOp.getParamTypes();
          ArrayAttr results = controlOp.getResultTypes();
          bool hasInlineBlockType = params.empty() && results.size() <= 1;
          if (!hasInlineBlockType)
            internSignature(FuncSig::get(params, results));
        })
        .Case([&](CallIndirectOp callIndirect) {
          internSignature(FuncSig::get(callIndirect.getCalleeType()));
        });
  });

  auto declareReferencedFunction = [&](RefFuncOp refFunc) {
    if (auto funcIdx = tryGetFuncIndex(refFunc.getFuncAttr().getValue()))
      refFuncDeclarationIndices.push_back(*funcIdx);
  };
  for (FuncOp func : body.getOps<FuncOp>())
    func->walk(declareReferencedFunction);
  for (GlobalOp global : body.getOps<GlobalOp>())
    global->walk(declareReferencedFunction);
  llvm::sort(refFuncDeclarationIndices);
  refFuncDeclarationIndices.erase(llvm::unique(refFuncDeclarationIndices),
                                  refFuncDeclarationIndices.end());
}

uint32_t IndexSpace::internSignature(const FuncSig &sig) {
  if (std::optional<uint32_t> index = tryGetTypeIndex(sig))
    return *index;
  types.push_back({sig, /*contFuncTypeIndex=*/std::nullopt});
  return types.size() - 1;
}

std::optional<uint32_t> IndexSpace::tryGetTypeIndex(const FuncSig &sig) const {
  const auto *it = llvm::find_if(types, [&](const TypeDef &type) {
    return !type.contFuncTypeIndex && type.sig == sig;
  });
  if (it == types.end())
    return std::nullopt;
  return it - types.begin();
}

void IndexSpace::buildSymbolTable(ModuleOp module) {
  assert(symbols.empty() && "buildSymbolTable() must run once");
  Block &body = module.getBody().front();
  auto addSymbol = [&](SymbolInfo symbol) {
    symbolIndexMap[symbol.name] = symbols.size();
    symbols.push_back(std::move(symbol));
  };
  auto exportedFlag = [](auto op) -> uint32_t {
    return op.getExportName() ? uint32_t(wasm::WASM_SYMBOL_EXPORTED) : 0;
  };

  for (FuncImportOp import : body.getOps<FuncImportOp>())
    addSymbol({wasm::SymtabKind::Function, import.getSymName().str(),
               getFuncIndex(import.getSymName()),
               wasm::WASM_SYMBOL_UNDEFINED | wasm::WASM_SYMBOL_EXPLICIT_NAME});
  for (FuncOp func : body.getOps<FuncOp>())
    addSymbol({wasm::SymtabKind::Function, func.getSymName().str(),
               getFuncIndex(func.getSymName()), exportedFlag(func)});
  for (GlobalOp global : body.getOps<GlobalOp>())
    addSymbol({wasm::SymtabKind::Global, global.getSymName().str(),
               getGlobalIndex(global.getSymName()), exportedFlag(global)});
  for (TagOp tag : body.getOps<TagOp>())
    addSymbol({wasm::SymtabKind::Tag, tag.getSymName().str(),
               getTagIndex(tag.getSymName()), exportedFlag(tag)});

  // Segment names are made up here and may equal the name of a declared
  // symbol, so they are not entered in `symbolIndexMap`.
  for (auto [segmentIndex, data] : llvm::enumerate(body.getOps<DataOp>())) {
    SymbolInfo symbol{wasm::SymtabKind::Data,
                      (".data." + Twine(segmentIndex)).str(),
                      /*elementIndex=*/0, wasm::WASM_SYMBOL_BINDING_LOCAL};
    symbol.dataSegment = segmentIndex;
    symbol.dataSize = data.getSizeInBytes();
    // For a global index relocation against a data symbol, the linker creates
    // a global that holds the address it gave to the data. Nothing then refers
    // to the base global itself, whose name other objects may also use.
    uint32_t &baseSymbolIndex = symbolIndexMap[data.getBaseGlobal().value()];
    symbols[baseSymbolIndex].flags |= wasm::WASM_SYMBOL_BINDING_LOCAL;
    baseSymbolIndex = symbols.size();
    symbols.push_back(std::move(symbol));
  }
}

} // namespace mlir::wasmstack
