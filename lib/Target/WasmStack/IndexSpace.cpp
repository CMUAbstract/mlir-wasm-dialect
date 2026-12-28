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

  // A function alias is another name for an index, not another function.
  for (AliasOp alias : body.getOps<AliasOp>())
    if (std::optional<uint32_t> funcIdx = tryGetFuncIndex(alias.getTarget()))
      funcIndexMap[alias.getSymName()] = *funcIdx;

  auto registerTag = [&](StringRef name, FunctionType type) {
    internSignature(FuncSig::get(type));
    assignNextIndex(tagIndexMap, name);
  };
  for (TagImportOp import : body.getOps<TagImportOp>())
    registerTag(import.getSymName(), import.getType());
  for (TagOp tag : body.getOps<TagOp>())
    registerTag(tag.getSymName(), tag.getType());

  for (TableImportOp import : body.getOps<TableImportOp>())
    assignNextIndex(tableIndexMap, import.getSymName());
  for (TableOp table : body.getOps<TableOp>())
    assignNextIndex(tableIndexMap, table.getSymName());
  for (GlobalImportOp import : body.getOps<GlobalImportOp>())
    assignNextIndex(globalIndexMap, import.getSymName());
  for (GlobalOp global : body.getOps<GlobalOp>())
    assignNextIndex(globalIndexMap, global.getSymName());
  for (MemoryOp memory : body.getOps<MemoryOp>())
    assignNextIndex(memoryIndexMap, memory.getSymName());

  auto internBlockType = [&](ArrayAttr params, ArrayAttr results) {
    bool hasInlineBlockType = params.empty() && results.size() <= 1;
    if (!hasInlineBlockType)
      internSignature(FuncSig::get(params, results));
  };
  module->walk([&](Operation *op) {
    llvm::TypeSwitch<Operation *>(op)
        .Case<BlockOp, LoopOp, IfOp>([&](auto controlOp) {
          internBlockType(controlOp.getParamTypes(),
                          controlOp.getResultTypes());
        })
        .Case([&](TryOp tryOp) {
          internBlockType(/*params=*/ArrayAttr::get(op->getContext(), {}),
                          tryOp.getResultTypes());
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

template <typename ImportOpT> static bool isOfHost(ImportOpT import) {
  return import.getModuleName() != "env" ||
         import.getImportName() != import.getSymName();
}

/// The module alone does not make a function one of the host, as in LLVM.
static bool isOfHost(FuncImportOp import) {
  return import.getHost() || import.getImportName() != import.getSymName();
}

/// An import has the name of its entry in the import section, and linkers
/// report an error when nothing defines it. With an explicit name, linkers
/// instead leave an undefined symbol to the host.
template <typename ImportOpT>
static uint32_t undefinedSymbolFlags(ImportOpT import) {
  uint32_t flags = wasm::WASM_SYMBOL_UNDEFINED;
  if (isOfHost(import))
    flags |= wasm::WASM_SYMBOL_EXPLICIT_NAME;
  return flags;
}

template <typename OpT> static uint32_t bindingFlags(OpT op) {
  if (op.getLocal())
    return wasm::WASM_SYMBOL_BINDING_LOCAL;
  if (op.getWeak())
    return wasm::WASM_SYMBOL_BINDING_WEAK;
  return 0;
}

template <typename OpT> static uint32_t weakFlag(OpT import) {
  return import.getWeak() ? uint32_t(wasm::WASM_SYMBOL_BINDING_WEAK) : 0;
}

template <typename OpT> static uint32_t retainFlag(OpT op) {
  return op.getRetain() ? uint32_t(wasm::WASM_SYMBOL_NO_STRIP) : 0;
}

template <typename OpT> static uint32_t exportedFlag(OpT op) {
  return op.getExportName() ? uint32_t(wasm::WASM_SYMBOL_EXPORTED) : 0;
}

DenseMap<Operation *, IndexSpace::DataLocation>
IndexSpace::locateData(ArrayRef<DataSegment> segments) {
  DenseMap<Operation *, DataLocation> locations;
  for (auto [segmentIndex, segment] : llvm::enumerate(segments)) {
    uint32_t index = segmentIndex;
    if (segment.fixedData)
      locations[segment.fixedData] = {index, /*offset=*/0};
    for (const PlacedDataObject &placed : segment.objects)
      locations[placed.object] = {index, placed.offset};
  }
  return locations;
}

void IndexSpace::buildSymbolTable(ModuleOp module,
                                  ArrayRef<DataSegment> segments) {
  assert(symbols.empty() && "buildSymbolTable() must run once");
  Block &body = module.getBody().front();
  addIndexedElementSymbols(body);
  addDataSymbols(body, segments);
  addAliasSymbols(body);
}

void IndexSpace::addSymbol(SymbolInfo symbol) {
  symbolIndexMap[symbol.name] = symbols.size();
  symbols.push_back(std::move(symbol));
}

void IndexSpace::addIndexedElementSymbols(Block &body) {
  for (FuncImportOp import : body.getOps<FuncImportOp>())
    addSymbol({wasm::SymtabKind::Function, import.getSymName().str(),
               getFuncIndex(import.getSymName()),
               undefinedSymbolFlags(import) | weakFlag(import)});
  for (FuncOp func : body.getOps<FuncOp>())
    addSymbol({wasm::SymtabKind::Function, func.getSymName().str(),
               getFuncIndex(func.getSymName()),
               bindingFlags(func) | retainFlag(func) | exportedFlag(func)});
  for (GlobalImportOp import : body.getOps<GlobalImportOp>())
    addSymbol({wasm::SymtabKind::Global, import.getSymName().str(),
               getGlobalIndex(import.getSymName()),
               undefinedSymbolFlags(import)});
  for (GlobalOp global : body.getOps<GlobalOp>())
    addSymbol({wasm::SymtabKind::Global, global.getSymName().str(),
               getGlobalIndex(global.getSymName()), exportedFlag(global)});
  for (TagImportOp import : body.getOps<TagImportOp>())
    addSymbol({wasm::SymtabKind::Tag, import.getSymName().str(),
               getTagIndex(import.getSymName()), undefinedSymbolFlags(import)});
  // Tags that are not exported stay local, so that equally named tags of two
  // objects do not clash.
  for (TagOp tag : body.getOps<TagOp>())
    addSymbol({wasm::SymtabKind::Tag, tag.getSymName().str(),
               getTagIndex(tag.getSymName()),
               tag.getExportName()
                   ? exportedFlag(tag)
                   : uint32_t(wasm::WASM_SYMBOL_BINDING_LOCAL)});
}

/// Segment names are made up by the emitter and may equal the name of a
/// declared symbol, so they are not entered in `symbolIndexMap`.
void IndexSpace::addFixedDataSymbol(DataOp data, uint32_t segmentIndex) {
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

void IndexSpace::addDataObjectSymbol(DataObjectOp object,
                                     DataLocation location) {
  SymbolInfo symbol{wasm::SymtabKind::Data, object.getSymName().str(),
                    /*elementIndex=*/0,
                    bindingFlags(object) | retainFlag(object)};
  symbol.dataSegment = location.segment;
  symbol.dataOffset = location.offset;
  symbol.dataSize = object.getSize();
  addSymbol(std::move(symbol));
}

void IndexSpace::addDataSymbols(Block &body, ArrayRef<DataSegment> segments) {
  DenseMap<Operation *, DataLocation> locations = locateData(segments);
  for (Operation &op : body)
    llvm::TypeSwitch<Operation *>(&op)
        .Case([&](DataOp data) {
          addFixedDataSymbol(data, locations.at(data).segment);
        })
        .Case([&](DataObjectOp object) {
          addDataObjectSymbol(object, locations.at(object));
        })
        .Case([&](DataImportOp import) {
          addSymbol({wasm::SymtabKind::Data, import.getSymName().str(),
                     /*elementIndex=*/0,
                     wasm::WASM_SYMBOL_UNDEFINED | weakFlag(import)});
        });
}

void IndexSpace::addAliasSymbols(Block &body) {
  for (AliasOp alias : body.getOps<AliasOp>()) {
    SymbolInfo symbol = symbols[getSymbolIndex(alias.getTarget())];
    symbol.name = alias.getSymName().str();
    symbol.flags = bindingFlags(alias);
    addSymbol(std::move(symbol));
  }
}

} // namespace mlir::wasmstack
