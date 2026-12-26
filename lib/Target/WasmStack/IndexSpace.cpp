//===- IndexSpace.cpp - WebAssembly index space assignment ----------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "IndexSpace.h"
#include "wasmstack/WasmStackOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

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

LogicalResult IndexSpace::analyze(ModuleOp module) {
  assert(types.empty() && funcIndexMap.empty() &&
         "analyze() must run once, on a fresh IndexSpace");
  Block &body = module.getBody().front();

  // Signatures named by wasmstack.type.func form the prefix of the type
  // section that continuation types may refer to, so their position in
  // `types` is their type index. All other signatures may mention
  // continuation references and are emitted after the continuation types.
  llvm::StringMap<uint32_t> typeFuncIndexMap;
  for (TypeFuncOp typeFunc : body.getOps<TypeFuncOp>())
    typeFuncIndexMap[typeFunc.getSymName()] =
        internSignature(FuncSig::get(typeFunc.getType()));
  preContTypeCount = types.size();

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
  for (GlobalOp global : body.getOps<GlobalOp>())
    assignNextIndex(globalIndexMap, global.getSymName());
  for (MemoryOp memory : body.getOps<MemoryOp>())
    assignNextIndex(memoryIndexMap, memory.getSymName());

  for (TypeContOp cont : body.getOps<TypeContOp>()) {
    FlatSymbolRefAttr funcType = cont.getFuncTypeAttr();
    auto funcTypeIt = typeFuncIndexMap.find(funcType.getValue());
    if (funcTypeIt == typeFuncIndexMap.end())
      return cont.emitOpError("unknown wasmstack.type.func symbol ")
             << funcType;
    contTypeIndexMap[cont.getSymName()] =
        preContTypeCount + contFuncTypeIndices.size();
    contFuncTypeIndices.push_back(funcTypeIt->second);
  }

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
  return success();
}

uint32_t IndexSpace::internSignature(const FuncSig &sig) {
  const auto *it = llvm::find(types, sig);
  if (it == types.end()) {
    types.push_back(sig);
    return types.size() - 1;
  }
  return it - types.begin();
}

std::optional<uint32_t> IndexSpace::tryGetTypeIndex(const FuncSig &sig) const {
  const auto *it = llvm::find(types, sig);
  if (it == types.end())
    return std::nullopt;
  uint32_t position = it - types.begin();
  return position < preContTypeCount ? position
                                     : position + contFuncTypeIndices.size();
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
  for (auto [segmentIndex, data] : llvm::enumerate(body.getOps<DataOp>())) {
    SymbolInfo symbol{wasm::SymtabKind::Data,
                      dataSegmentSymbolName(segmentIndex), /*elementIndex=*/0,
                      wasm::WASM_SYMBOL_BINDING_LOCAL};
    symbol.dataSegment = segmentIndex;
    symbol.dataSize = data.getData().size();
    addSymbol(std::move(symbol));
  }
}

} // namespace mlir::wasmstack
