//===- WasmBinaryEmitter.cpp - Top-level binary emitter -------------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Target/WasmStack/WasmBinaryEmitter.h"
#include "BinaryWriter.h"
#include "IndexSpace.h"
#include "OpcodeEmitter.h"
#include "RelocationTracker.h"
#include "TypeEncoding.h"
#include "WasmBinaryConstants.h"
#include "wasmstack/WasmStackOps.h"

using namespace mlir;
using namespace mlir::wasmstack;
namespace wc = mlir::wasmstack::wasm;

namespace {
/// The byte stream of the module. Sections are numbered in the order they are
/// written, because relocation sections refer to their target by that number.
class SectionSink {
public:
  SectionSink() {
    output.writeBytes(wc::wasmMagic, sizeof(wc::wasmMagic));
    output.writeBytes(wc::wasmVersion, sizeof(wc::wasmVersion));
  }

  /// Returns the index of the written section.
  uint32_t writeSection(wc::SectionId id, const BinaryWriter &contents) {
    output.writeByte(id);
    output.writeULEB128(contents.size());
    output.append(contents);
    return numSections++;
  }

  uint32_t writeCustomSection(StringRef name, const BinaryWriter &contents) {
    BinaryWriter payload;
    payload.writeString(name);
    payload.append(contents);
    return writeSection(wc::SectionId::Custom, payload);
  }

  void flush(raw_ostream &os) const { output.flush(os); }

private:
  BinaryWriter output;
  uint32_t numSections = 0;
};
} // namespace

template <typename OpT> static auto moduleOps(wasmstack::ModuleOp module) {
  return module.getBody().front().getOps<OpT>();
}

static LogicalResult emitTypeSection(SectionSink &sink,
                                     const IndexSpace &indexSpace,
                                     wasmstack::ModuleOp module) {
  BinaryWriter section;
  ArrayRef<IndexSpace::TypeDef> types = indexSpace.getTypes();
  uint32_t recGroupBegin = indexSpace.getRecGroupBegin();
  uint32_t recGroupSize = indexSpace.getRecGroupEnd() - recGroupBegin;
  section.writeULEB128(types.size() - (recGroupSize ? recGroupSize - 1 : 0));

  auto emitValTypes = [&](ArrayRef<Type> valTypes,
                          StringRef unsupportedMessage) -> LogicalResult {
    section.writeULEB128(valTypes.size());
    for (Type type : valTypes)
      if (failed(writeValType(section, type, indexSpace)))
        return module->emitError(unsupportedMessage) << type;
    return success();
  };
  for (auto [index, type] : llvm::enumerate(types)) {
    if (recGroupSize && index == recGroupBegin) {
      section.writeByte(wc::RecGroupTag);
      section.writeULEB128(recGroupSize);
    }
    if (type.contFuncTypeIndex) {
      section.writeByte(wc::ContTypeTag);
      section.writeSLEB128(*type.contFuncTypeIndex);
      continue;
    }
    section.writeByte(wc::FuncTypeTag);
    if (failed(
            emitValTypes(type.sig.params,
                         "unsupported value type in wasm type signature: ")) ||
        failed(
            emitValTypes(type.sig.results,
                         "unsupported result type in wasm type signature: ")))
      return failure();
  }

  sink.writeSection(wc::SectionId::Type, section);
  return success();
}

/// In relocatable mode, defined memories become imports so that wasm-ld can
/// manage the linear memory layout.
static void emitImportSection(SectionSink &sink, const IndexSpace &indexSpace,
                              wasmstack::ModuleOp module, bool relocatable) {
  auto funcImports = moduleOps<FuncImportOp>(module);
  size_t numMemoryImports =
      relocatable ? llvm::range_size(moduleOps<MemoryOp>(module)) : 0;
  size_t numImports = llvm::range_size(funcImports) + numMemoryImports;
  if (numImports == 0)
    return;

  BinaryWriter section;
  section.writeULEB128(numImports);
  // Memory imports come first, matching the LLVM object file convention.
  for (size_t i = 0; i < numMemoryImports; ++i) {
    section.writeString("env");
    section.writeString("__linear_memory");
    section.writeByte(wc::ImportKind::Memory);
    section.writeByte(wc::LimitKind::Min);
    section.writeULEB128(0); // min pages; the linker decides
  }
  for (FuncImportOp funcImport : funcImports) {
    section.writeString(funcImport.getModuleName());
    section.writeString(funcImport.getImportName());
    section.writeByte(wc::ImportKind::Func);
    section.writeULEB128(indexSpace.getTypeIndex(
        IndexSpace::FuncSig::get(funcImport.getFuncType())));
  }
  sink.writeSection(wc::SectionId::Import, section);
}

static void emitFunctionSection(SectionSink &sink, const IndexSpace &indexSpace,
                                wasmstack::ModuleOp module) {
  BinaryWriter section;
  auto funcs = moduleOps<FuncOp>(module);
  section.writeULEB128(llvm::range_size(funcs));
  for (FuncOp func : funcs)
    section.writeULEB128(
        indexSpace.getTypeIndex(IndexSpace::FuncSig::get(func.getFuncType())));
  sink.writeSection(wc::SectionId::Function, section);
}

static void emitTableSection(SectionSink &sink, ArrayRef<uint32_t> tableSizes) {
  if (tableSizes.empty())
    return;

  BinaryWriter section;
  section.writeULEB128(tableSizes.size());
  for (uint32_t size : tableSizes) {
    section.writeByte(wc::ValType::FuncRef);
    section.writeByte(wc::LimitKind::Min);
    section.writeULEB128(size);
  }
  sink.writeSection(wc::SectionId::Table, section);
}

static void emitMemorySection(SectionSink &sink, wasmstack::ModuleOp module) {
  auto memories = moduleOps<MemoryOp>(module);
  if (memories.empty())
    return;

  BinaryWriter section;
  section.writeULEB128(llvm::range_size(memories));
  for (MemoryOp memory : memories) {
    std::optional<uint32_t> maxPages = memory.getMaxPages();
    section.writeByte(maxPages ? wc::LimitKind::MinMax : wc::LimitKind::Min);
    section.writeULEB128(memory.getMinPages());
    if (maxPages)
      section.writeULEB128(*maxPages);
  }
  sink.writeSection(wc::SectionId::Memory, section);
}

static void emitTagSection(SectionSink &sink, const IndexSpace &indexSpace,
                           wasmstack::ModuleOp module) {
  auto tags = moduleOps<TagOp>(module);
  if (tags.empty())
    return;

  BinaryWriter section;
  section.writeULEB128(llvm::range_size(tags));
  for (TagOp tag : tags) {
    section.writeByte(wc::TagAttributeException);
    section.writeULEB128(
        indexSpace.getTypeIndex(IndexSpace::FuncSig::get(tag.getType())));
  }
  sink.writeSection(wc::SectionId::Tag, section);
}

/// Fills the tables and declares the functions that `ref.func` refers to.
static LogicalResult emitElementSection(SectionSink &sink,
                                        const IndexSpace &indexSpace,
                                        wasmstack::ModuleOp module) {
  auto tables = moduleOps<TableOp>(module);
  ArrayRef<uint32_t> declaredFuncs = indexSpace.getRefFuncDeclarationIndices();
  size_t numSegments =
      llvm::range_size(tables) + (declaredFuncs.empty() ? 0 : 1);
  if (numSegments == 0)
    return success();

  BinaryWriter section;
  section.writeULEB128(numSegments);
  for (auto [tableIndex, table] : llvm::enumerate(tables)) {
    section.writeULEB128(wc::ElemSegmentActiveFuncIndices);
    section.writeULEB128(tableIndex);
    section.writeByte(wc::Opcode::I32Const);
    section.writeSLEB128(0);
    section.writeByte(wc::Opcode::End);
    section.writeByte(wc::ElemKindFuncRef);
    section.writeULEB128(table.getFunctions().size());
    for (auto func : table.getFunctions().getAsRange<FlatSymbolRefAttr>()) {
      auto funcIdx = indexSpace.tryGetFuncIndex(func.getValue());
      if (!funcIdx)
        return table.emitOpError("unresolved function symbol ") << func;
      section.writeULEB128(*funcIdx);
    }
  }
  if (!declaredFuncs.empty()) {
    section.writeULEB128(wc::ElemSegmentDeclarativeFuncIndices);
    section.writeByte(wc::ElemKindFuncRef);
    section.writeULEB128(declaredFuncs.size());
    for (uint32_t funcIdx : declaredFuncs)
      section.writeULEB128(funcIdx);
  }
  sink.writeSection(wc::SectionId::Element, section);
  return success();
}

static LogicalResult emitGlobalSection(SectionSink &sink,
                                       const IndexSpace &indexSpace,
                                       wasmstack::ModuleOp module) {
  auto globals = moduleOps<GlobalOp>(module);
  if (globals.empty())
    return success();

  BinaryWriter section;
  section.writeULEB128(llvm::range_size(globals));
  for (GlobalOp global : globals) {
    Type type = global.getTypeAttr().getValue();
    if (failed(writeValType(section, type, indexSpace)))
      return global.emitOpError(
                 "unsupported global value type for binary encoding: ")
             << type;
    section.writeByte(global.getIsMutable() ? wc::Mutability::Var
                                            : wc::Mutability::Const);
    if (failed(emitExpression(global.getInit().front(), section, indexSpace)))
      return failure();
  }
  sink.writeSection(wc::SectionId::Global, section);
  return success();
}

static void emitExportSection(SectionSink &sink, const IndexSpace &indexSpace,
                              wasmstack::ModuleOp module) {
  struct Export {
    StringRef name;
    wc::ExportKind kind;
    uint32_t index;
  };
  SmallVector<Export> exports;
  auto addIfExported = [&](auto op, wc::ExportKind kind, uint32_t index) {
    if (std::optional<StringRef> name = op.getExportName())
      exports.push_back({*name, kind, index});
  };
  for (Operation &op : module.getBody().front()) {
    if (auto func = dyn_cast<FuncOp>(op))
      addIfExported(func, wc::ExportKind::Func,
                    indexSpace.getFuncIndex(func.getSymName()));
    else if (auto memory = dyn_cast<MemoryOp>(op))
      addIfExported(memory, wc::ExportKind::Memory,
                    indexSpace.getMemoryIndex(memory.getSymName()));
    else if (auto global = dyn_cast<GlobalOp>(op))
      addIfExported(global, wc::ExportKind::Global,
                    indexSpace.getGlobalIndex(global.getSymName()));
    else if (auto tag = dyn_cast<TagOp>(op))
      addIfExported(tag, wc::ExportKind::Tag,
                    indexSpace.getTagIndex(tag.getSymName()));
  }
  if (exports.empty())
    return;

  BinaryWriter section;
  section.writeULEB128(exports.size());
  for (const Export &entry : exports) {
    section.writeString(entry.name);
    section.writeByte(entry.kind);
    section.writeULEB128(entry.index);
  }
  sink.writeSection(wc::SectionId::Export, section);
}

static void emitDataCountSection(SectionSink &sink,
                                 wasmstack::ModuleOp module) {
  size_t numSegments = llvm::range_size(moduleOps<DataOp>(module));
  if (numSegments == 0)
    return;

  BinaryWriter section;
  section.writeULEB128(numSegments);
  sink.writeSection(wc::SectionId::DataCount, section);
}

/// Returns the function's local declarations (parameters excluded) as
/// (count, type) runs, the form of the function body preamble.
static SmallVector<std::pair<uint32_t, Type>>
groupConsecutiveLocals(FuncOp func) {
  SmallVector<std::pair<uint32_t, Type>> groups;
  for (LocalOp local : func.getBody().front().getOps<LocalOp>()) {
    Type type = local.getTypeAttr().getValue();
    if (!groups.empty() && groups.back().second == type)
      ++groups.back().first;
    else
      groups.push_back({1, type});
  }
  return groups;
}

/// Returns the index of the code section. A null `tracker` selects
/// non-relocatable encoding.
static FailureOr<uint32_t> emitCodeSection(SectionSink &sink,
                                           const IndexSpace &indexSpace,
                                           wasmstack::ModuleOp module,
                                           RelocationTracker *tracker) {
  BinaryWriter section;
  auto funcs = moduleOps<FuncOp>(module);
  section.writeULEB128(llvm::range_size(funcs));
  for (FuncOp func : funcs) {
    BinaryWriter funcBody;
    auto localGroups = groupConsecutiveLocals(func);
    funcBody.writeULEB128(localGroups.size());
    for (auto [count, type] : localGroups) {
      funcBody.writeULEB128(count);
      if (failed(writeValType(funcBody, type, indexSpace))) {
        func.emitOpError("unsupported local type for binary encoding: ")
            << type;
        return failure();
      }
    }

    size_t firstBodyReloc = tracker ? tracker->getCodeRelocations().size() : 0;
    if (failed(emitExpression(func.getBody().front(), funcBody, indexSpace,
                              tracker)))
      return failure();

    section.writeULEB128(funcBody.size());
    if (tracker)
      tracker->rebaseCodeRelocationsFrom(firstBodyReloc, section.size());
    section.append(funcBody);
  }
  return sink.writeSection(wc::SectionId::Code, section);
}

/// Memory starts out zeroed, so only linkers need to see trailing zeros.
static void emitDataSection(SectionSink &sink, wasmstack::ModuleOp module,
                            bool relocatable) {
  auto segments = moduleOps<DataOp>(module);
  if (segments.empty())
    return;

  BinaryWriter section;
  section.writeULEB128(llvm::range_size(segments));
  for (DataOp segment : segments) {
    section.writeULEB128(wc::DataSegmentActiveMemory0);
    section.writeByte(wc::Opcode::I32Const);
    section.writeSLEB128(static_cast<int32_t>(segment.getOffset()));
    section.writeByte(wc::Opcode::End);
    std::string data = segment.getData().str();
    if (relocatable)
      data.resize(segment.getSizeInBytes());
    section.writeString(data);
  }
  sink.writeSection(wc::SectionId::Data, section);
}

static void writeLinkingSubsection(BinaryWriter &section,
                                   wc::LinkingSubsection kind,
                                   const BinaryWriter &payload) {
  section.writeByte(kind);
  section.writeULEB128(payload.size());
  section.append(payload);
}

static void emitLinkingSection(SectionSink &sink, const IndexSpace &indexSpace,
                               wasmstack::ModuleOp module,
                               bool hasSyntheticTable) {
  BinaryWriter section;
  section.writeULEB128(wc::wasmMetadataVersion);

  BinaryWriter symbolTable;
  ArrayRef<IndexSpace::SymbolInfo> symbols = indexSpace.getSymbols();
  symbolTable.writeULEB128(symbols.size() + (hasSyntheticTable ? 1 : 0));
  for (const IndexSpace::SymbolInfo &symbol : symbols) {
    symbolTable.writeByte(symbol.kind);
    symbolTable.writeULEB128(symbol.flags);
    if (symbol.kind == wc::SymtabKind::Data) {
      symbolTable.writeString(symbol.name);
      symbolTable.writeULEB128(symbol.dataSegment);
      symbolTable.writeULEB128(0); // offset within the segment
      symbolTable.writeULEB128(symbol.dataSize);
    } else {
      assert((!(symbol.flags & wc::WASM_SYMBOL_UNDEFINED) ||
              (symbol.flags & wc::WASM_SYMBOL_EXPLICIT_NAME)) &&
             "an undefined symbol has a name only with EXPLICIT_NAME");
      symbolTable.writeULEB128(symbol.elementIndex);
      symbolTable.writeString(symbol.name);
    }
  }
  if (hasSyntheticTable) {
    symbolTable.writeByte(wc::SymtabKind::Table);
    symbolTable.writeULEB128(wc::WASM_SYMBOL_BINDING_LOCAL);
    symbolTable.writeULEB128(wc::DefaultTableIndex);
    symbolTable.writeString("__wasmstack.table0");
  }
  writeLinkingSubsection(section, wc::LinkingSubsection::WASM_SYMBOL_TABLE,
                         symbolTable);

  if (auto segments = moduleOps<DataOp>(module); !segments.empty()) {
    BinaryWriter segmentInfo;
    segmentInfo.writeULEB128(llvm::range_size(segments));
    for (auto [segmentIndex, segment] : llvm::enumerate(segments)) {
      // Linkers do not store the contents of .bss segments.
      StringRef prefix = segment.getData().empty() ? ".bss." : ".data.";
      segmentInfo.writeString((prefix + Twine(segmentIndex)).str());
      // The offset meets the alignment that the source asked for. Offset 0
      // meets any, so use the largest natural alignment of a memory access
      // there.
      uint32_t offset = segment.getOffset();
      segmentInfo.writeULEB128(offset == 0 ? 4 : llvm::countr_zero(offset));
      segmentInfo.writeULEB128(0); // flags
    }
    writeLinkingSubsection(section, wc::LinkingSubsection::WASM_SEGMENT_INFO,
                           segmentInfo);
  }

  sink.writeCustomSection("linking", section);
}

static void emitRelocSection(SectionSink &sink, StringRef name,
                             uint32_t targetSectionIndex,
                             ArrayRef<RelocationEntry> relocs) {
  BinaryWriter section;
  section.writeULEB128(targetSectionIndex);
  section.writeULEB128(relocs.size());
  for (const RelocationEntry &reloc : relocs) {
    section.writeByte(reloc.type);
    section.writeULEB128(reloc.offset);
    section.writeULEB128(reloc.index);
  }
  sink.writeCustomSection(name, section);
}

/// Declares features matching wasi-sdk libc so that wasm-ld can link
/// the relocatable object with libc without feature-mismatch errors.
static void emitTargetFeaturesSection(SectionSink &sink) {
  static constexpr llvm::StringLiteral features[] = {
      "bulk-memory",
      "mutable-globals",
      "nontrapping-fptoint",
      "sign-ext",
  };
  assert(llvm::is_sorted(features) &&
         "wasm convention: features are listed alphabetically");

  BinaryWriter section;
  section.writeULEB128(std::size(features));
  for (StringRef feature : features) {
    section.writeByte(wc::FeatureUsed);
    section.writeString(feature);
  }
  sink.writeCustomSection("target_features", section);
}

/// Linkers cannot parse continuation types, patch indices in the code section
/// only, build tables from relocations only, and choose the addresses of data
/// segments.
static LogicalResult verifyLinkable(wasmstack::ModuleOp module) {
  for (TypeContOp cont : moduleOps<TypeContOp>(module))
    return cont.emitOpError(
        "continuation types are not supported in relocatable output");
  for (GlobalOp global : moduleOps<GlobalOp>(module))
    for (Operation &op : global.getInit().front())
      if (isa<GlobalGetOp, RefFuncOp>(op))
        return op.emitOpError("cannot be relocated in a global initializer");
  for (TableOp table : moduleOps<TableOp>(module))
    return table.emitOpError("tables are not supported in relocatable output");
  for (DataOp data : moduleOps<DataOp>(module))
    if (!data.getBaseGlobal())
      return data.emitOpError(
          "needs a base global in relocatable output, where the linker chooses "
          "the address");
  return success();
}

LogicalResult mlir::wasmstack::emitWasmBinary(Operation *op,
                                              llvm::raw_ostream &output,
                                              bool relocatable) {
  auto module = dyn_cast<wasmstack::ModuleOp>(op);
  if (!module) {
    auto topModule = dyn_cast<mlir::ModuleOp>(op);
    if (!topModule)
      return op->emitError("emitWasmBinary expects input op to be module or "
                           "wasmstack.module");
    auto nestedModules =
        llvm::to_vector(topModule.getOps<wasmstack::ModuleOp>());
    if (nestedModules.empty())
      return op->emitError(
          "expected one top-level wasmstack.module, found none");
    if (nestedModules.size() > 1)
      return op->emitError("expected one top-level wasmstack.module, found ")
             << nestedModules.size();
    module = nestedModules.front();
  }

  if (relocatable && failed(verifyLinkable(module)))
    return failure();

  IndexSpace indexSpace;
  indexSpace.analyze(module);
  RelocationTracker relocations;
  RelocationTracker *tracker = relocatable ? &relocations : nullptr;
  if (relocatable)
    indexSpace.buildSymbolTable(module);

  SmallVector<uint32_t> tableSizes;
  for (TableOp table : moduleOps<TableOp>(module))
    tableSizes.push_back(table.getFunctions().size());
  // Objects with `ref.func` get an empty table.
  bool hasSyntheticTable =
      relocatable && !indexSpace.getRefFuncDeclarationIndices().empty();
  if (hasSyntheticTable)
    tableSizes.push_back(0);

  SectionSink sink;
  if (failed(emitTypeSection(sink, indexSpace, module)))
    return failure();
  emitImportSection(sink, indexSpace, module, relocatable);
  emitFunctionSection(sink, indexSpace, module);
  emitTableSection(sink, tableSizes);
  // A relocatable object imports its memory and expresses exports as symbol
  // flags.
  if (!relocatable)
    emitMemorySection(sink, module);
  emitTagSection(sink, indexSpace, module);
  if (failed(emitGlobalSection(sink, indexSpace, module)))
    return failure();
  if (!relocatable)
    emitExportSection(sink, indexSpace, module);
  if (failed(emitElementSection(sink, indexSpace, module)))
    return failure();
  emitDataCountSection(sink, module);
  FailureOr<uint32_t> codeSectionIndex =
      emitCodeSection(sink, indexSpace, module, tracker);
  if (failed(codeSectionIndex))
    return failure();
  emitDataSection(sink, module, relocatable);

  if (relocatable) {
    emitLinkingSection(sink, indexSpace, module, hasSyntheticTable);
    if (!relocations.getCodeRelocations().empty())
      emitRelocSection(sink, "reloc.CODE", *codeSectionIndex,
                       relocations.getCodeRelocations());
    emitTargetFeaturesSection(sink);
  }

  sink.flush(output);
  return success();
}
