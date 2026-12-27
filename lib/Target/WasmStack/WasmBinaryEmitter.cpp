//===- WasmBinaryEmitter.cpp - Top-level binary emitter -------------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Target/WasmStack/WasmBinaryEmitter.h"
#include "BinaryWriter.h"
#include "DataSegments.h"
#include "IndexSpace.h"
#include "OpcodeEmitter.h"
#include "RelocationTracker.h"
#include "TypeEncoding.h"
#include "WasmBinaryConstants.h"
#include "wasmstack/WasmStackOps.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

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
/// manage the linear memory layout. Data without a defined memory needs the
/// import as well.
static size_t countMemoryImports(wasmstack::ModuleOp module,
                                 ArrayRef<DataSegment> segments) {
  size_t numMemories = llvm::range_size(moduleOps<MemoryOp>(module));
  return segments.empty() ? numMemories : std::max<size_t>(numMemories, 1);
}

static uint64_t countPagesCovering(ArrayRef<DataSegment> segments) {
  uint64_t dataEnd = 0;
  for (const DataSegment &segment : segments)
    dataEnd = std::max(dataEnd, segment.getEndAddress());
  return llvm::divideCeil(dataEnd, wc::pageSize);
}

static LogicalResult emitImportSection(SectionSink &sink,
                                       const IndexSpace &indexSpace,
                                       wasmstack::ModuleOp module,
                                       ArrayRef<DataSegment> segments,
                                       bool relocatable) {
  BinaryWriter imports;
  uint32_t numImports = 0;
  auto beginImport = [&](StringRef moduleName, StringRef importName,
                         wc::ImportKind kind) {
    imports.writeString(moduleName);
    imports.writeString(importName);
    imports.writeByte(kind);
    ++numImports;
  };

  // Memory imports come first, matching the LLVM object file convention.
  size_t numMemoryImports =
      relocatable ? countMemoryImports(module, segments) : 0;
  for (size_t i = 0; i < numMemoryImports; ++i) {
    beginImport("env", "__linear_memory", wc::ImportKind::Memory);
    imports.writeByte(wc::LimitKind::Min);
    imports.writeULEB128(countPagesCovering(segments));
  }
  for (FuncImportOp import : moduleOps<FuncImportOp>(module)) {
    beginImport(import.getModuleName(), import.getImportName(),
                wc::ImportKind::Func);
    imports.writeULEB128(indexSpace.getTypeIndex(
        IndexSpace::FuncSig::get(import.getFuncType())));
  }
  for (GlobalImportOp import : moduleOps<GlobalImportOp>(module)) {
    beginImport(import.getModuleName(), import.getImportName(),
                wc::ImportKind::Global);
    Type type = import.getType();
    if (failed(writeValType(imports, type, indexSpace)))
      return import.emitOpError(
                 "unsupported global value type for binary encoding: ")
             << type;
    imports.writeByte(import.getIsMutable() ? wc::Mutability::Var
                                            : wc::Mutability::Const);
  }
  for (TagImportOp import : moduleOps<TagImportOp>(module)) {
    beginImport(import.getModuleName(), import.getImportName(),
                wc::ImportKind::Tag);
    imports.writeByte(wc::TagAttributeException);
    imports.writeULEB128(
        indexSpace.getTypeIndex(IndexSpace::FuncSig::get(import.getType())));
  }
  for (TableImportOp import : moduleOps<TableImportOp>(module)) {
    beginImport(import.getModuleName(), import.getImportName(),
                wc::ImportKind::Table);
    imports.writeByte(wc::ValType::FuncRef);
    imports.writeByte(wc::LimitKind::Min);
    imports.writeULEB128(import.getMinSize());
  }
  if (numImports == 0)
    return success();

  BinaryWriter section;
  section.writeULEB128(numImports);
  section.append(imports);
  sink.writeSection(wc::SectionId::Import, section);
  return success();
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
  for (TableOp table : tables) {
    section.writeULEB128(wc::ElemSegmentActiveFuncIndices);
    section.writeULEB128(indexSpace.getTableIndex(table.getSymName()));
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

namespace {

struct Export {
  StringRef name;
  wc::ExportKind kind;
  uint32_t index;
};

} // namespace

static void writeExportSection(SectionSink &sink, ArrayRef<Export> exports) {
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

static void emitExportSection(SectionSink &sink, const IndexSpace &indexSpace,
                              wasmstack::ModuleOp module) {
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
  writeExportSection(sink, exports);
}

/// A symbol flag tells the linker to export a function. It does so under the
/// name of the symbol unless the export section of the object has another one.
static void emitExportNames(SectionSink &sink, const IndexSpace &indexSpace,
                            wasmstack::ModuleOp module) {
  SmallVector<Export> exports;
  for (FuncOp func : moduleOps<FuncOp>(module))
    if (std::optional<StringRef> name = func.getExportName();
        name && *name != func.getSymName())
      exports.push_back({*name, wc::ExportKind::Func,
                         indexSpace.getFuncIndex(func.getSymName())});
  writeExportSection(sink, exports);
}

static void emitDataCountSection(SectionSink &sink,
                                 ArrayRef<DataSegment> segments) {
  if (segments.empty())
    return;

  BinaryWriter section;
  section.writeULEB128(segments.size());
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

/// Fails if engines would reject `func` because of its number of locals. The
/// limit counts parameters and is the one the WebAssembly JavaScript Interface
/// specifies; other engines have adopted it.
static LogicalResult checkNumLocals(FuncOp func) {
  constexpr size_t maxLocals = 50000;
  size_t numLocals = func.getFuncType().getNumInputs() +
                     llvm::range_size(func.getBody().front().getOps<LocalOp>());
  if (numLocals <= maxLocals)
    return success();
  // An error on the operation would print the whole function.
  return emitError(func.getLoc())
         << "function '" << func.getSymName() << "' has " << numLocals
         << " locals, but WebAssembly engines accept at most " << maxLocals;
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
    if (failed(checkNumLocals(func)))
      return failure();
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

static LogicalResult recordRelocations(DataObjectOp object,
                                       uint32_t objectOffsetInSection,
                                       const IndexSpace &indexSpace,
                                       RelocationTracker &tracker) {
  auto record = [&](wc::RelocType type, uint32_t offsetInObject,
                    wc::SymtabKind symbolKind, FlatSymbolRefAttr symbol,
                    int32_t addend) -> LogicalResult {
    std::optional<uint32_t> symbolIdx =
        indexSpace.tryGetSymbolIndex(symbol.getValue(), symbolKind);
    if (!symbolIdx)
      return object.emitOpError("relocation refers to unknown ")
             << (symbolKind == wc::SymtabKind::Data ? "data" : "function")
             << " symbol '" << symbol.getValue() << "'";
    tracker.addDataRelocation(
        {type, objectOffsetInSection + offsetInObject, *symbolIdx, addend});
    return success();
  };

  for (Attribute relocation : object.getRelocationList()) {
    LogicalResult recorded =
        llvm::TypeSwitch<Attribute, LogicalResult>(relocation)
            .Case([&](AddressRelocAttr address) {
              return record(wc::RelocType::R_WASM_MEMORY_ADDR_I32,
                            address.getOffset(), wc::SymtabKind::Data,
                            address.getSymbol(), address.getAddend());
            })
            .Case([&](FunctionRelocAttr function) {
              return record(wc::RelocType::R_WASM_TABLE_INDEX_I32,
                            function.getOffset(), wc::SymtabKind::Function,
                            function.getSymbol(), /*addend=*/0);
            });
    if (failed(recorded))
      return failure();
  }
  return success();
}

/// Writes all bytes of `segment`, including the trailing zeros and the padding
/// between its objects.
static LogicalResult writeLinkedContents(BinaryWriter &section,
                                         const DataSegment &segment,
                                         const IndexSpace &indexSpace,
                                         RelocationTracker &tracker) {
  section.writeULEB128(segment.size);
  size_t segmentBegin = section.size();
  auto padTo = [&](uint32_t offset) {
    section.writeZeros(segmentBegin + offset - section.size());
  };
  if (DataOp data = segment.fixedData)
    section.writeRawString(data.getData());
  for (const PlacedDataObject &placed : segment.objects) {
    DataObjectOp object = placed.object;
    padTo(placed.offset);
    if (failed(recordRelocations(object, section.size(), indexSpace, tracker)))
      return failure();
    section.writeRawString(object.getData().value_or(""));
  }
  padTo(segment.size);
  return success();
}

/// Returns the index of the data section, if there is one. A null `tracker`
/// selects non-relocatable encoding. Memory starts out zeroed, so only linkers
/// need to see trailing zeros.
static FailureOr<std::optional<uint32_t>>
emitDataSection(SectionSink &sink, const IndexSpace &indexSpace,
                ArrayRef<DataSegment> segments, RelocationTracker *tracker) {
  if (segments.empty())
    return std::optional<uint32_t>();

  BinaryWriter section;
  section.writeULEB128(segments.size());
  for (const DataSegment &segment : segments) {
    section.writeULEB128(wc::DataSegmentActiveMemory0);
    section.writeByte(wc::Opcode::I32Const);
    section.writeSLEB128(static_cast<int32_t>(segment.address));
    section.writeByte(wc::Opcode::End);
    if (tracker) {
      if (failed(writeLinkedContents(section, segment, indexSpace, *tracker)))
        return failure();
      continue;
    }
    assert(segment.objects.empty() &&
           "verifyStandalone rejects linker-placed objects");
    DataOp data = segment.fixedData;
    section.writeString(data.getData());
  }
  return std::optional(sink.writeSection(wc::SectionId::Data, section));
}

static void writeLinkingSubsection(BinaryWriter &section,
                                   wc::LinkingSubsection kind,
                                   const BinaryWriter &payload) {
  section.writeByte(kind);
  section.writeULEB128(payload.size());
  section.append(payload);
}

static void writeSymbol(BinaryWriter &symbolTable,
                        const IndexSpace::SymbolInfo &symbol) {
  symbolTable.writeByte(symbol.kind);
  symbolTable.writeULEB128(symbol.flags);
  if (symbol.kind == wc::SymtabKind::Data) {
    symbolTable.writeString(symbol.name);
    if (symbol.isUndefined())
      return;
    symbolTable.writeULEB128(symbol.dataSegment);
    symbolTable.writeULEB128(symbol.dataOffset);
    symbolTable.writeULEB128(symbol.dataSize);
    return;
  }

  symbolTable.writeULEB128(symbol.elementIndex);
  bool isNamedByImportEntry =
      symbol.isUndefined() && !(symbol.flags & wc::WASM_SYMBOL_EXPLICIT_NAME);
  if (!isNamedByImportEntry)
    symbolTable.writeString(symbol.name);
}

/// Linkers run the functions in ascending priority, and those of equal priority
/// in the order of the list.
static void writeInitFuncs(BinaryWriter &section, const IndexSpace &indexSpace,
                           wasmstack::ModuleOp module) {
  struct InitFunc {
    uint32_t priority;
    uint32_t symbolIndex;
  };
  SmallVector<InitFunc> initFuncs;
  for (FuncOp func : moduleOps<FuncOp>(module))
    if (std::optional<uint32_t> priority = func.getInitPriority())
      initFuncs.push_back(
          {*priority, indexSpace.getSymbolIndex(func.getSymName())});
  if (initFuncs.empty())
    return;
  llvm::stable_sort(initFuncs, [](const InitFunc &lhs, const InitFunc &rhs) {
    return lhs.priority < rhs.priority;
  });

  BinaryWriter payload;
  payload.writeULEB128(initFuncs.size());
  for (InitFunc initFunc : initFuncs) {
    payload.writeULEB128(initFunc.priority);
    payload.writeULEB128(initFunc.symbolIndex);
  }
  writeLinkingSubsection(section, wc::LinkingSubsection::WASM_INIT_FUNCS,
                         payload);
}

static void emitLinkingSection(SectionSink &sink, const IndexSpace &indexSpace,
                               wasmstack::ModuleOp module,
                               ArrayRef<DataSegment> segments,
                               bool hasSyntheticTable) {
  BinaryWriter section;
  section.writeULEB128(wc::wasmMetadataVersion);

  BinaryWriter symbolTable;
  ArrayRef<IndexSpace::SymbolInfo> symbols = indexSpace.getSymbols();
  symbolTable.writeULEB128(symbols.size() + (hasSyntheticTable ? 1 : 0));
  for (const IndexSpace::SymbolInfo &symbol : symbols)
    writeSymbol(symbolTable, symbol);
  if (hasSyntheticTable)
    writeSymbol(symbolTable,
                {wc::SymtabKind::Table, "__wasmstack.table0",
                 wc::DefaultTableIndex, wc::WASM_SYMBOL_BINDING_LOCAL});
  writeLinkingSubsection(section, wc::LinkingSubsection::WASM_SYMBOL_TABLE,
                         symbolTable);

  if (!segments.empty()) {
    BinaryWriter segmentInfo;
    segmentInfo.writeULEB128(segments.size());
    for (const DataSegment &segment : segments) {
      segmentInfo.writeString(segment.name);
      segmentInfo.writeULEB128(segment.p2align);
      segmentInfo.writeULEB128(segment.flags);
    }
    writeLinkingSubsection(section, wc::LinkingSubsection::WASM_SEGMENT_INFO,
                           segmentInfo);
  }

  writeInitFuncs(section, indexSpace, module);
  sink.writeCustomSection("linking", section);
}

static void emitRelocSection(SectionSink &sink, StringRef name,
                             uint32_t targetSectionIndex,
                             ArrayRef<RelocationEntry> relocs) {
  assert(llvm::is_sorted(
             relocs,
             [](const RelocationEntry &lhs, const RelocationEntry &rhs) {
               return lhs.offset < rhs.offset;
             }) &&
         "linkers expect relocations in the order of their offsets");
  BinaryWriter section;
  section.writeULEB128(targetSectionIndex);
  section.writeULEB128(relocs.size());
  for (const RelocationEntry &reloc : relocs) {
    section.writeByte(reloc.type);
    section.writeULEB128(reloc.offset);
    section.writeULEB128(reloc.index);
    if (reloc.hasAddend())
      section.writeSLEB128(reloc.addend);
  }
  sink.writeCustomSection(name, section);
}

/// The symbol table leaves out the names of most imported functions, for which
/// tools would show the qualified name of the import entry.
static void emitNameSection(SectionSink &sink, const IndexSpace &indexSpace,
                            wasmstack::ModuleOp module) {
  auto imports = moduleOps<FuncImportOp>(module);
  if (imports.empty())
    return;

  BinaryWriter functionNames;
  functionNames.writeULEB128(llvm::range_size(imports));
  for (FuncImportOp import : imports) {
    functionNames.writeULEB128(indexSpace.getFuncIndex(import.getSymName()));
    functionNames.writeString(import.getSymName());
  }
  BinaryWriter section;
  section.writeByte(wc::NameSubsectionFunctions);
  section.writeULEB128(functionNames.size());
  section.append(functionNames);
  sink.writeCustomSection("name", section);
}

static bool catchesExceptions(wasmstack::ModuleOp module) {
  return module.walk([](TryOp) { return WalkResult::interrupt(); })
      .wasInterrupted();
}

/// Declares features matching wasi-sdk libc so that wasm-ld can link
/// the relocatable object with libc without feature-mismatch errors.
static void emitTargetFeaturesSection(SectionSink &sink, bool usesExceptions) {
  SmallVector<StringRef> features = {"bulk-memory"};
  if (usesExceptions)
    features.push_back("exception-handling");
  features.append({"mutable-globals", "nontrapping-fptoint", "sign-ext"});
  assert(llvm::is_sorted(features) &&
         "wasm convention: features are listed alphabetically");

  BinaryWriter section;
  section.writeULEB128(features.size());
  for (StringRef feature : features) {
    section.writeByte(wc::FeatureUsed);
    section.writeString(feature);
  }
  sink.writeCustomSection("target_features", section);
}

/// Linkers cannot parse continuation types, patch the code and data sections
/// only, build tables from relocations only, and choose the addresses of data
/// segments.
static LogicalResult verifyLinkable(wasmstack::ModuleOp module) {
  for (TypeContOp cont : moduleOps<TypeContOp>(module))
    return cont.emitOpError(
        "continuation types are not supported in relocatable output");
  for (GlobalOp global : moduleOps<GlobalOp>(module))
    for (Operation &op : global.getInit().front())
      if (isa<GlobalGetOp, RefFuncOp, DataAddressOp, TableIndexOp>(op))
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

static LogicalResult verifyStandalone(wasmstack::ModuleOp module) {
  for (DataObjectOp object : moduleOps<DataObjectOp>(module))
    return object.emitOpError(
        "is placed by the linker and requires relocatable emission");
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

  if (failed(relocatable ? verifyLinkable(module) : verifyStandalone(module)))
    return failure();

  SmallVector<DataSegment> segments = collectDataSegments(module);

  IndexSpace indexSpace;
  indexSpace.analyze(module);
  RelocationTracker relocations;
  RelocationTracker *tracker = relocatable ? &relocations : nullptr;
  if (relocatable)
    indexSpace.buildSymbolTable(module, segments);

  SmallVector<uint32_t> tableSizes;
  for (TableOp table : moduleOps<TableOp>(module))
    tableSizes.push_back(table.getFunctions().size());
  // Objects with `ref.func` get an empty table unless they import one.
  bool hasSyntheticTable = relocatable &&
                           !indexSpace.getRefFuncDeclarationIndices().empty() &&
                           moduleOps<TableImportOp>(module).empty();
  if (hasSyntheticTable)
    tableSizes.push_back(0);

  SectionSink sink;
  if (failed(emitTypeSection(sink, indexSpace, module)))
    return failure();
  if (failed(
          emitImportSection(sink, indexSpace, module, segments, relocatable)))
    return failure();
  emitFunctionSection(sink, indexSpace, module);
  emitTableSection(sink, tableSizes);
  // A relocatable object imports its memory.
  if (!relocatable)
    emitMemorySection(sink, module);
  emitTagSection(sink, indexSpace, module);
  if (failed(emitGlobalSection(sink, indexSpace, module)))
    return failure();
  if (relocatable)
    emitExportNames(sink, indexSpace, module);
  else
    emitExportSection(sink, indexSpace, module);
  if (failed(emitElementSection(sink, indexSpace, module)))
    return failure();
  emitDataCountSection(sink, segments);
  FailureOr<uint32_t> codeSectionIndex =
      emitCodeSection(sink, indexSpace, module, tracker);
  if (failed(codeSectionIndex))
    return failure();
  FailureOr<std::optional<uint32_t>> dataSectionIndex =
      emitDataSection(sink, indexSpace, segments, tracker);
  if (failed(dataSectionIndex))
    return failure();

  if (relocatable) {
    emitLinkingSection(sink, indexSpace, module, segments, hasSyntheticTable);
    if (!relocations.getCodeRelocations().empty())
      emitRelocSection(sink, "reloc.CODE", *codeSectionIndex,
                       relocations.getCodeRelocations());
    if (!relocations.getDataRelocations().empty())
      emitRelocSection(sink, "reloc.DATA", dataSectionIndex->value(),
                       relocations.getDataRelocations());
    emitNameSection(sink, indexSpace, module);
    emitTargetFeaturesSection(sink, catchesExceptions(module));
  }

  sink.flush(output);
  return success();
}
