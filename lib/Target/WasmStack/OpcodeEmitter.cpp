//===- OpcodeEmitter.cpp - WasmStack op to binary opcode emitter ----------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "OpcodeEmitter.h"
#include "TypeEncoding.h"
#include "WasmBinaryConstants.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "wasmstack/WasmStackOps.h"
#include "llvm/Support/MathExtras.h"
#include <optional>

using namespace mlir;
using namespace mlir::wasmstack;
namespace wc = mlir::wasmstack::wasm;

namespace {
class OpcodeEmitter {
public:
  OpcodeEmitter(BinaryWriter &writer, const IndexSpace &indexSpace,
                RelocationTracker *tracker)
      : writer(writer), indexSpace(indexSpace), tracker(tracker) {}

  LogicalResult emitExpression(Block &block);

private:
  struct ScopedLabel {
    OpcodeEmitter &emitter;
    ScopedLabel(OpcodeEmitter &emitter, std::optional<StringRef> label)
        : emitter(emitter) {
      emitter.labelStack.push_back(label);
    }
    ~ScopedLabel() { emitter.labelStack.pop_back(); }
  };

  std::optional<uint32_t> resolveLabelDepth(StringRef label) const;
  uint32_t offsetInBody() const { return writer.size(); }

  LogicalResult emitOps(Block &block);
  LogicalResult emitOperation(Operation *op);

  /// Each handler encodes the ops of one category. It returns std::nullopt
  /// when `op` is not of its category.
  std::optional<LogicalResult> tryEmitConstOp(Operation *op);
  std::optional<LogicalResult> tryEmitGlobalOp(Operation *op);
  std::optional<LogicalResult> tryEmitTypedNumericOp(Operation *op);
  std::optional<LogicalResult> tryEmitSelectOp(Operation *op);
  std::optional<LogicalResult> tryEmitFixedOpcodeOp(Operation *op);
  std::optional<LogicalResult> tryEmitControlFlowOp(Operation *op);
  std::optional<LogicalResult> tryEmitCallOp(Operation *op);
  std::optional<LogicalResult> tryEmitStackSwitchingOp(Operation *op);
  std::optional<LogicalResult> tryEmitLinkingOp(Operation *op);

  LogicalResult emitBlockHeader(Operation *op, uint8_t opcode,
                                ArrayAttr paramTypes, ArrayAttr resultTypes);
  LogicalResult emitBranchDepth(Operation *op, StringRef target,
                                StringRef targetKind);
  LogicalResult emitFunctionIndexOp(Operation *op, uint8_t opcode,
                                    StringRef func);
  LogicalResult emitContTypeIndex(Operation *op, FlatSymbolRefAttr contType,
                                  StringRef qualifier = "");
  LogicalResult emitTagIndex(Operation *op, FlatSymbolRefAttr tag);
  LogicalResult emitHandlerTable(Operation *op, ArrayAttr handlers);

  /// Emits `i32.const` with an immediate that the linker replaces with the
  /// address or table index of `symbol`.
  LogicalResult emitLinkedI32Const(Operation *op, wasm::RelocType type,
                                   wasm::SymtabKind symbolKind,
                                   StringRef symbol, int32_t addend);

  void emitSymbolIndex(wasm::RelocType type, uint32_t index, StringRef symbol);
  void emitTypeIndex(uint32_t typeIdx, bool isSigned);

  BinaryWriter &writer;
  const IndexSpace &indexSpace;
  RelocationTracker *tracker;

  /// Labels of the enclosing blocks, loops, ifs and trys, innermost last. An
  /// unlabeled if also counts toward the depth of outer labels.
  SmallVector<std::optional<StringRef>> labelStack;
};
} // namespace

std::optional<uint32_t>
OpcodeEmitter::resolveLabelDepth(StringRef label) const {
  for (auto [depth, activeLabel] : llvm::enumerate(llvm::reverse(labelStack)))
    if (activeLabel == label)
      return depth;
  return std::nullopt;
}

void OpcodeEmitter::emitSymbolIndex(wc::RelocType type, uint32_t index,
                                    StringRef symbol) {
  if (!tracker) {
    writer.writeULEB128(index);
    return;
  }
  tracker->addCodeRelocation(
      {type, offsetInBody(), indexSpace.getSymbolIndex(symbol)});
  writer.writeFixedULEB128(index);
}

/// wasm-ld patches type indices after merging the type sections.
void OpcodeEmitter::emitTypeIndex(uint32_t typeIdx, bool isSigned) {
  if (!tracker) {
    if (isSigned)
      writer.writeSLEB128(static_cast<int32_t>(typeIdx));
    else
      writer.writeULEB128(typeIdx);
    return;
  }
  tracker->addCodeRelocation(
      {wc::RelocType::R_WASM_TYPE_INDEX_LEB, offsetInBody(), typeIdx});
  if (isSigned)
    writer.writeFixedSLEB128(static_cast<int32_t>(typeIdx));
  else
    writer.writeFixedULEB128(typeIdx);
}

LogicalResult OpcodeEmitter::emitExpression(Block &block) {
  if (failed(emitOps(block)))
    return failure();
  writer.writeByte(wc::Opcode::End);
  return success();
}

LogicalResult OpcodeEmitter::emitOps(Block &block) {
  for (Operation &op : block)
    if (failed(emitOperation(&op)))
      return failure();
  return success();
}

LogicalResult OpcodeEmitter::emitOperation(Operation *op) {
  bool isEncodedInFunctionPreamble = isa<LocalOp>(op);
  if (isEncodedInFunctionPreamble)
    return success();
  for (auto tryEmit :
       {&OpcodeEmitter::tryEmitConstOp, &OpcodeEmitter::tryEmitGlobalOp,
        &OpcodeEmitter::tryEmitTypedNumericOp, &OpcodeEmitter::tryEmitSelectOp,
        &OpcodeEmitter::tryEmitFixedOpcodeOp,
        &OpcodeEmitter::tryEmitControlFlowOp,
        &OpcodeEmitter::tryEmitStackSwitchingOp, &OpcodeEmitter::tryEmitCallOp,
        &OpcodeEmitter::tryEmitLinkingOp})
    if (std::optional<LogicalResult> result = (this->*tryEmit)(op))
      return *result;
  return op->emitError("unsupported operation in binary emitter: ")
         << op->getName();
}

std::optional<LogicalResult> OpcodeEmitter::tryEmitConstOp(Operation *op) {
  if (auto constOp = dyn_cast<I32ConstOp>(op)) {
    writer.writeByte(wc::Opcode::I32Const);
    writer.writeSLEB128(static_cast<int32_t>(constOp.getValue()));
    return success();
  }
  if (auto constOp = dyn_cast<I64ConstOp>(op)) {
    writer.writeByte(wc::Opcode::I64Const);
    writer.writeSLEB128(constOp.getValue());
    return success();
  }
  if (auto constOp = dyn_cast<F32ConstOp>(op)) {
    writer.writeByte(wc::Opcode::F32Const);
    writer.writeF32(constOp.getValue().convertToFloat());
    return success();
  }
  if (auto constOp = dyn_cast<F64ConstOp>(op)) {
    writer.writeByte(wc::Opcode::F64Const);
    writer.writeF64(constOp.getValue().convertToDouble());
    return success();
  }
  return std::nullopt;
}

std::optional<LogicalResult> OpcodeEmitter::tryEmitGlobalOp(Operation *op) {
  StringRef global;
  if (auto globalGet = dyn_cast<GlobalGetOp>(op)) {
    writer.writeByte(wc::Opcode::GlobalGet);
    global = globalGet.getGlobal();
  } else if (auto globalSet = dyn_cast<GlobalSetOp>(op)) {
    writer.writeByte(wc::Opcode::GlobalSet);
    global = globalSet.getGlobal();
  } else {
    return std::nullopt;
  }
  auto globalIdx = indexSpace.tryGetGlobalIndex(global);
  if (!globalIdx)
    return op->emitOpError("unresolved global symbol '")
           << global << "' in binary emitter";
  emitSymbolIndex(wc::RelocType::R_WASM_GLOBAL_INDEX_LEB, *globalIdx, global);
  return success();
}

std::optional<LogicalResult>
OpcodeEmitter::tryEmitTypedNumericOp(Operation *op) {
  using namespace wc::Opcode;
  struct OpcodePerType {
    std::optional<uint8_t> i32, i64, f32, f64;
  };
  static const DenseMap<TypeID, OpcodePerType> opcodes = {
      {TypeID::get<AddOp>(), {I32Add, I64Add, F32Add, F64Add}},
      {TypeID::get<SubOp>(), {I32Sub, I64Sub, F32Sub, F64Sub}},
      {TypeID::get<MulOp>(), {I32Mul, I64Mul, F32Mul, F64Mul}},
      {TypeID::get<DivSOp>(), {I32DivS, I64DivS, {}, {}}},
      {TypeID::get<DivUOp>(), {I32DivU, I64DivU, {}, {}}},
      {TypeID::get<RemSOp>(), {I32RemS, I64RemS, {}, {}}},
      {TypeID::get<RemUOp>(), {I32RemU, I64RemU, {}, {}}},
      {TypeID::get<AndOp>(), {I32And, I64And, {}, {}}},
      {TypeID::get<OrOp>(), {I32Or, I64Or, {}, {}}},
      {TypeID::get<XorOp>(), {I32Xor, I64Xor, {}, {}}},
      {TypeID::get<ShlOp>(), {I32Shl, I64Shl, {}, {}}},
      {TypeID::get<ShrSOp>(), {I32ShrS, I64ShrS, {}, {}}},
      {TypeID::get<ShrUOp>(), {I32ShrU, I64ShrU, {}, {}}},
      {TypeID::get<RotlOp>(), {I32Rotl, I64Rotl, {}, {}}},
      {TypeID::get<RotrOp>(), {I32Rotr, I64Rotr, {}, {}}},
      {TypeID::get<FDivOp>(), {{}, {}, F32Div, F64Div}},
      {TypeID::get<FMinOp>(), {{}, {}, F32Min, F64Min}},
      {TypeID::get<FMaxOp>(), {{}, {}, F32Max, F64Max}},
      {TypeID::get<FCopysignOp>(), {{}, {}, F32Copysign, F64Copysign}},
      {TypeID::get<ClzOp>(), {I32Clz, I64Clz, {}, {}}},
      {TypeID::get<CtzOp>(), {I32Ctz, I64Ctz, {}, {}}},
      {TypeID::get<PopcntOp>(), {I32Popcnt, I64Popcnt, {}, {}}},
      {TypeID::get<FAbsOp>(), {{}, {}, F32Abs, F64Abs}},
      {TypeID::get<FNegOp>(), {{}, {}, F32Neg, F64Neg}},
      {TypeID::get<FCeilOp>(), {{}, {}, F32Ceil, F64Ceil}},
      {TypeID::get<FFloorOp>(), {{}, {}, F32Floor, F64Floor}},
      {TypeID::get<FTruncOp>(), {{}, {}, F32Trunc, F64Trunc}},
      {TypeID::get<FNearestOp>(), {{}, {}, F32Nearest, F64Nearest}},
      {TypeID::get<FSqrtOp>(), {{}, {}, F32Sqrt, F64Sqrt}},
      {TypeID::get<EqzOp>(), {I32Eqz, I64Eqz, {}, {}}},
      {TypeID::get<EqOp>(), {I32Eq, I64Eq, F32Eq, F64Eq}},
      {TypeID::get<NeOp>(), {I32Ne, I64Ne, F32Ne, F64Ne}},
      {TypeID::get<LtSOp>(), {I32LtS, I64LtS, {}, {}}},
      {TypeID::get<LtUOp>(), {I32LtU, I64LtU, {}, {}}},
      {TypeID::get<GtSOp>(), {I32GtS, I64GtS, {}, {}}},
      {TypeID::get<GtUOp>(), {I32GtU, I64GtU, {}, {}}},
      {TypeID::get<LeSOp>(), {I32LeS, I64LeS, {}, {}}},
      {TypeID::get<LeUOp>(), {I32LeU, I64LeU, {}, {}}},
      {TypeID::get<GeSOp>(), {I32GeS, I64GeS, {}, {}}},
      {TypeID::get<GeUOp>(), {I32GeU, I64GeU, {}, {}}},
      {TypeID::get<FLtOp>(), {{}, {}, F32Lt, F64Lt}},
      {TypeID::get<FGtOp>(), {{}, {}, F32Gt, F64Gt}},
      {TypeID::get<FLeOp>(), {{}, {}, F32Le, F64Le}},
      {TypeID::get<FGeOp>(), {{}, {}, F32Ge, F64Ge}},
  };

  auto it = opcodes.find(op->getName().getTypeID());
  if (it == opcodes.end())
    return std::nullopt;
  const OpcodePerType &perType = it->second;
  Type type = op->getAttrOfType<TypeAttr>("type").getValue();
  std::optional<uint8_t> opcode = type.isInteger(32)   ? perType.i32
                                  : type.isInteger(64) ? perType.i64
                                  : type.isF32()       ? perType.f32
                                  : type.isF64()       ? perType.f64
                                                       : std::nullopt;
  if (!opcode)
    return op->emitOpError("unsupported typed opcode for '")
           << op->getName().stripDialect() << "' with type " << type;
  writer.writeByte(*opcode);
  return success();
}

/// The untyped select is limited to numeric operands.
std::optional<LogicalResult> OpcodeEmitter::tryEmitSelectOp(Operation *op) {
  auto selectOp = dyn_cast<SelectOp>(op);
  if (!selectOp)
    return std::nullopt;
  if (selectOp.getType().isIntOrFloat()) {
    writer.writeByte(wc::Opcode::Select);
    return success();
  }
  writer.writeByte(wc::Opcode::SelectTyped);
  writer.writeULEB128(1); // number of result types
  if (failed(writeValType(writer, selectOp.getType(), indexSpace)))
    return op->emitOpError("failed to encode type ") << selectOp.getType();
  return success();
}

static std::optional<uint8_t>
lookupOpcode(const DenseMap<TypeID, uint8_t> &opcodes, Operation *op) {
  auto it = opcodes.find(op->getName().getTypeID());
  if (it == opcodes.end())
    return std::nullopt;
  return it->second;
}

static uint32_t getU32Attr(Operation *op, StringRef name) {
  auto attr = op->getAttrOfType<IntegerAttr>(name);
  assert(attr && "ops of this opcode table carry the attribute");
  return attr.getValue().getZExtValue();
}

std::optional<LogicalResult>
OpcodeEmitter::tryEmitFixedOpcodeOp(Operation *op) {
  using namespace wc::Opcode;
  static const DenseMap<TypeID, uint8_t> noImmediateOps = {
      {TypeID::get<ReturnOp>(), Return},
      {TypeID::get<UnreachableOp>(), Unreachable},
      {TypeID::get<NopOp>(), Nop},
      {TypeID::get<DropOp>(), Drop},
      // Barrier is currently modeled as an identity stack fence in WasmStack
      // IR.
      {TypeID::get<BarrierOp>(), Nop},
      {TypeID::get<I32WrapI64Op>(), I32WrapI64},
      {TypeID::get<I64ExtendI32SOp>(), I64ExtendI32S},
      {TypeID::get<I64ExtendI32UOp>(), I64ExtendI32U},
      {TypeID::get<I32TruncF32SOp>(), I32TruncF32S},
      {TypeID::get<I32TruncF32UOp>(), I32TruncF32U},
      {TypeID::get<I32TruncF64SOp>(), I32TruncF64S},
      {TypeID::get<I32TruncF64UOp>(), I32TruncF64U},
      {TypeID::get<I64TruncF32SOp>(), I64TruncF32S},
      {TypeID::get<I64TruncF32UOp>(), I64TruncF32U},
      {TypeID::get<I64TruncF64SOp>(), I64TruncF64S},
      {TypeID::get<I64TruncF64UOp>(), I64TruncF64U},
      {TypeID::get<F32ConvertI32SOp>(), F32ConvertI32S},
      {TypeID::get<F32ConvertI32UOp>(), F32ConvertI32U},
      {TypeID::get<F32ConvertI64SOp>(), F32ConvertI64S},
      {TypeID::get<F32ConvertI64UOp>(), F32ConvertI64U},
      {TypeID::get<F64ConvertI32SOp>(), F64ConvertI32S},
      {TypeID::get<F64ConvertI32UOp>(), F64ConvertI32U},
      {TypeID::get<F64ConvertI64SOp>(), F64ConvertI64S},
      {TypeID::get<F64ConvertI64UOp>(), F64ConvertI64U},
      {TypeID::get<F32DemoteF64Op>(), F32DemoteF64},
      {TypeID::get<F64PromoteF32Op>(), F64PromoteF32},
      {TypeID::get<I32ReinterpretF32Op>(), I32ReinterpretF32},
      {TypeID::get<I64ReinterpretF64Op>(), I64ReinterpretF64},
      {TypeID::get<F32ReinterpretI32Op>(), F32ReinterpretI32},
      {TypeID::get<F64ReinterpretI64Op>(), F64ReinterpretI64},
      {TypeID::get<I32Extend8SOp>(), I32Extend8S},
      {TypeID::get<I32Extend16SOp>(), I32Extend16S},
      {TypeID::get<I64Extend8SOp>(), I64Extend8S},
      {TypeID::get<I64Extend16SOp>(), I64Extend16S},
      {TypeID::get<I64Extend32SOp>(), I64Extend32S},
  };
  static const DenseMap<TypeID, uint8_t> miscPrefixedOps = {
      {TypeID::get<I32TruncSatF32SOp>(), I32TruncSatF32S},
      {TypeID::get<I32TruncSatF32UOp>(), I32TruncSatF32U},
      {TypeID::get<I32TruncSatF64SOp>(), I32TruncSatF64S},
      {TypeID::get<I32TruncSatF64UOp>(), I32TruncSatF64U},
      {TypeID::get<I64TruncSatF32SOp>(), I64TruncSatF32S},
      {TypeID::get<I64TruncSatF32UOp>(), I64TruncSatF32U},
      {TypeID::get<I64TruncSatF64SOp>(), I64TruncSatF64S},
      {TypeID::get<I64TruncSatF64UOp>(), I64TruncSatF64U},
  };
  static const DenseMap<TypeID, uint8_t> localIndexOps = {
      {TypeID::get<LocalGetOp>(), LocalGet},
      {TypeID::get<LocalSetOp>(), LocalSet},
      {TypeID::get<LocalTeeOp>(), LocalTee},
  };
  struct MemoryAccess {
    uint8_t opcode;
    uint32_t naturalAlign;
  };
  static const DenseMap<TypeID, MemoryAccess> memargOps = {
      {TypeID::get<I32LoadOp>(), {I32Load, 4}},
      {TypeID::get<I64LoadOp>(), {I64Load, 8}},
      {TypeID::get<F32LoadOp>(), {F32Load, 4}},
      {TypeID::get<F64LoadOp>(), {F64Load, 8}},
      {TypeID::get<I32Load8SOp>(), {I32Load8S, 1}},
      {TypeID::get<I32Load8UOp>(), {I32Load8U, 1}},
      {TypeID::get<I32Load16SOp>(), {I32Load16S, 2}},
      {TypeID::get<I32Load16UOp>(), {I32Load16U, 2}},
      {TypeID::get<I64Load8SOp>(), {I64Load8S, 1}},
      {TypeID::get<I64Load8UOp>(), {I64Load8U, 1}},
      {TypeID::get<I64Load16SOp>(), {I64Load16S, 2}},
      {TypeID::get<I64Load16UOp>(), {I64Load16U, 2}},
      {TypeID::get<I64Load32SOp>(), {I64Load32S, 4}},
      {TypeID::get<I64Load32UOp>(), {I64Load32U, 4}},
      {TypeID::get<I32StoreOp>(), {I32Store, 4}},
      {TypeID::get<I64StoreOp>(), {I64Store, 8}},
      {TypeID::get<F32StoreOp>(), {F32Store, 4}},
      {TypeID::get<F64StoreOp>(), {F64Store, 8}},
      {TypeID::get<I32Store8Op>(), {I32Store8, 1}},
      {TypeID::get<I32Store16Op>(), {I32Store16, 2}},
      {TypeID::get<I64Store8Op>(), {I64Store8, 1}},
      {TypeID::get<I64Store16Op>(), {I64Store16, 2}},
      {TypeID::get<I64Store32Op>(), {I64Store32, 4}},
  };
  static const DenseMap<TypeID, uint8_t> memoryIndexOps = {
      {TypeID::get<MemorySizeOp>(), MemorySize},
      {TypeID::get<MemoryGrowOp>(), MemoryGrow},
  };

  if (auto opcode = lookupOpcode(noImmediateOps, op)) {
    writer.writeByte(*opcode);
    return success();
  }
  if (auto opcode = lookupOpcode(miscPrefixedOps, op)) {
    writer.writeByte(MiscPrefix);
    writer.writeByte(*opcode);
    return success();
  }
  if (auto opcode = lookupOpcode(localIndexOps, op)) {
    writer.writeByte(*opcode);
    writer.writeULEB128(getU32Attr(op, "index"));
    return success();
  }
  if (auto it = memargOps.find(op->getName().getTypeID());
      it != memargOps.end()) {
    auto [opcode, naturalAlign] = it->second;
    uint32_t align = getU32Attr(op, "align");
    if (!llvm::isPowerOf2_32(align) || align > naturalAlign)
      return op->emitOpError("alignment ")
             << align
             << " is not a power of two up to the natural alignment of "
             << naturalAlign;
    writer.writeByte(opcode);
    writer.writeULEB128(llvm::Log2_32(align));
    writer.writeULEB128(getU32Attr(op, "offset"));
    return success();
  }
  if (auto opcode = lookupOpcode(memoryIndexOps, op)) {
    writer.writeByte(*opcode);
    writer.writeByte(wc::DefaultMemoryIndex);
    return success();
  }
  if (isa<MemoryCopyOp>(op)) {
    writer.writeByte(MiscPrefix);
    writer.writeByte(MemoryCopy);
    writer.writeByte(wc::DefaultMemoryIndex); // destination
    writer.writeByte(wc::DefaultMemoryIndex); // source
    return success();
  }
  if (isa<MemoryFillOp>(op)) {
    writer.writeByte(MiscPrefix);
    writer.writeByte(MemoryFill);
    writer.writeByte(wc::DefaultMemoryIndex);
    return success();
  }
  return std::nullopt;
}

LogicalResult OpcodeEmitter::emitBlockHeader(Operation *op, uint8_t opcode,
                                             ArrayAttr paramTypes,
                                             ArrayAttr resultTypes) {
  writer.writeByte(opcode);
  if (paramTypes.empty() && resultTypes.empty()) {
    writer.writeByte(wc::BlockTypeVoid);
    return success();
  }
  if (paramTypes.empty() && resultTypes.size() == 1) {
    if (failed(writeValType(writer, cast<TypeAttr>(resultTypes[0]).getValue(),
                            indexSpace)))
      return op->emitOpError("failed to encode ")
             << op->getName().stripDialect() << " result type";
    return success();
  }
  emitTypeIndex(indexSpace.getTypeIndex(
                    IndexSpace::FuncSig::get(paramTypes, resultTypes)),
                /*isSigned=*/true);
  return success();
}

LogicalResult OpcodeEmitter::emitBranchDepth(Operation *op, StringRef target,
                                             StringRef targetKind) {
  auto depth = resolveLabelDepth(target);
  if (!depth)
    return op->emitOpError() << targetKind << " '" << target
                             << "' not found in active label stack";
  writer.writeULEB128(*depth);
  return success();
}

std::optional<LogicalResult>
OpcodeEmitter::tryEmitControlFlowOp(Operation *op) {
  auto emitLabeledBlock = [&](auto blockOp, uint8_t opcode) -> LogicalResult {
    if (failed(emitBlockHeader(op, opcode, blockOp.getParamTypes(),
                               blockOp.getResultTypes())))
      return failure();
    ScopedLabel label(*this, blockOp.getLabel());
    return emitExpression(blockOp.getBody().front());
  };
  if (auto blockOp = dyn_cast<BlockOp>(op))
    return emitLabeledBlock(blockOp, wc::Opcode::Block);
  if (auto loopOp = dyn_cast<LoopOp>(op))
    return emitLabeledBlock(loopOp, wc::Opcode::Loop);

  if (auto ifOp = dyn_cast<IfOp>(op)) {
    if (failed(emitBlockHeader(op, wc::Opcode::If, ifOp.getParamTypes(),
                               ifOp.getResultTypes())))
      return failure();
    ScopedLabel label(*this, ifOp.getLabel());
    if (failed(emitOps(ifOp.getThenBody().front())))
      return failure();
    if (!ifOp.getElseBody().empty()) {
      writer.writeByte(wc::Opcode::Else);
      if (failed(emitOps(ifOp.getElseBody().front())))
        return failure();
    }
    writer.writeByte(wc::Opcode::End);
    return success();
  }

  if (auto tryOp = dyn_cast<TryOp>(op)) {
    auto noParamTypes = ArrayAttr::get(op->getContext(), {});
    if (failed(emitBlockHeader(op, wc::Opcode::Try, noParamTypes,
                               tryOp.getResultTypes())))
      return failure();
    ScopedLabel label(*this, tryOp.getLabel());
    if (failed(emitOps(tryOp.getBody().front())))
      return failure();
    writer.writeByte(wc::Opcode::Catch);
    if (failed(emitTagIndex(op, tryOp.getTagAttr())))
      return failure();
    return emitExpression(tryOp.getHandler().front());
  }

  if (auto brOp = dyn_cast<BrOp>(op)) {
    writer.writeByte(wc::Opcode::Br);
    return emitBranchDepth(op, brOp.getTarget(), "branch target");
  }
  if (auto brIfOp = dyn_cast<BrIfOp>(op)) {
    writer.writeByte(wc::Opcode::BrIf);
    return emitBranchDepth(op, brIfOp.getTarget(), "branch target");
  }
  if (auto brTableOp = dyn_cast<BrTableOp>(op)) {
    writer.writeByte(wc::Opcode::BrTable);
    ArrayAttr targets = brTableOp.getTargets();
    writer.writeULEB128(targets.size());
    for (Attribute target : targets)
      if (failed(emitBranchDepth(op, cast<FlatSymbolRefAttr>(target).getValue(),
                                 "branch table target")))
        return failure();
    return emitBranchDepth(op, brTableOp.getDefaultTarget(),
                           "default branch target");
  }
  return std::nullopt;
}

LogicalResult OpcodeEmitter::emitFunctionIndexOp(Operation *op, uint8_t opcode,
                                                 StringRef func) {
  auto funcIdx = indexSpace.tryGetFuncIndex(func);
  if (!funcIdx)
    return op->emitOpError("unresolved function symbol '")
           << func << "' (no wasmstack.func or wasmstack.import_func)";
  writer.writeByte(opcode);
  emitSymbolIndex(wc::RelocType::R_WASM_FUNCTION_INDEX_LEB, *funcIdx, func);
  return success();
}

std::optional<LogicalResult> OpcodeEmitter::tryEmitCallOp(Operation *op) {
  if (auto callOp = dyn_cast<CallOp>(op))
    return emitFunctionIndexOp(op, wc::Opcode::Call, callOp.getCallee());

  if (auto callIndirectOp = dyn_cast<CallIndirectOp>(op)) {
    StringRef table = callIndirectOp.getTable();
    auto tableIdx = indexSpace.tryGetTableIndex(table);
    if (!tableIdx)
      return op->emitOpError("unresolved table symbol '") << table << "'";
    writer.writeByte(wc::Opcode::CallIndirect);
    emitTypeIndex(indexSpace.getTypeIndex(
                      IndexSpace::FuncSig::get(callIndirectOp.getCalleeType())),
                  /*isSigned=*/false);
    writer.writeULEB128(*tableIdx);
    return success();
  }
  return std::nullopt;
}

LogicalResult OpcodeEmitter::emitContTypeIndex(Operation *op,
                                               FlatSymbolRefAttr contType,
                                               StringRef qualifier) {
  auto contTypeIdx = indexSpace.tryGetContTypeIndex(contType.getValue());
  if (!contTypeIdx)
    return op->emitOpError("unknown ")
           << qualifier << "wasmstack.type.cont symbol " << contType;
  writer.writeULEB128(*contTypeIdx);
  return success();
}

LogicalResult OpcodeEmitter::emitTagIndex(Operation *op,
                                          FlatSymbolRefAttr tag) {
  auto tagIdx = indexSpace.tryGetTagIndex(tag.getValue());
  if (!tagIdx)
    return op->emitOpError("unknown wasmstack.tag symbol ") << tag;
  emitSymbolIndex(wc::RelocType::R_WASM_TAG_INDEX_LEB, *tagIdx, tag.getValue());
  return success();
}

LogicalResult OpcodeEmitter::emitHandlerTable(Operation *op,
                                              ArrayAttr handlers) {
  writer.writeULEB128(handlers.size());
  for (Attribute handler : handlers) {
    auto onSwitch = dyn_cast<OnSwitchHandlerAttr>(handler);
    auto onLabel = dyn_cast<OnLabelHandlerAttr>(handler);
    if (!onSwitch && !onLabel)
      return op->emitError("handlers must contain #wasmstack.on_label or "
                           "#wasmstack.on_switch attributes");

    FlatSymbolRefAttr tag = onSwitch ? onSwitch.getTag() : onLabel.getTag();
    auto tagIdx = indexSpace.tryGetTagIndex(tag.getValue());
    if (!tagIdx)
      return op->emitError("unknown handler tag symbol ") << tag;
    writer.writeULEB128(onSwitch ? wc::HandlerKind::OnSwitch
                                 : wc::HandlerKind::OnLabel);
    emitSymbolIndex(wc::RelocType::R_WASM_TAG_INDEX_LEB, *tagIdx,
                    tag.getValue());
    if (onSwitch)
      continue;

    StringRef label = onLabel.getLabel().getValue();
    auto labelDepth = resolveLabelDepth(label);
    if (!labelDepth)
      return op->emitError("handler label '")
             << label << "' not found in active label stack";
    writer.writeULEB128(*labelDepth);
  }
  return success();
}

std::optional<LogicalResult>
OpcodeEmitter::tryEmitStackSwitchingOp(Operation *op) {
  if (auto refFuncOp = dyn_cast<RefFuncOp>(op))
    return emitFunctionIndexOp(op, wc::Opcode::RefFunc,
                               refFuncOp.getFuncAttr().getValue());

  if (auto refNullOp = dyn_cast<RefNullOp>(op)) {
    writer.writeByte(wc::Opcode::RefNull);
    if (failed(writeHeapType(writer, refNullOp.getType(), indexSpace)))
      return op->emitOpError(
                 "unsupported ref.null heap type for binary encoding: ")
             << refNullOp.getType();
    return success();
  }

  if (auto contNewOp = dyn_cast<ContNewOp>(op)) {
    writer.writeByte(wc::Opcode::ContNew);
    return emitContTypeIndex(op, contNewOp.getContTypeAttr());
  }
  if (auto contBindOp = dyn_cast<ContBindOp>(op)) {
    writer.writeByte(wc::Opcode::ContBind);
    if (failed(
            emitContTypeIndex(op, contBindOp.getSrcContTypeAttr(), "source ")))
      return failure();
    return emitContTypeIndex(op, contBindOp.getDstContTypeAttr(),
                             "destination ");
  }
  if (auto suspendOp = dyn_cast<SuspendOp>(op)) {
    writer.writeByte(wc::Opcode::Suspend);
    return emitTagIndex(op, suspendOp.getTagAttr());
  }
  if (auto resumeOp = dyn_cast<ResumeOp>(op)) {
    writer.writeByte(wc::Opcode::Resume);
    if (failed(emitContTypeIndex(op, resumeOp.getContTypeAttr())))
      return failure();
    return emitHandlerTable(op, resumeOp.getHandlers());
  }
  if (auto switchOp = dyn_cast<SwitchOp>(op)) {
    writer.writeByte(wc::Opcode::Switch);
    if (failed(emitContTypeIndex(op, switchOp.getContTypeAttr())))
      return failure();
    return emitTagIndex(op, switchOp.getTagAttr());
  }
  return std::nullopt;
}

LogicalResult OpcodeEmitter::emitLinkedI32Const(Operation *op,
                                                wc::RelocType type,
                                                wc::SymtabKind symbolKind,
                                                StringRef symbol,
                                                int32_t addend) {
  if (!tracker)
    return op->emitOpError("address of '")
           << symbol
           << "' is only known to the linker and requires relocatable emission";
  std::optional<uint32_t> symbolIdx =
      indexSpace.tryGetSymbolIndex(symbol, symbolKind);
  if (!symbolIdx)
    return op->emitOpError("unresolved ")
           << (symbolKind == wc::SymtabKind::Data ? "data" : "function")
           << " symbol '" << symbol << "'";
  writer.writeByte(wc::Opcode::I32Const);
  tracker->addCodeRelocation({type, offsetInBody(), *symbolIdx, addend});
  writer.writeFixedSLEB128(0);
  return success();
}

std::optional<LogicalResult> OpcodeEmitter::tryEmitLinkingOp(Operation *op) {
  if (auto dataAddress = dyn_cast<DataAddressOp>(op))
    return emitLinkedI32Const(op, wc::RelocType::R_WASM_MEMORY_ADDR_SLEB,
                              wc::SymtabKind::Data, dataAddress.getSymbol(),
                              dataAddress.getSignedAddend());
  if (auto tableIndex = dyn_cast<TableIndexOp>(op))
    return emitLinkedI32Const(op, wc::RelocType::R_WASM_TABLE_INDEX_SLEB,
                              wc::SymtabKind::Function,
                              tableIndex.getFunction(), /*addend=*/0);
  return std::nullopt;
}

LogicalResult mlir::wasmstack::emitExpression(Block &block,
                                              BinaryWriter &writer,
                                              const IndexSpace &indexSpace,
                                              RelocationTracker *tracker) {
  return OpcodeEmitter(writer, indexSpace, tracker).emitExpression(block);
}
