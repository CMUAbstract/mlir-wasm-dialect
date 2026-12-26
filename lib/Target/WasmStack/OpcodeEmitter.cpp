//===- OpcodeEmitter.cpp - WasmStack op to binary opcode emitter -*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Target/WasmStack/OpcodeEmitter.h"
#include "Target/WasmStack/WasmBinaryConstants.h"
#include "wasmstack/WasmStackOps.h"

using namespace mlir;
using namespace mlir::wasmstack;
namespace wc = mlir::wasmstack::wasm;

//===----------------------------------------------------------------------===//
// Label resolution
//===----------------------------------------------------------------------===//

std::optional<uint32_t>
OpcodeEmitter::resolveLabelDepth(llvm::StringRef label) const {
  uint32_t depth = 0;
  for (auto it = labelStack.rbegin(), end = labelStack.rend(); it != end;
       ++it, ++depth) {
    if (it->first == label)
      return depth;
  }
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Block type encoding
//===----------------------------------------------------------------------===//

bool OpcodeEmitter::emitBlockType(Operation *op, ArrayAttr paramTypes,
                                  ArrayAttr resultTypes) {
  bool noParams = !paramTypes || paramTypes.empty();
  size_t numResults = resultTypes ? resultTypes.size() : 0;

  if (noParams && numResults == 0) {
    // void block type
    writer.writeByte(wc::BlockTypeVoid);
    return true;
  }
  if (noParams && numResults == 1) {
    // Single result type - encode as valtype byte
    Type resultType = cast<TypeAttr>(resultTypes[0]).getValue();
    return writer.writeValType(resultType, &indexSpace);
  }

  // Multi-value: encode as type index (signed LEB128)
  IndexSpace::FuncSig sig;
  if (paramTypes) {
    for (Attribute a : paramTypes)
      sig.params.push_back(cast<TypeAttr>(a).getValue());
  }
  if (resultTypes) {
    for (Attribute a : resultTypes)
      sig.results.push_back(cast<TypeAttr>(a).getValue());
  }
  auto typeIdx = indexSpace.tryGetTypeIndex(sig);
  if (!typeIdx) {
    op->emitOpError("block signature type was not indexed for binary "
                    "encoding");
    return false;
  }
  if (tracker) {
    // In relocatable mode, use fixed-width encoding with a type index
    // relocation so wasm-ld can patch the index after merging type sections.
    tracker->addCodeRelocation(
        static_cast<uint8_t>(wc::RelocType::R_WASM_TYPE_INDEX_LEB),
        sectionOffset + writer.offset(), *typeIdx);
    writer.writeFixedSLEB128(static_cast<int32_t>(*typeIdx));
  } else {
    writer.writeSLEB128(static_cast<int32_t>(*typeIdx));
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Function body emission
//===----------------------------------------------------------------------===//

bool OpcodeEmitter::emitFunctionBody(Operation *funcOp) {
  auto func = cast<FuncOp>(funcOp);
  Block &body = func.getBody().front();

  for (Operation &op : body) {
    if (!emitOperation(&op))
      return false;
  }

  // Emit implicit end for function body
  writer.writeByte(wc::Opcode::End);
  return true;
}

//===----------------------------------------------------------------------===//
// Operation dispatch
//===----------------------------------------------------------------------===//

bool OpcodeEmitter::emitOperation(Operation *op) {
  if (emitConstOp(op) || emitGlobalOp(op) || emitTypedNumericOp(op) ||
      emitFixedOpcodeOp(op) || emitControlFlowOp(op) ||
      emitStackSwitchingOp(op) || emitCallOp(op))
    return true;

  // Skip local declarations (handled in code section preamble)
  if (isa<LocalOp>(op))
    return true;

  op->emitError("unsupported operation in binary emitter: ") << op->getName();
  return false;
}

//===----------------------------------------------------------------------===//
// Constants
//===----------------------------------------------------------------------===//

bool OpcodeEmitter::emitConstOp(Operation *op) {
  if (auto constOp = dyn_cast<I32ConstOp>(op)) {
    writer.writeByte(wc::Opcode::I32Const);
    writer.writeSLEB128(static_cast<int32_t>(constOp.getValue()));
    return true;
  }
  if (auto constOp = dyn_cast<I64ConstOp>(op)) {
    writer.writeByte(wc::Opcode::I64Const);
    writer.writeSLEB128(constOp.getValue());
    return true;
  }
  if (auto constOp = dyn_cast<F32ConstOp>(op)) {
    writer.writeByte(wc::Opcode::F32Const);
    writer.writeF32(constOp.getValue().convertToFloat());
    return true;
  }
  if (auto constOp = dyn_cast<F64ConstOp>(op)) {
    writer.writeByte(wc::Opcode::F64Const);
    writer.writeF64(constOp.getValue().convertToDouble());
    return true;
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Global variable operations
//===----------------------------------------------------------------------===//

bool OpcodeEmitter::emitGlobalOp(Operation *op) {
  if (auto globalGet = dyn_cast<GlobalGetOp>(op)) {
    writer.writeByte(wc::Opcode::GlobalGet);
    auto idx = indexSpace.tryGetGlobalIndex(globalGet.getGlobal());
    if (!idx) {
      globalGet.emitOpError("unresolved global symbol '")
          << globalGet.getGlobal() << "' in binary emitter";
      return false;
    }
    if (tracker) {
      auto symIdx = indexSpace.tryGetSymbolIndex(globalGet.getGlobal());
      if (!symIdx) {
        globalGet.emitOpError("missing relocation symbol for global '")
            << globalGet.getGlobal() << "'";
        return false;
      }
      tracker->addCodeRelocation(
          static_cast<uint8_t>(wc::RelocType::R_WASM_GLOBAL_INDEX_LEB),
          sectionOffset + writer.offset(), *symIdx);
      writer.writeFixedULEB128(*idx);
    } else {
      writer.writeULEB128(*idx);
    }
    return true;
  }
  if (auto globalSet = dyn_cast<GlobalSetOp>(op)) {
    writer.writeByte(wc::Opcode::GlobalSet);
    auto idx = indexSpace.tryGetGlobalIndex(globalSet.getGlobal());
    if (!idx) {
      globalSet.emitOpError("unresolved global symbol '")
          << globalSet.getGlobal() << "' in binary emitter";
      return false;
    }
    if (tracker) {
      auto symIdx = indexSpace.tryGetSymbolIndex(globalSet.getGlobal());
      if (!symIdx) {
        globalSet.emitOpError("missing relocation symbol for global '")
            << globalSet.getGlobal() << "'";
        return false;
      }
      tracker->addCodeRelocation(
          static_cast<uint8_t>(wc::RelocType::R_WASM_GLOBAL_INDEX_LEB),
          sectionOffset + writer.offset(), *symIdx);
      writer.writeFixedULEB128(*idx);
    } else {
      writer.writeULEB128(*idx);
    }
    return true;
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Operations whose encoding is fully determined by the op kind
//===----------------------------------------------------------------------===//

bool OpcodeEmitter::emitTypedNumericOp(Operation *op) {
  using namespace wc::Opcode;
  struct OpcodePerType {
    std::optional<uint8_t> i32, i64, f32, f64;
  };
  static const llvm::DenseMap<TypeID, OpcodePerType> opcodes = {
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
    return false;
  const OpcodePerType &perType = it->second;
  Type type = op->getAttrOfType<TypeAttr>("type").getValue();
  std::optional<uint8_t> opcode = type.isInteger(32)   ? perType.i32
                                  : type.isInteger(64) ? perType.i64
                                  : type.isF32()       ? perType.f32
                                  : type.isF64()       ? perType.f64
                                                       : std::nullopt;
  if (!opcode) {
    op->emitOpError("unsupported typed opcode for '")
        << op->getName().stripDialect() << "' with type " << type;
    return false;
  }
  writer.writeByte(*opcode);
  return true;
}

static std::optional<uint8_t>
lookupOpcode(const llvm::DenseMap<TypeID, uint8_t> &opcodes, Operation *op) {
  auto it = opcodes.find(op->getName().getTypeID());
  if (it == opcodes.end())
    return std::nullopt;
  return it->second;
}

static uint32_t getU32Attr(Operation *op, llvm::StringRef name) {
  return op->getAttrOfType<IntegerAttr>(name).getValue().getZExtValue();
}

/// Not llvm::Log2_32: an alignment of 0 must encode as 0.
static uint32_t floorLog2(uint32_t value) {
  uint32_t log2 = 0;
  for (; value > 1; value >>= 1)
    ++log2;
  return log2;
}

bool OpcodeEmitter::emitFixedOpcodeOp(Operation *op) {
  using namespace wc::Opcode;
  static const llvm::DenseMap<TypeID, uint8_t> noImmediateOps = {
      {TypeID::get<ReturnOp>(), Return},
      {TypeID::get<UnreachableOp>(), Unreachable},
      {TypeID::get<NopOp>(), Nop},
      {TypeID::get<DropOp>(), Drop},
      {TypeID::get<SelectOp>(), Select},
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
  };
  static const llvm::DenseMap<TypeID, uint8_t> miscPrefixedOps = {
      {TypeID::get<I32TruncSatF32SOp>(), I32TruncSatF32S},
      {TypeID::get<I32TruncSatF32UOp>(), I32TruncSatF32U},
      {TypeID::get<I32TruncSatF64SOp>(), I32TruncSatF64S},
      {TypeID::get<I32TruncSatF64UOp>(), I32TruncSatF64U},
      {TypeID::get<I64TruncSatF32SOp>(), I64TruncSatF32S},
      {TypeID::get<I64TruncSatF32UOp>(), I64TruncSatF32U},
      {TypeID::get<I64TruncSatF64SOp>(), I64TruncSatF64S},
      {TypeID::get<I64TruncSatF64UOp>(), I64TruncSatF64U},
  };
  static const llvm::DenseMap<TypeID, uint8_t> localIndexOps = {
      {TypeID::get<LocalGetOp>(), LocalGet},
      {TypeID::get<LocalSetOp>(), LocalSet},
      {TypeID::get<LocalTeeOp>(), LocalTee},
  };
  static const llvm::DenseMap<TypeID, uint8_t> memargOps = {
      {TypeID::get<I32LoadOp>(), I32Load},
      {TypeID::get<I64LoadOp>(), I64Load},
      {TypeID::get<F32LoadOp>(), F32Load},
      {TypeID::get<F64LoadOp>(), F64Load},
      {TypeID::get<I32Load8SOp>(), I32Load8S},
      {TypeID::get<I32Load8UOp>(), I32Load8U},
      {TypeID::get<I32Load16SOp>(), I32Load16S},
      {TypeID::get<I32Load16UOp>(), I32Load16U},
      {TypeID::get<I64Load8SOp>(), I64Load8S},
      {TypeID::get<I64Load8UOp>(), I64Load8U},
      {TypeID::get<I64Load16SOp>(), I64Load16S},
      {TypeID::get<I64Load16UOp>(), I64Load16U},
      {TypeID::get<I64Load32SOp>(), I64Load32S},
      {TypeID::get<I64Load32UOp>(), I64Load32U},
      {TypeID::get<I32StoreOp>(), I32Store},
      {TypeID::get<I64StoreOp>(), I64Store},
      {TypeID::get<F32StoreOp>(), F32Store},
      {TypeID::get<F64StoreOp>(), F64Store},
      {TypeID::get<I32Store8Op>(), I32Store8},
      {TypeID::get<I32Store16Op>(), I32Store16},
      {TypeID::get<I64Store8Op>(), I64Store8},
      {TypeID::get<I64Store16Op>(), I64Store16},
      {TypeID::get<I64Store32Op>(), I64Store32},
  };
  static const llvm::DenseMap<TypeID, uint8_t> memoryIndexOps = {
      {TypeID::get<MemorySizeOp>(), MemorySize},
      {TypeID::get<MemoryGrowOp>(), MemoryGrow},
  };

  if (auto opcode = lookupOpcode(noImmediateOps, op)) {
    writer.writeByte(*opcode);
    return true;
  }
  if (auto opcode = lookupOpcode(miscPrefixedOps, op)) {
    writer.writeByte(MiscPrefix);
    writer.writeByte(*opcode);
    return true;
  }
  if (auto opcode = lookupOpcode(localIndexOps, op)) {
    writer.writeByte(*opcode);
    writer.writeULEB128(getU32Attr(op, "index"));
    return true;
  }
  if (auto opcode = lookupOpcode(memargOps, op)) {
    writer.writeByte(*opcode);
    writer.writeULEB128(floorLog2(getU32Attr(op, "align")));
    writer.writeULEB128(getU32Attr(op, "offset"));
    return true;
  }
  if (auto opcode = lookupOpcode(memoryIndexOps, op)) {
    writer.writeByte(*opcode);
    writer.writeByte(0x00); // memory index 0
    return true;
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Control flow operations
//===----------------------------------------------------------------------===//

bool OpcodeEmitter::emitControlFlowOp(Operation *op) {
  if (auto blockOp = dyn_cast<BlockOp>(op)) {
    writer.writeByte(wc::Opcode::Block);
    if (!emitBlockType(op, blockOp.getParamTypes(), blockOp.getResultTypes())) {
      blockOp.emitOpError("failed to encode block result type");
      return false;
    }

    // Push label and emit body
    ScopedLabel label(*this, blockOp.getLabel(), /*isLoop=*/false);
    for (Operation &innerOp : blockOp.getBody().front()) {
      if (!emitOperation(&innerOp))
        return false;
    }
    writer.writeByte(wc::Opcode::End);
    return true;
  }

  if (auto loopOp = dyn_cast<LoopOp>(op)) {
    writer.writeByte(wc::Opcode::Loop);
    if (!emitBlockType(op, loopOp.getParamTypes(), loopOp.getResultTypes())) {
      loopOp.emitOpError("failed to encode loop result type");
      return false;
    }

    // Push label and emit body
    ScopedLabel label(*this, loopOp.getLabel(), /*isLoop=*/true);
    for (Operation &innerOp : loopOp.getBody().front()) {
      if (!emitOperation(&innerOp))
        return false;
    }
    writer.writeByte(wc::Opcode::End);
    return true;
  }

  if (auto ifOp = dyn_cast<IfOp>(op)) {
    writer.writeByte(wc::Opcode::If);
    if (!emitBlockType(op, ifOp.getParamTypes(), ifOp.getResultTypes())) {
      ifOp.emitOpError("failed to encode if result type");
      return false;
    }

    // Emit then body
    for (Operation &innerOp : ifOp.getThenBody().front()) {
      if (!emitOperation(&innerOp))
        return false;
    }

    // Emit else body if present
    if (!ifOp.getElseBody().empty()) {
      writer.writeByte(wc::Opcode::Else);
      for (Operation &innerOp : ifOp.getElseBody().front()) {
        if (!emitOperation(&innerOp))
          return false;
      }
    }

    writer.writeByte(wc::Opcode::End);
    return true;
  }

  if (auto brOp = dyn_cast<BrOp>(op)) {
    writer.writeByte(wc::Opcode::Br);
    auto depth = resolveLabelDepth(brOp.getTarget());
    if (!depth) {
      brOp.emitOpError("branch target '")
          << brOp.getTarget() << "' not found in active label stack";
      return false;
    }
    writer.writeULEB128(*depth);
    return true;
  }

  if (auto brIfOp = dyn_cast<BrIfOp>(op)) {
    writer.writeByte(wc::Opcode::BrIf);
    auto depth = resolveLabelDepth(brIfOp.getTarget());
    if (!depth) {
      brIfOp.emitOpError("branch target '")
          << brIfOp.getTarget() << "' not found in active label stack";
      return false;
    }
    writer.writeULEB128(*depth);
    return true;
  }

  if (auto brTableOp = dyn_cast<BrTableOp>(op)) {
    writer.writeByte(wc::Opcode::BrTable);
    ArrayAttr targets = brTableOp.getTargets();
    writer.writeULEB128(targets.size());
    for (Attribute target : targets) {
      auto ref = cast<FlatSymbolRefAttr>(target);
      auto depth = resolveLabelDepth(ref.getValue());
      if (!depth) {
        brTableOp.emitOpError("branch table target '")
            << ref.getValue() << "' not found in active label stack";
        return false;
      }
      writer.writeULEB128(*depth);
    }
    auto defaultDepth = resolveLabelDepth(brTableOp.getDefaultTarget());
    if (!defaultDepth) {
      brTableOp.emitOpError("default branch target '")
          << brTableOp.getDefaultTarget()
          << "' not found in active label stack";
      return false;
    }
    writer.writeULEB128(*defaultDepth);
    return true;
  }

  return false;
}

//===----------------------------------------------------------------------===//
// Call operations
//===----------------------------------------------------------------------===//

bool OpcodeEmitter::emitCallOp(Operation *op) {
  if (auto callOp = dyn_cast<CallOp>(op)) {
    auto funcIdx = indexSpace.tryGetFuncIndex(callOp.getCallee());
    if (!funcIdx) {
      callOp.emitOpError("unresolved function symbol '")
          << callOp.getCallee()
          << "' (no wasmstack.func or wasmstack.import_func)";
      return false;
    }

    writer.writeByte(wc::Opcode::Call);
    if (tracker) {
      auto symIdx = indexSpace.tryGetSymbolIndex(callOp.getCallee());
      if (!symIdx) {
        callOp.emitOpError("missing relocation symbol for callee '")
            << callOp.getCallee() << "'";
        return false;
      }
      tracker->addCodeRelocation(
          static_cast<uint8_t>(wc::RelocType::R_WASM_FUNCTION_INDEX_LEB),
          sectionOffset + writer.offset(), *symIdx);
      writer.writeFixedULEB128(*funcIdx);
    } else {
      writer.writeULEB128(*funcIdx);
    }
    return true;
  }
  if (auto callIndirectOp = dyn_cast<CallIndirectOp>(op)) {
    writer.writeByte(wc::Opcode::CallIndirect);
    // Type index for the signature
    FunctionType funcType = callIndirectOp.getCalleeType();
    IndexSpace::FuncSig sig;
    for (Type t : funcType.getInputs())
      sig.params.push_back(t);
    for (Type t : funcType.getResults())
      sig.results.push_back(t);
    auto typeIdx = indexSpace.tryGetTypeIndex(sig);
    if (!typeIdx) {
      callIndirectOp.emitOpError("callee signature not found in type section");
      return false;
    }
    if (tracker) {
      tracker->addCodeRelocation(
          static_cast<uint8_t>(wc::RelocType::R_WASM_TYPE_INDEX_LEB),
          sectionOffset + writer.offset(), *typeIdx);
      writer.writeFixedULEB128(*typeIdx);
    } else {
      writer.writeULEB128(*typeIdx);
    }
    writer.writeByte(0x00); // table index 0
    return true;
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Stack switching and reference operations
//===----------------------------------------------------------------------===//

bool OpcodeEmitter::emitStackSwitchingOp(Operation *op) {
  if (auto refFuncOp = dyn_cast<RefFuncOp>(op)) {
    auto funcIdx =
        indexSpace.tryGetFuncIndex(refFuncOp.getFuncAttr().getValue());
    if (!funcIdx) {
      refFuncOp.emitOpError("unresolved function symbol '")
          << refFuncOp.getFuncAttr().getValue()
          << "' (no wasmstack.func or wasmstack.import_func)";
      return false;
    }

    writer.writeByte(wc::Opcode::RefFunc);
    if (tracker) {
      auto symIdx =
          indexSpace.tryGetSymbolIndex(refFuncOp.getFuncAttr().getValue());
      if (!symIdx) {
        refFuncOp.emitOpError("missing relocation symbol for function '")
            << refFuncOp.getFuncAttr().getValue() << "'";
        return false;
      }
      tracker->addCodeRelocation(
          static_cast<uint8_t>(wc::RelocType::R_WASM_FUNCTION_INDEX_LEB),
          sectionOffset + writer.offset(), *symIdx);
      writer.writeFixedULEB128(*funcIdx);
    } else {
      writer.writeULEB128(*funcIdx);
    }
    return true;
  }

  if (auto refNullOp = dyn_cast<RefNullOp>(op)) {
    writer.writeByte(wc::Opcode::RefNull);
    if (!writer.writeHeapType(refNullOp.getType(), &indexSpace)) {
      refNullOp.emitOpError(
          "unsupported ref.null heap type for binary encoding: ")
          << refNullOp.getType();
      return false;
    }
    return true;
  }

  if (auto contNewOp = dyn_cast<ContNewOp>(op)) {
    writer.writeByte(wc::Opcode::ContNew);
    auto contIdx =
        indexSpace.tryGetContTypeIndex(contNewOp.getContTypeAttr().getValue());
    if (!contIdx) {
      contNewOp.emitOpError("unknown wasmstack.type.cont symbol ")
          << contNewOp.getContTypeAttr();
      return false;
    }
    writer.writeULEB128(*contIdx);
    return true;
  }

  if (auto contBindOp = dyn_cast<ContBindOp>(op)) {
    writer.writeByte(wc::Opcode::ContBind);
    auto srcContIdx = indexSpace.tryGetContTypeIndex(
        contBindOp.getSrcContTypeAttr().getValue());
    if (!srcContIdx) {
      contBindOp.emitOpError("unknown source wasmstack.type.cont symbol ")
          << contBindOp.getSrcContTypeAttr();
      return false;
    }
    auto dstContIdx = indexSpace.tryGetContTypeIndex(
        contBindOp.getDstContTypeAttr().getValue());
    if (!dstContIdx) {
      contBindOp.emitOpError("unknown destination wasmstack.type.cont symbol ")
          << contBindOp.getDstContTypeAttr();
      return false;
    }
    writer.writeULEB128(*srcContIdx);
    writer.writeULEB128(*dstContIdx);
    return true;
  }

  if (auto suspendOp = dyn_cast<SuspendOp>(op)) {
    writer.writeByte(wc::Opcode::Suspend);
    auto tagIdx = indexSpace.tryGetTagIndex(suspendOp.getTagAttr().getValue());
    if (!tagIdx) {
      suspendOp.emitOpError("unknown wasmstack.tag symbol ")
          << suspendOp.getTagAttr();
      return false;
    }
    writer.writeULEB128(*tagIdx);
    return true;
  }

  auto emitHandlers = [&](Operation *resumeLikeOp, ArrayAttr handlers) -> bool {
    writer.writeULEB128(handlers.size());
    for (Attribute attr : handlers) {
      if (auto onSwitch = dyn_cast<OnSwitchHandlerAttr>(attr)) {
        auto tagIdx = indexSpace.tryGetTagIndex(onSwitch.getTag().getValue());
        if (!tagIdx) {
          resumeLikeOp->emitError("unknown handler tag symbol ")
              << onSwitch.getTag();
          return false;
        }
        writer.writeULEB128(1); // switch handler kind
        writer.writeULEB128(*tagIdx);
        continue;
      }

      auto onLabel = dyn_cast<OnLabelHandlerAttr>(attr);
      if (!onLabel) {
        resumeLikeOp->emitError("handlers must contain #wasmstack.on_label or "
                                "#wasmstack.on_switch attributes");
        return false;
      }

      writer.writeULEB128(0); // ordinary suspension handler
      auto tagIdx = indexSpace.tryGetTagIndex(onLabel.getTag().getValue());
      if (!tagIdx) {
        resumeLikeOp->emitError("unknown handler tag symbol ")
            << onLabel.getTag();
        return false;
      }
      auto labelDepth = resolveLabelDepth(onLabel.getLabel().getValue());
      if (!labelDepth) {
        resumeLikeOp->emitError("handler label '")
            << onLabel.getLabel().getValue()
            << "' not found in active label stack";
        return false;
      }
      writer.writeULEB128(*tagIdx);
      writer.writeULEB128(*labelDepth);
    }
    return true;
  };

  if (auto resumeOp = dyn_cast<ResumeOp>(op)) {
    writer.writeByte(wc::Opcode::Resume);
    auto contIdx =
        indexSpace.tryGetContTypeIndex(resumeOp.getContTypeAttr().getValue());
    if (!contIdx) {
      resumeOp.emitOpError("unknown wasmstack.type.cont symbol ")
          << resumeOp.getContTypeAttr();
      return false;
    }
    writer.writeULEB128(*contIdx);
    return emitHandlers(op, resumeOp.getHandlers());
  }

  if (auto resumeThrowOp = dyn_cast<ResumeThrowOp>(op)) {
    // Current wasmstack.resume_throw IR shape has handler table but no explicit
    // throw-tag immediate; emit the handler-only form.
    writer.writeByte(wc::Opcode::ResumeThrowRef);
    auto contIdx = indexSpace.tryGetContTypeIndex(
        resumeThrowOp.getContTypeAttr().getValue());
    if (!contIdx) {
      resumeThrowOp.emitOpError("unknown wasmstack.type.cont symbol ")
          << resumeThrowOp.getContTypeAttr();
      return false;
    }
    writer.writeULEB128(*contIdx);
    return emitHandlers(op, resumeThrowOp.getHandlers());
  }

  if (auto switchOp = dyn_cast<SwitchOp>(op)) {
    writer.writeByte(wc::Opcode::Switch);
    auto contIdx =
        indexSpace.tryGetContTypeIndex(switchOp.getContTypeAttr().getValue());
    if (!contIdx) {
      switchOp.emitOpError("unknown wasmstack.type.cont symbol ")
          << switchOp.getContTypeAttr();
      return false;
    }
    auto tagIdx = indexSpace.tryGetTagIndex(switchOp.getTagAttr().getValue());
    if (!tagIdx) {
      switchOp.emitOpError("unknown wasmstack.tag symbol ")
          << switchOp.getTagAttr();
      return false;
    }
    writer.writeULEB128(*contIdx);
    writer.writeULEB128(*tagIdx);
    return true;
  }

  return false;
}
