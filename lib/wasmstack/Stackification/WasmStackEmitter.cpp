//===- WasmStackEmitter.cpp - WasmStack code emitter ------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "WasmStackEmitter.h"
#include "FunctionLinkage.h"
#include "LoweringUtils.h"
#include "NumericConversions.h"
#include "WAMI/WAMIOps.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/DebugStringHelper.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/SaveAndRestore.h"

namespace mlir::wasmstack {

namespace {
/// Emits WasmStack operations from stackified WasmSSA/WAMI operations.
class WasmStackEmitter {
public:
  WasmStackEmitter(OpBuilder &builder, const LocalAllocator &allocator,
                   const StackificationPlan &plan)
      : builder(builder), allocator(allocator), plan(plan) {}

  LogicalResult emitFunction(wasmssa::FuncOp srcFunc);

private:
  void emitOperation(Operation *op);

  /// Emits `entry` and every block reached by following terminators.
  void emitBlocksFollowingTerminators(Block &entry);

  /// Emits `terminator` and returns the next block of the linearized path, or
  /// nullptr when the path ends.
  Block *emitTerminatorAndGetNext(Operation *terminator);

  /// Emits the blocks of `src` into a new entry block of `dst`.
  void emitNestedRegion(Region &src, Region &dst);

  /// Block arguments arrive on the stack: local-backed ones are popped into
  /// their local, the others stay on the stack.
  void spillOrKeepIncomingBlockArguments(Block &block);

  /// Pushes `value` unless it is already on the stack, where the operation
  /// being emitted consumes it. Returns false on failure.
  bool emitOperand(Value value);
  bool emitOperands(ValueRange values);

  /// Pushes both operands of binary `op`; a repeated operand is pushed the
  /// second time from its local.
  bool emitBinaryOperands(Operation *op, StringRef repeatedOperandError);

  template <typename LocalAccessOp>
  void emitLocalAccess(Location loc, unsigned localIdx) {
    LocalAccessOp::create(builder, loc, localIdx,
                          allocator.getLocalType(localIdx));
  }

  /// Applies the stackification plan to `result`, which is on top of the
  /// stack: tee-backed results stay there and are mirrored to their local,
  /// local-only results are popped into their local, unused ones are dropped,
  /// all others stay.
  void materializeResult(Location loc, Value result);

  /// WebAssembly pushes multi-value results with the last result on top.
  void materializeResultsTopOfStackFirst(Location loc, ResultRange results);

  void fail(Operation *op, const Twine &message);

  std::string generateLabel(StringRef prefix);
  std::string getLabelForExitLevel(unsigned exitLevel, Operation *contextOp);

  template <typename DstOp, typename SrcOp> void emitBlockLike(SrcOp srcOp);
  void emitIf(wasmssa::IfOp ifOp);

  /// Emits DstOp annotated with `type`, producing the single result of `op`.
  template <typename DstOp> void emitTypedOp(Operation *op, Type type);
  template <typename DstOp> void emitBinaryOp(Operation *op);
  template <typename DstOp> void emitCompareOp(Operation *op);
  template <typename DstOp> void emitUnaryOp(Operation *op);
  template <typename DstOp> void emitTestOp(Operation *op);
  template <typename DstOp> void emitCastOp(Operation *op);

  /// Lowers wasmssa.local_get/local_set/local_tee to DstOp.
  template <typename DstOp> void emitSourceLocalAccess(Operation *op);

  void emitConst(wasmssa::ConstOp constOp);
  template <typename SrcOp> void emitSelect(SrcOp selectOp);
  void emitUnrealizedCast(UnrealizedConversionCastOp castOp);
  void emitIntFloatConversion(Operation *op);
  void emitExtendLowBits(wasmssa::ExtendLowBitsSOp extendOp);
  template <typename Op, typename AccessOp>
  void createMemoryAccess(AccessOp accessOp, Type type, Type memoryType);
  void emitLoad(wami::LoadOp loadOp);
  void emitStore(wami::StoreOp storeOp);
  void emitSymbolAddress(wami::SymbolAddressOp addressOp);
  void emitFuncAddress(wami::FuncAddressOp addressOp);
  void emitStackSave(wami::StackSaveOp saveOp);
  void emitStackRestore(wami::StackRestoreOp restoreOp);
  template <typename DstOp> void emitBulkMemoryOp(Operation *op);
  template <typename DstOp> void emitMemorySizeOp(Operation *op);
  void emitGlobalGet(wasmssa::GlobalGetOp globalGetOp);
  void emitGlobalSet(wasmssa::GlobalSetOp globalSetOp);
  void emitCall(wasmssa::FuncCallOp callOp);
  void emitCallIndirect(wami::CallIndirectOp callOp);
  void emitTry(wami::TryOp tryOp);
  void emitEarlyReturn(wami::ReturnOp returnOp);

  void emitRefFunc(wami::RefFuncOp refFuncOp);
  void emitRefNull(wami::RefNullOp refNullOp);
  void emitContNew(wami::ContNewOp contNewOp);
  void emitContBind(wami::ContBindOp contBindOp);
  void emitSuspend(wami::SuspendOp suspendOp);
  void emitResume(wami::ResumeOp srcOp);
  void emitBarrier(wami::BarrierOp barrierOp);

  /// Pushes the arguments and then the continuation of a resume or bind `op`.
  /// They are read from locals to enforce a deterministic stack order even
  /// when the producers were materialized earlier in a different order.
  bool emitContOperandsFromLocals(Operation *op, Value cont, ValueRange args);

  /// Converts WAMI handler attributes, resolving exit levels to labels.
  /// Returns null on failure.
  ArrayAttr translateHandlers(Operation *op, ArrayAttr srcHandlers);

  OpBuilder &builder;
  const LocalAllocator &allocator;
  const StackificationPlan &plan;

  /// Values currently on the value stack of the region being emitted.
  DenseSet<Value> emittedToStack;

  /// Set by fail(): emission stops and no further error is reported.
  bool hasFailed = false;

  unsigned labelCounter = 0;

  struct Label {
    std::string name;
    bool isLoop;
  };
  /// Labels of the enclosing block/loop/if operations, innermost last.
  SmallVector<Label> labelStack;
};
} // namespace

LogicalResult WasmStackEmitter::emitFunction(wasmssa::FuncOp srcFunc) {
  Location loc = srcFunc.getLoc();
  FunctionType srcType = srcFunc.getFunctionType();
  StringAttr exportName;
  if (srcFunc.getExported())
    exportName = builder.getStringAttr(srcFunc.getSymName());
  FailureOr<FunctionLinkage> linkage = FunctionLinkage::get(srcFunc);
  if (failed(linkage))
    return failure();

  FunctionType dstType = toWasmStackFunctionType(
      builder.getContext(), srcType.getInputs(), srcType.getResults());
  auto dstFunc = FuncOp::create(builder, loc, srcFunc.getName(), dstType,
                                exportName, linkage->isLocal, linkage->isWeak,
                                linkage->isRetained, linkage->initPriority);
  builder.setInsertionPointToStart(&dstFunc.getBody().emplaceBlock());

  for (unsigned localIdx :
       llvm::seq(allocator.getNumParams(), allocator.getNumLocals()))
    LocalOp::create(builder, loc, localIdx, allocator.getLocalType(localIdx));

  // Parameters already live in their locals, so unlike other incoming block
  // arguments they need no local.set.
  emitBlocksFollowingTerminators(srcFunc.getBody().front());
  return failure(hasFailed);
}

void WasmStackEmitter::emitBlocksFollowingTerminators(Block &entry) {
  DenseSet<Block *> visited = {&entry};
  for (Block *block = &entry; block;) {
    for (Operation &op : block->without_terminator()) {
      emitOperation(&op);
      if (hasFailed)
        return;
    }

    block = emitTerminatorAndGetNext(block->getTerminator());
    if (hasFailed || !block || !visited.insert(block).second)
      return;
    spillOrKeepIncomingBlockArguments(*block);
  }
}

void WasmStackEmitter::spillOrKeepIncomingBlockArguments(Block &block) {
  // The last argument is on top of the stack.
  for (BlockArgument arg : llvm::reverse(block.getArguments())) {
    if (std::optional<unsigned> localIdx = allocator.getLocalIndex(arg))
      emitLocalAccess<LocalSetOp>(arg.getLoc(), *localIdx);
    else
      emittedToStack.insert(arg);
  }
}

void WasmStackEmitter::fail(Operation *op, const Twine &message) {
  if (hasFailed)
    return;
  hasFailed = true;
  op->emitError(message);
}

bool WasmStackEmitter::emitOperand(Value value) {
  if (hasFailed)
    return false;
  if (emittedToStack.erase(value))
    return true;
  if (std::optional<unsigned> localIdx = allocator.getLocalIndex(value)) {
    emitLocalAccess<LocalGetOp>(value.getLoc(), *localIdx);
    return true;
  }

  if (Operation *defOp = value.getDefiningOp())
    fail(defOp, "value is neither on stack nor local-backed");
  else
    fail(cast<BlockArgument>(value).getOwner()->getParentOp(),
         "block argument is neither on stack nor local-backed");
  return false;
}

bool WasmStackEmitter::emitOperands(ValueRange values) {
  return llvm::all_of(values, [&](Value value) { return emitOperand(value); });
}

bool WasmStackEmitter::emitBinaryOperands(Operation *op,
                                          StringRef repeatedOperandError) {
  assert(op->getNumOperands() == 2 && op->getNumResults() == 1 &&
         "not a binary op");
  Value lhs = op->getOperand(0);
  Value rhs = op->getOperand(1);
  if (lhs != rhs)
    return emitOperand(lhs) && emitOperand(rhs);

  if (!emitOperand(lhs))
    return false;
  std::optional<unsigned> localIdx = allocator.getLocalIndex(lhs);
  if (!localIdx) {
    fail(op, repeatedOperandError);
    return false;
  }
  LocalGetOp::create(builder, op->getLoc(), *localIdx, lhs.getType());
  return true;
}

void WasmStackEmitter::materializeResult(Location loc, Value result) {
  std::optional<unsigned> localIdx = allocator.getLocalIndex(result);
  if (!localIdx && result.use_empty()) {
    DropOp::create(builder, loc, toWasmStackType(result.getType()));
  } else if (!localIdx) {
    emittedToStack.insert(result);
  } else if (plan.isTee(result)) {
    emitLocalAccess<LocalTeeOp>(loc, *localIdx);
    emittedToStack.insert(result);
  } else {
    emitLocalAccess<LocalSetOp>(loc, *localIdx);
    emittedToStack.erase(result);
  }
}

void WasmStackEmitter::materializeResultsTopOfStackFirst(Location loc,
                                                         ResultRange results) {
  for (Value result : llvm::reverse(results))
    materializeResult(loc, result);
}

template <typename DstOp>
void WasmStackEmitter::emitTypedOp(Operation *op, Type type) {
  DstOp::create(builder, op->getLoc(), TypeAttr::get(type));
  materializeResult(op->getLoc(), op->getResult(0));
}

template <typename DstOp> void WasmStackEmitter::emitBinaryOp(Operation *op) {
  if (emitBinaryOperands(op, "repeated operand requires a local-backed value"))
    emitTypedOp<DstOp>(op, op->getResult(0).getType());
}

template <typename DstOp> void WasmStackEmitter::emitCompareOp(Operation *op) {
  if (emitBinaryOperands(
          op, "repeated compare operand requires a local-backed value"))
    emitTypedOp<DstOp>(op, op->getOperand(0).getType());
}

template <typename DstOp> void WasmStackEmitter::emitUnaryOp(Operation *op) {
  assert(op->getNumOperands() == 1 && op->getNumResults() == 1 &&
         "not a unary op");
  if (emitOperand(op->getOperand(0)))
    emitTypedOp<DstOp>(op, op->getResult(0).getType());
}

template <typename DstOp> void WasmStackEmitter::emitTestOp(Operation *op) {
  assert(op->getNumOperands() == 1 && op->getNumResults() == 1 &&
         "not a unary op");
  if (emitOperand(op->getOperand(0)))
    emitTypedOp<DstOp>(op, op->getOperand(0).getType());
}

template <typename DstOp> void WasmStackEmitter::emitCastOp(Operation *op) {
  assert(op->getNumOperands() == 1 && op->getNumResults() == 1 &&
         "not a unary op");
  Value input = op->getOperand(0);
  Value result = op->getResult(0);
  if (!emitOperand(input))
    return;
  DstOp::create(builder, op->getLoc(), input.getType(), result.getType());
  materializeResult(op->getLoc(), result);
}

template <typename DstOp>
void WasmStackEmitter::emitSourceLocalAccess(Operation *op) {
  Value localRef = op->getOperand(0);
  if (!emitOperands(op->getOperands().drop_front()))
    return;
  std::optional<unsigned> localIdx = allocator.getLocalIndex(localRef);
  if (!localIdx) {
    fail(op, "source " +
                 DstOp::getOperationName().drop_front(
                     WasmStackDialect::getDialectNamespace().size() + 1) +
                 " references a value without allocated local");
    return;
  }
  emitLocalAccess<DstOp>(op->getLoc(), *localIdx);
  materializeResultsTopOfStackFirst(op->getLoc(), op->getResults());
}

void WasmStackEmitter::emitOperation(Operation *op) {
  if (hasFailed)
    return;

  llvm::TypeSwitch<Operation *, void>(op)
      .Case([&](wasmssa::ConstOp constOp) { emitConst(constOp); })
      .Case<wasmssa::AddOp>([&](auto) { emitBinaryOp<AddOp>(op); })
      .Case<wasmssa::SubOp>([&](auto) { emitBinaryOp<SubOp>(op); })
      .Case<wasmssa::MulOp>([&](auto) { emitBinaryOp<MulOp>(op); })
      .Case<wasmssa::DivOp>([&](auto) { emitBinaryOp<FDivOp>(op); })
      .Case<wasmssa::DivSIOp>([&](auto) { emitBinaryOp<DivSOp>(op); })
      .Case<wasmssa::DivUIOp>([&](auto) { emitBinaryOp<DivUOp>(op); })
      .Case<wasmssa::RemSIOp>([&](auto) { emitBinaryOp<RemSOp>(op); })
      .Case<wasmssa::RemUIOp>([&](auto) { emitBinaryOp<RemUOp>(op); })
      .Case<wasmssa::AndOp>([&](auto) { emitBinaryOp<AndOp>(op); })
      .Case<wasmssa::OrOp>([&](auto) { emitBinaryOp<OrOp>(op); })
      .Case<wasmssa::XOrOp>([&](auto) { emitBinaryOp<XorOp>(op); })
      .Case<wasmssa::ShLOp>([&](auto) { emitBinaryOp<ShlOp>(op); })
      .Case<wasmssa::ShRSOp>([&](auto) { emitBinaryOp<ShrSOp>(op); })
      .Case<wasmssa::ShRUOp>([&](auto) { emitBinaryOp<ShrUOp>(op); })
      .Case<wasmssa::RotlOp>([&](auto) { emitBinaryOp<RotlOp>(op); })
      .Case<wasmssa::RotrOp>([&](auto) { emitBinaryOp<RotrOp>(op); })
      .Case<wasmssa::MinOp>([&](auto) { emitBinaryOp<FMinOp>(op); })
      .Case<wasmssa::MaxOp>([&](auto) { emitBinaryOp<FMaxOp>(op); })
      .Case<wasmssa::CopySignOp>([&](auto) { emitBinaryOp<FCopysignOp>(op); })
      .Case<wasmssa::EqOp>([&](auto) { emitCompareOp<EqOp>(op); })
      .Case<wasmssa::NeOp>([&](auto) { emitCompareOp<NeOp>(op); })
      .Case<wasmssa::LtSIOp>([&](auto) { emitCompareOp<LtSOp>(op); })
      .Case<wasmssa::LtUIOp>([&](auto) { emitCompareOp<LtUOp>(op); })
      .Case<wasmssa::LeSIOp>([&](auto) { emitCompareOp<LeSOp>(op); })
      .Case<wasmssa::LeUIOp>([&](auto) { emitCompareOp<LeUOp>(op); })
      .Case<wasmssa::GtSIOp>([&](auto) { emitCompareOp<GtSOp>(op); })
      .Case<wasmssa::GtUIOp>([&](auto) { emitCompareOp<GtUOp>(op); })
      .Case<wasmssa::GeSIOp>([&](auto) { emitCompareOp<GeSOp>(op); })
      .Case<wasmssa::GeUIOp>([&](auto) { emitCompareOp<GeUOp>(op); })
      .Case<wasmssa::LtOp>([&](auto) { emitCompareOp<FLtOp>(op); })
      .Case<wasmssa::LeOp>([&](auto) { emitCompareOp<FLeOp>(op); })
      .Case<wasmssa::GtOp>([&](auto) { emitCompareOp<FGtOp>(op); })
      .Case<wasmssa::GeOp>([&](auto) { emitCompareOp<FGeOp>(op); })
      .Case<wasmssa::EqzOp>([&](auto) { emitTestOp<EqzOp>(op); })
      .Case<wasmssa::ClzOp>([&](auto) { emitUnaryOp<ClzOp>(op); })
      .Case<wasmssa::CtzOp>([&](auto) { emitUnaryOp<CtzOp>(op); })
      .Case<wasmssa::PopCntOp>([&](auto) { emitUnaryOp<PopcntOp>(op); })
      .Case<wasmssa::AbsOp>([&](auto) { emitUnaryOp<FAbsOp>(op); })
      .Case<wasmssa::NegOp>([&](auto) { emitUnaryOp<FNegOp>(op); })
      .Case<wasmssa::SqrtOp>([&](auto) { emitUnaryOp<FSqrtOp>(op); })
      .Case<wasmssa::CeilOp>([&](auto) { emitUnaryOp<FCeilOp>(op); })
      .Case<wasmssa::FloorOp>([&](auto) { emitUnaryOp<FFloorOp>(op); })
      .Case<wasmssa::TruncOp>([&](auto) { emitUnaryOp<FTruncOp>(op); })
      .Case<wasmssa::NearestOp>([&](auto) { emitUnaryOp<FNearestOp>(op); })
      .Case<wasmssa::ConvertSOp, wasmssa::ConvertUOp, wasmssa::TruncSIOp,
            wasmssa::TruncUIOp, wasmssa::TruncSatSIOp, wasmssa::TruncSatUIOp,
            wasmssa::ReinterpretOp, wami::TruncSOp, wami::TruncUOp>(
          [&](auto) { emitIntFloatConversion(op); })
      .Case([&](wasmssa::ExtendLowBitsSOp extendOp) {
        emitExtendLowBits(extendOp);
      })
      .Case<wasmssa::PromoteOp>([&](auto) { emitCastOp<F64PromoteF32Op>(op); })
      .Case<wasmssa::DemoteOp>([&](auto) { emitCastOp<F32DemoteF64Op>(op); })
      .Case<wasmssa::ExtendSI32Op>(
          [&](auto) { emitCastOp<I64ExtendI32SOp>(op); })
      .Case<wasmssa::ExtendUI32Op>(
          [&](auto) { emitCastOp<I64ExtendI32UOp>(op); })
      .Case<wasmssa::WrapOp>([&](auto) { emitCastOp<I32WrapI64Op>(op); })
      // Source local declarations are consumed by LocalAllocator.
      .Case<wasmssa::LocalOp>([](auto) {})
      .Case<wasmssa::LocalGetOp>(
          [&](auto) { emitSourceLocalAccess<LocalGetOp>(op); })
      .Case<wasmssa::LocalSetOp>(
          [&](auto) { emitSourceLocalAccess<LocalSetOp>(op); })
      .Case<wasmssa::LocalTeeOp>(
          [&](auto) { emitSourceLocalAccess<LocalTeeOp>(op); })
      .Case([&](wami::LoadOp loadOp) { emitLoad(loadOp); })
      .Case([&](wami::StoreOp storeOp) { emitStore(storeOp); })
      .Case([&](wami::SymbolAddressOp address) { emitSymbolAddress(address); })
      .Case([&](wami::FuncAddressOp address) { emitFuncAddress(address); })
      .Case([&](wami::StackSaveOp saveOp) { emitStackSave(saveOp); })
      .Case([&](wami::StackRestoreOp restore) { emitStackRestore(restore); })
      .Case<wami::MemoryCopyOp>(
          [&](auto) { emitBulkMemoryOp<MemoryCopyOp>(op); })
      .Case<wami::MemoryFillOp>(
          [&](auto) { emitBulkMemoryOp<MemoryFillOp>(op); })
      .Case<wami::MemorySizeOp>(
          [&](auto) { emitMemorySizeOp<MemorySizeOp>(op); })
      .Case<wami::MemoryGrowOp>(
          [&](auto) { emitMemorySizeOp<MemoryGrowOp>(op); })
      .Case<wami::TrapOp>(
          [&](auto) { UnreachableOp::create(builder, op->getLoc()); })
      .Case([&](wami::ReturnOp returnOp) { emitEarlyReturn(returnOp); })
      .Case<wami::SelectOp, wasmssa::SelectOp>(
          [&](auto selectOp) { emitSelect(selectOp); })
      .Case([&](wami::RefFuncOp refFuncOp) { emitRefFunc(refFuncOp); })
      .Case([&](wami::RefNullOp refNullOp) { emitRefNull(refNullOp); })
      .Case([&](wami::ContNewOp contNewOp) { emitContNew(contNewOp); })
      .Case([&](wami::ContBindOp contBindOp) { emitContBind(contBindOp); })
      .Case([&](wami::SuspendOp suspendOp) { emitSuspend(suspendOp); })
      .Case([&](wami::ResumeOp resumeOp) { emitResume(resumeOp); })
      .Case([&](wami::BarrierOp barrierOp) { emitBarrier(barrierOp); })
      .Case([&](wasmssa::GlobalGetOp getOp) { emitGlobalGet(getOp); })
      .Case([&](wasmssa::GlobalSetOp setOp) { emitGlobalSet(setOp); })
      .Case([&](wasmssa::FuncCallOp callOp) { emitCall(callOp); })
      .Case([&](wami::CallIndirectOp callOp) { emitCallIndirect(callOp); })
      .Case([&](wami::TryOp tryOp) { emitTry(tryOp); })
      .Case([&](UnrealizedConversionCastOp castOp) {
        emitUnrealizedCast(castOp);
      })
      .Default([&](Operation *) {
        fail(op, "unhandled operation in stackification emitter");
      });
}

void WasmStackEmitter::emitConst(wasmssa::ConstOp constOp) {
  Location loc = constOp.getLoc();
  if (failed(emitWasmStackConst(builder, loc, constOp.getValueAttr()))) {
    fail(constOp, "unsupported wasmssa.const type");
    return;
  }
  materializeResult(loc, constOp.getResult());
}

template <typename SrcOp> void WasmStackEmitter::emitSelect(SrcOp selectOp) {
  Location loc = selectOp.getLoc();
  // select pops the condition, then the false value, then the true value.
  if (!emitOperand(selectOp.getTrueValue()) ||
      !emitOperand(selectOp.getFalseValue()) ||
      !emitOperand(selectOp.getCondition()))
    return;
  SelectOp::create(builder, loc,
                   TypeAttr::get(toWasmStackType(selectOp.getType())));
  materializeResult(loc, selectOp.getResult());
}

// Canonicalized away in ideal pipelines, but supported so that stackification
// remains robust when cast reconciliation is incomplete.
void WasmStackEmitter::emitUnrealizedCast(UnrealizedConversionCastOp castOp) {
  if (castOp.getNumOperands() != 1 || castOp.getNumResults() != 1) {
    fail(castOp, "unsupported unrealized_conversion_cast arity");
    return;
  }

  Location loc = castOp.getLoc();
  Value src = castOp.getOperand(0);
  Value dst = castOp.getResult(0);
  if (toWasmStackType(src.getType()) != toWasmStackType(dst.getType())) {
    fail(castOp, "unsupported unrealized_conversion_cast between types with "
                 "different WebAssembly representations");
    return;
  }

  if (!emitOperand(src))
    return;
  materializeResult(loc, dst);
}

static ArrayAttr toWasmStackTypeAttrs(OpBuilder &builder, ValueRange values) {
  return builder.getArrayAttr(
      llvm::map_to_vector(values, [](Value value) -> Attribute {
        return TypeAttr::get(toWasmStackType(value.getType()));
      }));
}

std::string WasmStackEmitter::generateLabel(StringRef prefix) {
  return (prefix + "_" + Twine(labelCounter++)).str();
}

std::string WasmStackEmitter::getLabelForExitLevel(unsigned exitLevel,
                                                   Operation *contextOp) {
  if (exitLevel >= labelStack.size()) {
    fail(contextOp, "exit level exceeds label stack depth");
    return {};
  }
  return labelStack[labelStack.size() - 1 - exitLevel].name;
}

void WasmStackEmitter::emitNestedRegion(Region &src, Region &dst) {
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(&dst.emplaceBlock());
  // A WebAssembly region has a value stack of its own: values of the outer
  // stack are only reachable through locals or rematerialization.
  llvm::SaveAndRestore outerStack(emittedToStack, DenseSet<Value>());
  if (src.empty())
    return;
  spillOrKeepIncomingBlockArguments(src.front());
  emitBlocksFollowingTerminators(src.front());
}

template <typename DstOp, typename SrcOp>
void WasmStackEmitter::emitBlockLike(SrcOp srcOp) {
  if (!emitOperands(srcOp.getInputs()))
    return;

  bool isLoop = std::is_same_v<DstOp, LoopOp>;
  std::string label = generateLabel(isLoop ? "loop" : "block");
  auto dstOp = DstOp::create(
      builder, srcOp.getLoc(), builder.getStringAttr(label),
      toWasmStackTypeAttrs(builder, srcOp.getInputs()),
      toWasmStackTypeAttrs(builder, srcOp.getTarget()->getArguments()));

  labelStack.push_back({label, isLoop});
  emitNestedRegion(srcOp.getBody(), dstOp.getBody());
  labelStack.pop_back();
}

void WasmStackEmitter::emitIf(wasmssa::IfOp ifOp) {
  // The condition is popped before the if's parameters.
  if (!emitOperands(ifOp.getInputs()) || !emitOperand(ifOp.getCondition()))
    return;

  ArrayAttr paramTypes = toWasmStackTypeAttrs(builder, ifOp.getInputs());
  ArrayAttr resultTypes =
      toWasmStackTypeAttrs(builder, ifOp.getTarget()->getArguments());
  std::string label = generateLabel("if");
  auto wasmIf =
      IfOp::create(builder, ifOp.getLoc(), builder.getStringAttr(label),
                   paramTypes, resultTypes);

  // An if is a branch target like block and loop, so exit levels inside its
  // regions count it.
  labelStack.push_back({label, /*isLoop=*/false});
  emitNestedRegion(ifOp.getIf(), wasmIf.getThenBody());
  if (!hasFailed && !ifOp.getElse().empty())
    emitNestedRegion(ifOp.getElse(), wasmIf.getElseBody());
  labelStack.pop_back();
}

Block *WasmStackEmitter::emitTerminatorAndGetNext(Operation *terminator) {
  Location loc = terminator->getLoc();

  if (auto loopOp = dyn_cast<wasmssa::LoopOp>(terminator)) {
    emitBlockLike<LoopOp>(loopOp);
    return loopOp.getTarget();
  }

  if (auto blockOp = dyn_cast<wasmssa::BlockOp>(terminator)) {
    emitBlockLike<BlockOp>(blockOp);
    return blockOp.getTarget();
  }

  if (auto ifOp = dyn_cast<wasmssa::IfOp>(terminator)) {
    emitIf(ifOp);
    return ifOp.getTarget();
  }

  if (auto branchIfOp = dyn_cast<wasmssa::BranchIfOp>(terminator)) {
    // br_if pops the condition; the branch arguments below it stay on the
    // stack when the branch is not taken.
    if (!emitOperands(branchIfOp.getInputs()) ||
        !emitOperand(branchIfOp.getCondition()))
      return nullptr;
    std::string label =
        getLabelForExitLevel(branchIfOp.getExitLevel(), terminator);
    if (hasFailed)
      return nullptr;
    BrIfOp::create(builder, loc, builder.getAttr<FlatSymbolRefAttr>(label));
    return branchIfOp.getElseSuccessor();
  }

  if (auto yieldOp = dyn_cast<wami::TryYieldOp>(terminator)) {
    emitOperands(yieldOp.getValues());
    return nullptr;
  }

  if (auto blockReturnOp = dyn_cast<wasmssa::BlockReturnOp>(terminator)) {
    if (!emitOperands(blockReturnOp.getInputs()))
      return nullptr;
    // The end of a loop body starts the next iteration; block and if bodies
    // fall through to their end.
    if (!labelStack.empty() && labelStack.back().isLoop)
      BrOp::create(builder, loc,
                   builder.getAttr<FlatSymbolRefAttr>(labelStack.back().name));
    return nullptr;
  }

  if (auto returnOp = dyn_cast<wasmssa::ReturnOp>(terminator)) {
    if (emitOperands(returnOp.getOperands()))
      ReturnOp::create(builder, loc);
    return nullptr;
  }

  if (isa<ub::UnreachableOp>(terminator)) {
    UnreachableOp::create(builder, loc);
    return nullptr;
  }

  fail(terminator, "unhandled terminator in stackification emitter");
  return nullptr;
}

void WasmStackEmitter::emitIntFloatConversion(Operation *op) {
  Value input = op->getOperand(0);
  Value result = op->getResult(0);
  if (!emitOperand(input))
    return;
  if (failed(emitIntFloatInstruction(builder, op)))
    return fail(op, "unsupported conversion from " +
                        debugString(input.getType()) + " to " +
                        debugString(result.getType()));
  materializeResult(op->getLoc(), result);
}

void WasmStackEmitter::emitExtendLowBits(wasmssa::ExtendLowBitsSOp extendOp) {
  Location loc = extendOp.getLoc();
  Value result = extendOp.getResult();
  if (!emitOperand(extendOp.getInput()))
    return;
  if (failed(emitSignExtendInstruction(
          builder, loc, result.getType(),
          extendOp.getBitsToTake().getValue().getZExtValue())))
    return fail(extendOp, "unsupported sign extension width");
  materializeResult(loc, result);
}

template <typename Op, typename AccessOp>
void WasmStackEmitter::createMemoryAccess(AccessOp accessOp, Type type,
                                          Type memoryType) {
  // WebAssembly rejects alignment hints above the natural alignment.
  uint64_t naturalAlignment = memoryType.getIntOrFloatBitWidth() / 8;
  uint64_t alignment = std::min(
      accessOp.getAlignment().value_or(naturalAlignment), naturalAlignment);
  Op::create(builder, accessOp.getLoc(),
             /*offset=*/builder.getI32IntegerAttr(0),
             builder.getI32IntegerAttr(alignment), TypeAttr::get(type));
}

void WasmStackEmitter::emitLoad(wami::LoadOp loadOp) {
  Value result = loadOp.getResult();
  Type type = result.getType();
  Type memoryType = loadOp.getMemoryType().value_or(type);
  bool isSigned = loadOp.getSignExtend();

  if (!emitOperand(loadOp.getAddress()))
    return;

  if (memoryType.isInteger(8) && isSigned)
    createMemoryAccess<I32Load8SOp>(loadOp, type, memoryType);
  else if (memoryType.isInteger(8))
    createMemoryAccess<I32Load8UOp>(loadOp, type, memoryType);
  else if (memoryType.isInteger(16) && isSigned)
    createMemoryAccess<I32Load16SOp>(loadOp, type, memoryType);
  else if (memoryType.isInteger(16))
    createMemoryAccess<I32Load16UOp>(loadOp, type, memoryType);
  else if (type.isInteger(32))
    createMemoryAccess<I32LoadOp>(loadOp, type, memoryType);
  else if (type.isInteger(64))
    createMemoryAccess<I64LoadOp>(loadOp, type, memoryType);
  else if (type.isF32())
    createMemoryAccess<F32LoadOp>(loadOp, type, memoryType);
  else
    createMemoryAccess<F64LoadOp>(loadOp, type, memoryType);
  materializeResult(loadOp.getLoc(), result);
}

void WasmStackEmitter::emitStore(wami::StoreOp storeOp) {
  Value value = storeOp.getValue();
  Type type = value.getType();
  Type memoryType = storeOp.getMemoryType().value_or(type);

  if (!emitOperand(storeOp.getAddress()) || !emitOperand(value))
    return;

  if (memoryType.isInteger(8))
    createMemoryAccess<I32Store8Op>(storeOp, type, memoryType);
  else if (memoryType.isInteger(16))
    createMemoryAccess<I32Store16Op>(storeOp, type, memoryType);
  else if (type.isInteger(32))
    createMemoryAccess<I32StoreOp>(storeOp, type, memoryType);
  else if (type.isInteger(64))
    createMemoryAccess<I64StoreOp>(storeOp, type, memoryType);
  else if (type.isF32())
    createMemoryAccess<F32StoreOp>(storeOp, type, memoryType);
  else
    createMemoryAccess<F64StoreOp>(storeOp, type, memoryType);
}

void WasmStackEmitter::emitSymbolAddress(wami::SymbolAddressOp addressOp) {
  Location loc = addressOp.getLoc();
  DataAddressOp::create(builder, loc, addressOp.getSymbolAttr(),
                        builder.getI32IntegerAttr(
                            static_cast<int32_t>(addressOp.getSignedAddend())));
  materializeResult(loc, addressOp.getResult());
}

void WasmStackEmitter::emitFuncAddress(wami::FuncAddressOp addressOp) {
  Location loc = addressOp.getLoc();
  TableIndexOp::create(builder, loc, addressOp.getFunctionAttr());
  materializeResult(loc, addressOp.getResult());
}

void WasmStackEmitter::emitStackSave(wami::StackSaveOp saveOp) {
  Location loc = saveOp.getLoc();
  GlobalGetOp::create(
      builder, loc,
      builder.getAttr<FlatSymbolRefAttr>(runtime::stackPointerSymbol),
      TypeAttr::get(builder.getI32Type()));
  materializeResult(loc, saveOp.getResult());
}

void WasmStackEmitter::emitStackRestore(wami::StackRestoreOp restoreOp) {
  if (!emitOperand(restoreOp.getStackPointer()))
    return;
  GlobalSetOp::create(
      builder, restoreOp.getLoc(),
      builder.getAttr<FlatSymbolRefAttr>(runtime::stackPointerSymbol),
      TypeAttr::get(builder.getI32Type()));
}

template <typename DstOp>
void WasmStackEmitter::emitBulkMemoryOp(Operation *op) {
  if (emitOperands(op->getOperands()))
    DstOp::create(builder, op->getLoc());
}

template <typename DstOp>
void WasmStackEmitter::emitMemorySizeOp(Operation *op) {
  if (!emitOperands(op->getOperands()))
    return;
  DstOp::create(builder, op->getLoc());
  materializeResult(op->getLoc(), op->getResult(0));
}

void WasmStackEmitter::emitGlobalGet(wasmssa::GlobalGetOp globalGetOp) {
  Location loc = globalGetOp.getLoc();
  Value result = globalGetOp.getResult();
  GlobalGetOp::create(builder, loc, globalGetOp.getGlobalAttr(),
                      TypeAttr::get(toWasmStackType(result.getType())));
  materializeResult(loc, result);
}

void WasmStackEmitter::emitGlobalSet(wasmssa::GlobalSetOp globalSetOp) {
  Value value = globalSetOp.getValue();
  if (!emitOperand(value))
    return;
  GlobalSetOp::create(builder, globalSetOp.getLoc(),
                      globalSetOp.getGlobalAttr(),
                      TypeAttr::get(toWasmStackType(value.getType())));
}

void WasmStackEmitter::emitCall(wasmssa::FuncCallOp callOp) {
  Location loc = callOp.getLoc();
  if (!emitOperands(callOp.getOperands()))
    return;
  FunctionType funcType = toWasmStackFunctionType(
      builder.getContext(), callOp.getOperands().getTypes(),
      callOp.getResults().getTypes());
  CallOp::create(builder, loc, callOp.getCalleeAttr(), TypeAttr::get(funcType));
  materializeResultsTopOfStackFirst(loc, callOp->getResults());
}

void WasmStackEmitter::emitCallIndirect(wami::CallIndirectOp callOp) {
  Location loc = callOp.getLoc();
  // The callee is the first SSA operand but the first value WebAssembly pops.
  if (!emitOperands(callOp.getArgs()) || !emitOperand(callOp.getCallee()))
    return;
  CallIndirectOp::create(
      builder, loc,
      builder.getAttr<FlatSymbolRefAttr>(runtime::indirectFunctionTableSymbol),
      TypeAttr::get(callOp.getCalleeType()));
  materializeResultsTopOfStackFirst(loc, callOp->getResults());
}

void WasmStackEmitter::emitTry(wami::TryOp tryOp) {
  Location loc = tryOp.getLoc();
  auto wasmTry = TryOp::create(
      builder, loc, builder.getStringAttr(generateLabel("try")),
      builder.getTypeArrayAttr(llvm::to_vector(tryOp.getResultTypes())),
      tryOp.getTagAttr());

  // wami.try is not a level that WasmSSA branches can name, so it has no entry
  // on the label stack.
  emitNestedRegion(tryOp.getBody(), wasmTry.getBody());
  if (!hasFailed)
    emitNestedRegion(tryOp.getHandler(), wasmTry.getHandler());
  if (!hasFailed)
    materializeResultsTopOfStackFirst(loc, tryOp->getResults());
}

void WasmStackEmitter::emitEarlyReturn(wami::ReturnOp returnOp) {
  if (emitOperands(returnOp.getResults()))
    ReturnOp::create(builder, returnOp.getLoc());
}

void WasmStackEmitter::emitRefFunc(wami::RefFuncOp refFuncOp) {
  Location loc = refFuncOp.getLoc();
  RefFuncOp::create(builder, loc, refFuncOp.getFuncAttr());
  materializeResult(loc, refFuncOp.getResult());
}

void WasmStackEmitter::emitRefNull(wami::RefNullOp refNullOp) {
  Location loc = refNullOp.getLoc();
  RefNullOp::create(
      builder, loc,
      TypeAttr::get(toWasmStackType(refNullOp.getResult().getType())));
  materializeResult(loc, refNullOp.getResult());
}

void WasmStackEmitter::emitContNew(wami::ContNewOp contNewOp) {
  Location loc = contNewOp.getLoc();
  if (!emitOperand(contNewOp.getFunc()))
    return;
  ContNewOp::create(builder, loc, contNewOp.getContTypeAttr());
  materializeResult(loc, contNewOp.getResult());
}

void WasmStackEmitter::emitContBind(wami::ContBindOp contBindOp) {
  Location loc = contBindOp.getLoc();
  if (!emitContOperandsFromLocals(contBindOp, contBindOp.getCont(),
                                  contBindOp.getBoundArgs()))
    return;
  ContBindOp::create(builder, loc, contBindOp.getSrcContTypeAttr(),
                     contBindOp.getDstContTypeAttr());
  materializeResult(loc, contBindOp.getResult());
}

void WasmStackEmitter::emitSuspend(wami::SuspendOp suspendOp) {
  Location loc = suspendOp.getLoc();
  if (!emitOperands(suspendOp.getPayload()))
    return;
  SuspendOp::create(builder, loc, suspendOp.getTagAttr());
  materializeResultsTopOfStackFirst(loc, suspendOp->getResults());
}

bool WasmStackEmitter::emitContOperandsFromLocals(Operation *op, Value cont,
                                                  ValueRange args) {
  auto emitFromLocal = [&](Value value, const char *role) {
    std::optional<unsigned> localIdx = allocator.getLocalIndex(value);
    if (!localIdx) {
      fail(op, op->getName().stripDialect() + role +
                   " must be local-backed during emission");
      return false;
    }
    emitLocalAccess<LocalGetOp>(value.getLoc(), *localIdx);
    return true;
  };
  return llvm::all_of(
             args,
             [&](Value arg) { return emitFromLocal(arg, " arguments"); }) &&
         emitFromLocal(cont, " continuation");
}

ArrayAttr WasmStackEmitter::translateHandlers(Operation *op,
                                              ArrayAttr srcHandlers) {
  MLIRContext *ctx = builder.getContext();
  SmallVector<Attribute> handlers;
  for (Attribute attr : srcHandlers) {
    if (auto onSwitch = dyn_cast<wami::OnSwitchHandlerAttr>(attr)) {
      handlers.push_back(OnSwitchHandlerAttr::get(ctx, onSwitch.getTag()));
      continue;
    }
    auto onLabel = dyn_cast<wami::OnLabelHandlerAttr>(attr);
    if (!onLabel) {
      fail(
          op,
          "handlers must contain #wami.on_label or #wami.on_switch attributes");
      return {};
    }
    if (onLabel.getLevel() < 0) {
      fail(op, "on_label level must be non-negative");
      return {};
    }
    std::string label = getLabelForExitLevel(onLabel.getLevel(), op);
    if (hasFailed)
      return {};
    handlers.push_back(OnLabelHandlerAttr::get(
        ctx, onLabel.getTag(), FlatSymbolRefAttr::get(ctx, label)));
  }
  return builder.getArrayAttr(handlers);
}

void WasmStackEmitter::emitResume(wami::ResumeOp srcOp) {
  Location loc = srcOp.getLoc();
  if (!emitContOperandsFromLocals(srcOp, srcOp.getCont(), srcOp.getArgs()))
    return;
  ArrayAttr handlers = translateHandlers(srcOp, srcOp.getHandlers());
  if (!handlers)
    return;
  ResumeOp::create(builder, loc, srcOp.getContTypeAttr(), handlers);
  materializeResultsTopOfStackFirst(loc, srcOp->getResults());
}

void WasmStackEmitter::emitBarrier(wami::BarrierOp barrierOp) {
  Location loc = barrierOp.getLoc();
  Block &entry = barrierOp.getBody().front();
  for (Operation &op : entry.without_terminator()) {
    emitOperation(&op);
    if (hasFailed)
      return;
  }

  auto yieldOp = cast<wami::BarrierYieldOp>(entry.getTerminator());
  if (!emitOperands(yieldOp.getValues()))
    return;
  FunctionType barrierType = toWasmStackFunctionType(
      builder.getContext(), yieldOp.getValues().getTypes(),
      barrierOp.getResultTypes());
  BarrierOp::create(builder, loc, TypeAttr::get(barrierType));
  materializeResultsTopOfStackFirst(loc, barrierOp->getResults());
}

LogicalResult emitWasmStackFunction(OpBuilder &builder,
                                    const LocalAllocator &allocator,
                                    const StackificationPlan &plan,
                                    wasmssa::FuncOp srcFunc) {
  return WasmStackEmitter(builder, allocator, plan).emitFunction(srcFunc);
}

} // namespace mlir::wasmstack
