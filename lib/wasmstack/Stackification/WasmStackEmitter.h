//===- WasmStackEmitter.h - WasmStack code emitter --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the WasmStackEmitter class which emits WasmStack
// operations from stackified WasmSSA/WAMI operations.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WASMSTACK_STACKIFICATION_WASMSTACKEMITTER_H
#define LIB_WASMSTACK_STACKIFICATION_WASMSTACKEMITTER_H

#include "LocalAllocator.h"
#include "StackificationPlan.h"
#include "WAMI/WAMIOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/Builders.h"
#include "wasmstack/WasmStackOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::wasmstack {

/// Emits WasmStack operations from stackified WasmSSA/WAMI operations.
class WasmStackEmitter {
  OpBuilder &builder;
  const LocalAllocator &allocator;
  const StackificationPlan &plan;

  /// Values currently on the value stack of the region being emitted.
  DenseSet<Value> emittedToStack;

  /// Set by fail(): emission stops and no further error is reported.
  bool failed = false;

  unsigned labelCounter = 0;

  struct Label {
    std::string name;
    bool isLoop;
  };
  /// Labels of the enclosing block/loop/if operations, innermost last.
  SmallVector<Label> labelStack;

public:
  WasmStackEmitter(OpBuilder &builder, const LocalAllocator &allocator,
                   const StackificationPlan &plan)
      : builder(builder), allocator(allocator), plan(plan) {}

  LogicalResult emitFunction(wasmssa::FuncOp srcFunc);

private:
  void emitOperation(Operation *op);

  /// Emits `op` and drops its stack-resident results when none of them is
  /// used.
  void emitOperationAndDropUnused(Operation *op);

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
  /// local-only results are popped into their local, all others stay.
  void materializeResult(Location loc, Value result);

  /// WebAssembly pushes multi-value results with the last result on top.
  void materializeResultsTopOfStackFirst(Location loc, ResultRange results);

  void fail(Operation *op, const Twine &message);

  std::string generateLabel(StringRef prefix);
  std::string getLabelForExitLevel(unsigned exitLevel, Operation *contextOp);

  template <typename DstOp, typename SrcOp>
  void emitBlockLike(SrcOp srcOp, StringRef labelPrefix, bool isLoop);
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
  void emitSelect(wami::SelectOp selectOp);
  void emitUnrealizedCast(UnrealizedConversionCastOp castOp);
  void emitConvertOp(Operation *srcOp, bool isSigned);
  void emitTruncOp(Operation *srcOp, bool isSigned);
  template <typename SignedOp, typename UnsignedOp>
  void createSignedOrUnsigned(Location loc, bool isSigned, Type inputType,
                              Type resultType);
  template <typename Op>
  void createMemoryAccess(Location loc, Type type, unsigned alignment);
  void emitLoad(wami::LoadOp loadOp);
  void emitStore(wami::StoreOp storeOp);
  void emitGlobalGet(wasmssa::GlobalGetOp globalGetOp);
  void emitGlobalSet(wasmssa::GlobalSetOp globalSetOp);
  void emitCall(wasmssa::FuncCallOp callOp);

  void emitRefFunc(wami::RefFuncOp refFuncOp);
  void emitRefNull(wami::RefNullOp refNullOp);
  void emitContNew(wami::ContNewOp contNewOp);
  void emitContBind(wami::ContBindOp contBindOp);
  void emitSuspend(wami::SuspendOp suspendOp);
  void emitResume(wami::ResumeOp resumeOp);
  void emitResumeThrow(wami::ResumeThrowOp resumeThrowOp);
  void emitBarrier(wami::BarrierOp barrierOp);

  /// Pushes the arguments and then the continuation of a resume-like `op`.
  /// They are read from locals to enforce a deterministic stack order even
  /// when the producers were materialized earlier in a different order.
  bool emitResumeOperandsFromLocals(Operation *op, Value cont, ValueRange args);

  /// Converts WAMI handler attributes, resolving exit levels to labels.
  /// Returns null on failure.
  ArrayAttr translateHandlers(Operation *op, ArrayAttr srcHandlers);
};

} // namespace mlir::wasmstack

#endif // LIB_WASMSTACK_STACKIFICATION_WASMSTACKEMITTER_H
