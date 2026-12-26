//===- CoroVerifyIntrinsics.cpp - Coro intrinsic ABI verifier -------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Coro/CoroPasses.h"
#include "CoroIntrinsics.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"

namespace mlir::coro {

#define GEN_PASS_DEF_COROVERIFYINTRINSICS
#include "Coro/CoroPasses.h.inc"

namespace {
struct KindUsage {
  SmallVector<Type> spawnArgTypes;
  SmallVector<Type> resumeArgTypes;
  SmallVector<Type> resumePayloadTypes;
};
} // namespace

/// Applies `verify` to every func.call under `root` and stops at the first
/// failure.
static LogicalResult
verifyEachCall(Operation *root,
               function_ref<LogicalResult(func::CallOp)> verify) {
  WalkResult result = root->walk([&](func::CallOp callOp) {
    return failed(verify(callOp)) ? WalkResult::interrupt()
                                  : WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

static LogicalResult verifySpawnCall(func::CallOp callOp, StringRef kind,
                                     KindUsage &usage) {
  if (callOp.getNumResults() != 1 ||
      !callOp.getResult(0).getType().isInteger(64))
    return callOp.emitError("coro.spawn.* must return a single i64 handle");
  if (!usage.spawnArgTypes.empty() &&
      !llvm::equal(callOp.getOperandTypes(), usage.spawnArgTypes))
    return callOp.emitError(
               "inconsistent coro.spawn.* argument types for kind '")
           << kind << "'";
  usage.spawnArgTypes.assign(callOp.getOperandTypes().begin(),
                             callOp.getOperandTypes().end());
  return success();
}

static LogicalResult verifyResumeCall(func::CallOp callOp, StringRef kind,
                                      KindUsage &usage) {
  if (callOp.getNumOperands() < 1)
    return callOp.emitError("coro.resume.* requires a leading handle operand");
  if (!callOp.getOperand(0).getType().isInteger(64))
    return callOp.emitError("coro.resume.* handle operand must be i64");
  if (callOp.getNumResults() < 2)
    return callOp.emitError(
        "coro.resume.* must return (i64, i1, payload...) tuple");
  if (!callOp.getResult(0).getType().isInteger(64))
    return callOp.emitError("coro.resume.* first result must be i64 handle");
  if (!callOp.getResult(1).getType().isInteger(1))
    return callOp.emitError("coro.resume.* second result must be i1 done flag");

  auto resumeArgTypes = llvm::drop_begin(callOp.getOperandTypes());
  auto resumePayloadTypes = llvm::drop_begin(callOp.getResultTypes(), 2);
  if (!usage.resumeArgTypes.empty() &&
      !llvm::equal(resumeArgTypes, usage.resumeArgTypes))
    return callOp.emitError(
               "inconsistent coro.resume.* argument types for kind '")
           << kind << "'";
  if (!usage.resumePayloadTypes.empty() &&
      !llvm::equal(resumePayloadTypes, usage.resumePayloadTypes))
    return callOp.emitError(
               "inconsistent coro.resume.* result types for kind '")
           << kind << "'";
  usage.resumeArgTypes.assign(resumeArgTypes.begin(), resumeArgTypes.end());
  usage.resumePayloadTypes.assign(resumePayloadTypes.begin(),
                                  resumePayloadTypes.end());
  return success();
}

static LogicalResult verifyIntrinsicCall(func::CallOp callOp,
                                         llvm::StringMap<KindUsage> &usages) {
  auto intrinsic = getCalledCoroIntrinsic(callOp);
  if (!intrinsic)
    return success();

  switch (intrinsic->op) {
  case CoroIntrinsicOp::Spawn:
    return verifySpawnCall(callOp, intrinsic->kind, usages[intrinsic->kind]);
  case CoroIntrinsicOp::Resume:
    return verifyResumeCall(callOp, intrinsic->kind, usages[intrinsic->kind]);
  case CoroIntrinsicOp::Yield:
    return success();
  case CoroIntrinsicOp::IsDone:
    if (callOp.getNumOperands() != 1 ||
        !callOp.getOperand(0).getType().isInteger(64) ||
        callOp.getNumResults() != 1 ||
        !callOp.getResult(0).getType().isInteger(1))
      return callOp.emitError("coro.is_done.* must have type (i64) -> i1");
    return success();
  case CoroIntrinsicOp::Cancel:
    if (callOp.getNumOperands() != 1 ||
        !callOp.getOperand(0).getType().isInteger(64) ||
        callOp.getNumResults() != 0)
      return callOp.emitError("coro.cancel.* must have type (i64) -> ()");
    return success();
  }
  llvm_unreachable("unknown coro intrinsic");
}

static LogicalResult verifyImplSignature(ModuleOp module, func::FuncOp implFunc,
                                         StringRef kind,
                                         const KindUsage &usage) {
  FunctionType implType = implFunc.getFunctionType();
  if (!usage.resumePayloadTypes.empty() &&
      !llvm::equal(implType.getResults(), usage.resumePayloadTypes))
    return module.emitError("coroutine implementation @")
           << implFunc.getSymName() << " result types do not match coro.resume."
           << kind;

  if (usage.spawnArgTypes.empty() && usage.resumeArgTypes.empty())
    return success();
  if (!llvm::equal(
          implType.getInputs(),
          llvm::concat<const Type>(usage.spawnArgTypes, usage.resumeArgTypes)))
    return module.emitError("coroutine implementation @")
           << implFunc.getSymName()
           << " input types must equal spawn args + resume args for kind '"
           << kind << "'";
  return success();
}

static LogicalResult verifyYieldsInImpl(func::FuncOp implFunc, StringRef kind,
                                        const KindUsage &usage) {
  return verifyEachCall(implFunc, [&](func::CallOp callOp) -> LogicalResult {
    auto intrinsic = getCalledCoroIntrinsic(callOp);
    if (!intrinsic || intrinsic->op != CoroIntrinsicOp::Yield)
      return success();
    if (intrinsic->kind != kind)
      return callOp.emitError("coro.yield.* inside @")
             << implFunc.getSymName() << " must use suffix '" << kind << "'";
    if (!llvm::equal(callOp.getOperandTypes(), usage.resumePayloadTypes))
      return callOp.emitError("coro.yield.")
             << kind
             << " operand types must match coro.resume payload types for kind "
                "'"
             << kind << "'";
    if (!llvm::equal(callOp.getResultTypes(), usage.resumeArgTypes))
      return callOp.emitError("coro.yield.")
             << kind
             << " result types must match coro.resume argument types for kind "
                "'"
             << kind << "'";
    return success();
  });
}

namespace {
class CoroVerifyIntrinsics
    : public impl::CoroVerifyIntrinsicsBase<CoroVerifyIntrinsics> {
public:
  using impl::CoroVerifyIntrinsicsBase<
      CoroVerifyIntrinsics>::CoroVerifyIntrinsicsBase;

  void runOnOperation() final {
    ModuleOp module = getOperation();

    llvm::StringMap<func::FuncOp> implFuncs;
    for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
      if (isCoroIntrinsicSymbol(funcOp.getSymName()) &&
          !funcOp.isDeclaration()) {
        funcOp.emitError("coro intrinsic symbol must be declaration-only");
        return signalPassFailure();
      }
      if (auto kind = getCoroImplKind(funcOp.getSymName()))
        implFuncs[*kind] = funcOp;
    }

    llvm::StringMap<KindUsage> usages;
    if (failed(verifyEachCall(module, [&](func::CallOp callOp) {
          return verifyIntrinsicCall(callOp, usages);
        })))
      return signalPassFailure();

    for (auto &[kind, usage] : usages) {
      auto implIt = implFuncs.find(kind);
      if (implIt == implFuncs.end()) {
        module.emitError("missing coroutine implementation symbol @")
            << buildImplSymbolForKind(kind) << " for kind '" << kind << "'";
        return signalPassFailure();
      }
      if (failed(verifyImplSignature(module, implIt->second, kind, usage)))
        return signalPassFailure();
    }

    for (auto &[kind, implFunc] : implFuncs) {
      auto usageIt = usages.find(kind);
      if (usageIt != usages.end() &&
          failed(verifyYieldsInImpl(implFunc, kind, usageIt->second)))
        return signalPassFailure();
    }
  }
};
} // namespace

} // namespace mlir::coro
