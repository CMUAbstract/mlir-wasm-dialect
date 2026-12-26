//===- CoroToLLVM.cpp - Coro intrinsics to LLVM coroutines ----------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Coro/CoroPasses.h"
#include "CoroIntrinsics.h"
#include "CoroLLVMRuntime.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"

#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"

namespace mlir::coro {

#define GEN_PASS_DEF_COROTOLLVM
#include "Coro/CoroPasses.h.inc"

static LogicalResult
decodeResumeSignature(LLVM::LLVMFuncOp resumeDecl,
                      SmallVectorImpl<Type> &resumeArgTypes,
                      SmallVectorImpl<Type> &payloadTypes) {
  LLVM::LLVMFunctionType ty = resumeDecl.getFunctionType();
  ArrayRef<Type> params = ty.getParams();
  if (params.empty() || !params.front().isInteger(64))
    return resumeDecl.emitError(
        "coro.resume.* must have leading i64 handle parameter");
  resumeArgTypes.assign(params.begin() + 1, params.end());

  auto retStruct = dyn_cast<LLVM::LLVMStructType>(ty.getReturnType());
  if (!retStruct || retStruct.getBody().size() < 2)
    return resumeDecl.emitError(
        "coro.resume.* must return LLVM struct (i64, i1, payload...)");

  ArrayRef<Type> elems = retStruct.getBody();
  if (!elems[0].isInteger(64) || !elems[1].isInteger(1))
    return resumeDecl.emitError(
        "coro.resume.* result struct must start with (i64, i1)");

  payloadTypes.assign(elems.begin() + 2, elems.end());
  return success();
}

static bool hasFuncDialectCoroSymbols(ModuleOp module) {
  return llvm::any_of(module.getOps<func::FuncOp>(), [](func::FuncOp f) {
    return isCoroIntrinsicSymbol(f.getSymName()) ||
           getCoroImplKind(f.getSymName());
  });
}

static llvm::StringMap<CoroLLVMKindInfo> collectKindInfos(ModuleOp module) {
  llvm::StringMap<CoroLLVMKindInfo> infosByKind;
  auto getInfo = [&](StringRef kind) -> CoroLLVMKindInfo & {
    auto it = infosByKind.try_emplace(kind).first;
    it->second.kind = it->first();
    return it->second;
  };
  for (LLVM::LLVMFuncOp fn : module.getOps<LLVM::LLVMFuncOp>()) {
    if (auto kind = getCoroImplKind(fn.getSymName())) {
      getInfo(*kind).implFunc = fn;
      continue;
    }
    auto intrinsic = parseCoroIntrinsicName(fn.getSymName());
    if (!intrinsic)
      continue;
    CoroLLVMKindInfo &info = getInfo(intrinsic->kind);
    switch (intrinsic->op) {
    case CoroIntrinsicOp::Spawn:
      info.spawnDecl = fn;
      break;
    case CoroIntrinsicOp::Resume:
      info.resumeDecl = fn;
      break;
    case CoroIntrinsicOp::Yield:
      info.yieldDecl = fn;
      break;
    case CoroIntrinsicOp::IsDone:
      info.isDoneDecl = fn;
      break;
    case CoroIntrinsicOp::Cancel:
      info.cancelDecl = fn;
      break;
    }
  }
  return infosByKind;
}

static LogicalResult validateKindAndComputeLayout(ModuleOp module,
                                                  CoroLLVMKindInfo &info) {
  MLIRContext *ctx = module.getContext();
  if (!info.spawnDecl || !info.resumeDecl || !info.implFunc)
    return module.emitError(
               "coro-to-llvm requires @coro.spawn.<kind>, "
               "@coro.resume.<kind>, and @coro.impl.<kind> for kind '")
           << info.kind << "'";

  LLVM::LLVMFunctionType spawnTy = info.spawnDecl.getFunctionType();
  if (!spawnTy.getReturnType().isInteger(64))
    return info.spawnDecl.emitError("coro.spawn.* must return i64");
  llvm::append_range(info.spawnArgTypes, spawnTy.getParams());

  if (failed(decodeResumeSignature(info.resumeDecl, info.resumeArgTypes,
                                   info.payloadTypes)))
    return failure();

  LLVM::LLVMFunctionType implTy = info.implFunc.getFunctionType();
  info.implPayloadPackedType = implTy.getReturnType();
  info.yieldResumePackedType =
      getPackedLLVMTypeForValues(ctx, info.resumeArgTypes);
  if (getPackedLLVMTypeForValues(ctx, info.payloadTypes) !=
      info.implPayloadPackedType)
    return info.implFunc.emitError("impl return type does not match payload "
                                   "type packing for kind '")
           << info.kind << "'";
  if (!llvm::equal(
          implTy.getParams(),
          llvm::concat<const Type>(info.spawnArgTypes, info.resumeArgTypes)))
    return info.implFunc.emitError(
               "impl parameter types must equal spawn args + "
               "resume args for kind '")
           << info.kind << "'";

  if (info.yieldDecl) {
    LLVM::LLVMFunctionType yieldTy = info.yieldDecl.getFunctionType();
    if (!llvm::equal(yieldTy.getParams(), info.payloadTypes))
      return info.yieldDecl.emitError(
          "coro.yield.* operand types must match payload types");
    if (yieldTy.getReturnType() != info.yieldResumePackedType)
      return info.yieldDecl.emitError("coro.yield.* result type must match "
                                      "packed resume argument type");
  }

  SmallVector<Type> fields{IntegerType::get(ctx, 64), IntegerType::get(ctx, 1),
                           LLVM::LLVMPointerType::get(ctx)};
  assert(fields.size() == SpawnArgsBase &&
         "fixed runtime fields must match RuntimeField");
  llvm::append_range(fields, info.spawnArgTypes);
  info.resumeArgsBase = fields.size();
  llvm::append_range(fields, info.resumeArgTypes);
  info.payloadsBase = fields.size();
  llvm::append_range(fields, info.payloadTypes);
  info.runtimeType = LLVM::LLVMStructType::getLiteral(ctx, fields);

  info.magic = static_cast<uint64_t>(llvm::hash_value(info.kind.str()));
  if (info.magic == 0)
    info.magic = 1;
  return success();
}

namespace {
/// Rewrites `coro.impl.<kind>` into a presplit LLVM coroutine that publishes
/// its payloads and completion through a trailing runtime object argument.
class ImplCoroutineRewriter {
public:
  ImplCoroutineRewriter(const CoroLLVMKindInfo &info,
                        const CoroLLVMRuntimeDecls &decls, Value rtArg)
      : info(info), decls(decls), implFn(info.implFunc), rt{rtArg, info} {}

  void emitCoroPrologueAndSuspendBlock();
  void lowerYield(LLVM::CallOp yieldCall);
  LogicalResult lowerImplReturn(LLVM::ReturnOp retOp);

private:
  /// Non-suspending impls complete immediately and never own a coro frame.
  bool hasCoroFrame() const { return static_cast<bool>(coroHdl); }
  void emitCoroSuspendSwitch(OpBuilder &b, Location loc, Value saveToken,
                             bool isFinal, Block *onResume, Block *onDestroy);
  void emitFrameCleanupBlock(Block *cleanupBlock, bool markDone);

  const CoroLLVMKindInfo &info;
  const CoroLLVMRuntimeDecls &decls;
  LLVM::LLVMFuncOp implFn;
  RuntimeObjectRef rt;
  Value coroId;
  Value coroHdl;
  Block *commonSuspendBlock = nullptr;
};
} // namespace

void ImplCoroutineRewriter::emitCoroPrologueAndSuspendBlock() {
  MLIRContext *ctx = implFn.getContext();
  Location loc = implFn.getLoc();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  implFn->setAttr(
      "passthrough",
      ArrayAttr::get(ctx, {StringAttr::get(ctx, "presplitcoroutine")}));

  OpBuilder eb = OpBuilder::atBlockBegin(&implFn.getBody().front());
  Value zeroI32 = createLLVMConstI32(eb, loc, 0);
  Value nullPtr = createLLVMNullPtr(eb, loc);
  coroId = LLVM::CoroIdOp::create(eb, loc, TokenType::get(ctx), zeroI32,
                                  nullPtr, nullPtr, nullPtr);
  Value frameSize =
      LLVM::CallOp::create(eb, loc, decls.coroSizeFn, ValueRange()).getResult();
  Value frameMem =
      LLVM::CallOp::create(eb, loc, decls.mallocFn, frameSize).getResult();
  coroHdl = LLVM::CoroBeginOp::create(eb, loc, ptrTy, coroId, frameMem);
  rt.store(eb, loc, FrameField, coroHdl);

  // Use a single suspend-return block per coroutine impl so LLVM sees
  // exactly one fallthrough coro.end in the function.
  commonSuspendBlock = &implFn.getBody().emplaceBlock();
  OpBuilder sb = OpBuilder::atBlockBegin(commonSuspendBlock);
  Value noneToken = LLVM::NoneTokenOp::create(sb, loc);
  Value unwind = createLLVMConstI1(sb, loc, false);
  LLVM::CoroEndOp::create(sb, loc, LLVM::LLVMVoidType::get(ctx), coroHdl,
                          unwind, noneToken);
  SmallVector<Value> rets;
  if (!isa<LLVM::LLVMVoidType>(info.implPayloadPackedType))
    rets.push_back(LLVM::UndefOp::create(sb, loc, info.implPayloadPackedType));
  LLVM::ReturnOp::create(sb, loc, rets);
}

/// Suspends at `b` and dispatches on the outcome: `onResume` when resumed,
/// `onDestroy` when destroyed, the common suspend block otherwise.
void ImplCoroutineRewriter::emitCoroSuspendSwitch(OpBuilder &b, Location loc,
                                                  Value saveToken, bool isFinal,
                                                  Block *onResume,
                                                  Block *onDestroy) {
  Value isFinalFlag = createLLVMConstI1(b, loc, isFinal);
  Value suspendCode = LLVM::CoroSuspendOp::create(b, loc, b.getI8Type(),
                                                  saveToken, isFinalFlag);
  Value suspendCodeI32 =
      LLVM::SExtOp::create(b, loc, b.getI32Type(), suspendCode);
  SmallVector<int32_t, 2> caseVals = {0, 1};
  SmallVector<Block *, 2> caseDests = {onResume, onDestroy};
  LLVM::SwitchOp::create(
      b, loc, suspendCodeI32, /*defaultDestination=*/commonSuspendBlock,
      /*defaultOperands=*/ValueRange(), /*caseValues=*/caseVals,
      /*caseDestinations=*/caseDests,
      /*caseOperands=*/ArrayRef<ValueRange>({ValueRange(), ValueRange()}),
      /*branchWeights=*/ArrayRef<int32_t>());
}

void ImplCoroutineRewriter::emitFrameCleanupBlock(Block *cleanupBlock,
                                                  bool markDone) {
  Location loc = implFn.getLoc();
  OpBuilder b = OpBuilder::atBlockBegin(cleanupBlock);
  Value frameMem = LLVM::CoroFreeOp::create(
      b, loc, LLVM::LLVMPointerType::get(b.getContext()), coroId, coroHdl);
  LLVM::CallOp::create(b, loc, decls.freeFn, frameMem);
  rt.clearFrame(b, loc);
  if (markDone)
    rt.storeDone(b, loc, true);
  LLVM::BrOp::create(b, loc, commonSuspendBlock);
}

void ImplCoroutineRewriter::lowerYield(LLVM::CallOp yieldCall) {
  Location yieldLoc = yieldCall.getLoc();
  Location implLoc = implFn.getLoc();
  Block *contBlock =
      yieldCall->getBlock()->splitBlock(std::next(Block::iterator(yieldCall)));
  if (yieldCall.getNumResults() == 1) {
    Value resumedValue =
        contBlock->addArgument(yieldCall.getResult().getType(), yieldLoc);
    yieldCall.getResult().replaceAllUsesWith(resumedValue);
  }
  Block *resumeBlock = &implFn.getBody().emplaceBlock();
  Block *cleanupBlock = &implFn.getBody().emplaceBlock();

  OpBuilder pb(yieldCall);
  rt.storeFields(pb, yieldLoc, info.payloadsBase, yieldCall.getOperands());
  rt.storeDone(pb, yieldLoc, false);
  Value saveToken = LLVM::CoroSaveOp::create(
      pb, yieldLoc, TokenType::get(pb.getContext()), coroHdl);
  emitCoroSuspendSwitch(pb, yieldLoc, saveToken, /*isFinal=*/false, resumeBlock,
                        cleanupBlock);
  yieldCall.erase();

  OpBuilder rb = OpBuilder::atBlockBegin(resumeBlock);
  SmallVector<Value> resumeValues =
      rt.loadFields(rb, implLoc, info.resumeArgsBase, info.resumeArgTypes);
  SmallVector<Value> contArgs;
  if (Value packed =
          packLLVMValues(rb, implLoc, info.yieldResumePackedType, resumeValues))
    contArgs.push_back(packed);
  LLVM::BrOp::create(rb, implLoc, contArgs, contBlock);

  emitFrameCleanupBlock(cleanupBlock, /*markDone=*/true);
}

LogicalResult ImplCoroutineRewriter::lowerImplReturn(LLVM::ReturnOp retOp) {
  Location loc = retOp.getLoc();
  OpBuilder b(retOp);
  if (!info.payloadTypes.empty()) {
    if (retOp.getNumOperands() != 1)
      return retOp.emitError("impl return must carry packed payload value");
    rt.storeFields(
        b, loc, info.payloadsBase,
        unpackLLVMValues(b, loc, retOp.getOperand(0), info.payloadTypes));
  }
  rt.storeDone(b, loc, true);
  if (!hasCoroFrame()) {
    rt.clearFrame(b, loc);
    return success();
  }

  // For suspending coroutines, lower source-level return to LLVM final
  // suspend form. A direct return from a resumed coroutine is not valid
  // and gets lowered to unreachable by coro-split.
  Block *trapBlock = &implFn.getBody().emplaceBlock();
  Block *cleanupBlock = &implFn.getBody().emplaceBlock();
  Value noneToken = LLVM::NoneTokenOp::create(b, loc);
  emitCoroSuspendSwitch(b, loc, noneToken, /*isFinal=*/true, trapBlock,
                        cleanupBlock);
  retOp.erase();
  appendTrapBlock(trapBlock, decls, implFn.getLoc());
  emitFrameCleanupBlock(cleanupBlock, /*markDone=*/false);
  return success();
}

/// Collects the coro.yield calls in `implFn`, reporting every yield of another
/// kind.
static LogicalResult collectYieldCalls(LLVM::LLVMFuncOp implFn, StringRef kind,
                                       SmallVectorImpl<LLVM::CallOp> &yields) {
  bool allYieldsMatchKind = true;
  implFn.walk([&](LLVM::CallOp callOp) {
    auto intrinsic = getCalledCoroIntrinsic(callOp);
    if (!intrinsic || intrinsic->op != CoroIntrinsicOp::Yield)
      return;
    if (intrinsic->kind != kind) {
      callOp.emitError("yield kind does not match impl kind");
      allYieldsMatchKind = false;
      return;
    }
    yields.push_back(callOp);
  });
  return success(allYieldsMatchKind);
}

static LogicalResult rewriteImplAsCoroutine(const CoroLLVMKindInfo &info,
                                            const CoroLLVMRuntimeDecls &decls) {
  LLVM::LLVMFuncOp implFn = info.implFunc;
  if (!implFn.use_empty())
    return implFn.emitError("direct calls to @coro.impl.* are not supported in "
                            "coro-to-llvm; use coro intrinsics only");
  if (implFn.empty())
    return implFn.emitError("coro implementation must have a body");

  auto ptrTy = LLVM::LLVMPointerType::get(implFn.getContext());
  LLVM::LLVMFunctionType oldTy = implFn.getFunctionType();
  SmallVector<Type> newParams(oldTy.getParams());
  newParams.push_back(ptrTy);
  implFn.setFunctionType(LLVM::LLVMFunctionType::get(
      oldTy.getReturnType(), newParams, oldTy.isVarArg()));
  Value rtArg = implFn.getBody().front().addArgument(ptrTy, implFn.getLoc());

  SmallVector<LLVM::ReturnOp> originalReturns;
  implFn.walk([&](LLVM::ReturnOp retOp) { originalReturns.push_back(retOp); });
  SmallVector<LLVM::CallOp> yields;
  if (failed(collectYieldCalls(implFn, info.kind, yields)))
    return failure();

  ImplCoroutineRewriter rewriter(info, decls, rtArg);
  if (!yields.empty())
    rewriter.emitCoroPrologueAndSuspendBlock();
  for (LLVM::CallOp yieldCall : yields)
    rewriter.lowerYield(yieldCall);
  for (LLVM::ReturnOp retOp : originalReturns) {
    if (failed(rewriter.lowerImplReturn(retOp)))
      return failure();
  }
  return success();
}

static void redirectIntrinsicCallsToHelpers(
    ModuleOp module, const llvm::StringMap<CoroLLVMKindInfo> &infosByKind) {
  SmallVector<LLVM::CallOp> calls;
  module.walk([&](LLVM::CallOp callOp) { calls.push_back(callOp); });
  for (LLVM::CallOp callOp : calls) {
    auto intrinsic = getCalledCoroIntrinsic(callOp);
    if (!intrinsic)
      continue;
    auto it = infosByKind.find(intrinsic->kind);
    if (it == infosByKind.end())
      continue;
    const CoroLLVMKindInfo &info = it->second;

    StringRef helperIntrinsicName;
    switch (intrinsic->op) {
    case CoroIntrinsicOp::Spawn:
      helperIntrinsicName = "spawn";
      break;
    case CoroIntrinsicOp::Resume:
      helperIntrinsicName = "resume";
      break;
    case CoroIntrinsicOp::IsDone:
      if (!info.isDoneDecl)
        continue;
      helperIntrinsicName = "is_done";
      break;
    case CoroIntrinsicOp::Cancel:
      if (!info.cancelDecl)
        continue;
      helperIntrinsicName = "cancel";
      break;
    case CoroIntrinsicOp::Yield:
      continue;
    }

    OpBuilder b(callOp);
    auto helperCall = LLVM::CallOp::create(
        b, callOp.getLoc(), callOp.getResultTypes(),
        SymbolRefAttr::get(module.getContext(),
                           info.getHelperSymbol(helperIntrinsicName)),
        callOp.getOperands());
    if (callOp.getNumResults() == 1)
      callOp.getResult().replaceAllUsesWith(helperCall.getResult());
    callOp.erase();
  }
}

static void eraseUnusedIntrinsicDecls(ModuleOp module) {
  for (LLVM::LLVMFuncOp fn :
       llvm::make_early_inc_range(module.getOps<LLVM::LLVMFuncOp>())) {
    if (isCoroIntrinsicSymbol(fn.getSymName()) && fn.use_empty())
      fn.erase();
  }
}

namespace {
class CoroToLLVM : public impl::CoroToLLVMBase<CoroToLLVM> {
public:
  using impl::CoroToLLVMBase<CoroToLLVM>::CoroToLLVMBase;

  void runOnOperation() final {
    ModuleOp module = getOperation();
    if (module.getOps<LLVM::LLVMFuncOp>().empty()) {
      if (hasFuncDialectCoroSymbols(module)) {
        module.emitError(
            "coro-to-llvm expects LLVM dialect input; run standard "
            "func/cf/scf/arithmetic-to-LLVM lowering first");
        signalPassFailure();
      }
      return;
    }

    llvm::StringMap<CoroLLVMKindInfo> infosByKind = collectKindInfos(module);
    if (infosByKind.empty())
      return;

    OpBuilder moduleBuilder(module.getContext());
    moduleBuilder.setInsertionPointToStart(module.getBody());
    FailureOr<CoroLLVMRuntimeDecls> runtimeDecls =
        ensureCoroLLVMRuntimeDecls(module, module, moduleBuilder);
    if (failed(runtimeDecls))
      return signalPassFailure();

    SmallVector<CoroLLVMKindInfo *> orderedKinds;
    for (auto &entry : infosByKind)
      orderedKinds.push_back(&entry.second);
    llvm::sort(orderedKinds,
               [](const CoroLLVMKindInfo *a, const CoroLLVMKindInfo *b) {
                 return a->kind < b->kind;
               });

    for (CoroLLVMKindInfo *info : orderedKinds) {
      if (failed(validateKindAndComputeLayout(module, *info)))
        return signalPassFailure();
    }
    for (CoroLLVMKindInfo *info : orderedKinds) {
      if (failed(rewriteImplAsCoroutine(*info, *runtimeDecls)) ||
          failed(buildKindHelpers(module, *info, *runtimeDecls, moduleBuilder)))
        return signalPassFailure();
    }
    redirectIntrinsicCallsToHelpers(module, infosByKind);
    eraseUnusedIntrinsicDecls(module);
  }
};
} // namespace

} // namespace mlir::coro
