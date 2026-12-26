//===- CoroLLVMRuntime.cpp - Coro runtime for LLVM coroutines -------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CoroLLVMRuntime.h"

#include "mlir/IR/SymbolTable.h"

namespace mlir::coro {

Value createLLVMConstI1(OpBuilder &b, Location loc, bool value) {
  return LLVM::ConstantOp::create(b, loc, b.getI1Type(), b.getBoolAttr(value));
}

Value createLLVMConstI32(OpBuilder &b, Location loc, int32_t value) {
  return LLVM::ConstantOp::create(b, loc, b.getI32Type(),
                                  b.getI32IntegerAttr(value));
}

static Value createLLVMConstU64(OpBuilder &b, Location loc, uint64_t value) {
  return LLVM::ConstantOp::create(
      b, loc, b.getI64Type(),
      b.getIntegerAttr(b.getI64Type(), APInt(/*numBits=*/64, value)));
}

Value createLLVMNullPtr(OpBuilder &b, Location loc) {
  return LLVM::ZeroOp::create(b, loc,
                              LLVM::LLVMPointerType::get(b.getContext()));
}

Type getPackedLLVMTypeForValues(MLIRContext *ctx, ArrayRef<Type> values) {
  if (values.empty())
    return LLVM::LLVMVoidType::get(ctx);
  if (values.size() == 1)
    return values.front();
  return LLVM::LLVMStructType::getLiteral(ctx, values);
}

Value packLLVMValues(OpBuilder &b, Location loc, Type packedType,
                     ArrayRef<Value> values) {
  if (values.empty())
    return Value();
  if (values.size() == 1)
    return values.front();

  Value packed = LLVM::UndefOp::create(b, loc, packedType);
  for (auto [idx, v] : llvm::enumerate(values))
    packed = LLVM::InsertValueOp::create(b, loc, packed, v, idx);
  return packed;
}

SmallVector<Value> unpackLLVMValues(OpBuilder &b, Location loc, Value packed,
                                    ArrayRef<Type> unpackedTypes) {
  if (unpackedTypes.empty())
    return {};
  if (unpackedTypes.size() == 1)
    return {packed};
  SmallVector<Value> unpacked;
  for (auto [idx, ty] : llvm::enumerate(unpackedTypes))
    unpacked.push_back(LLVM::ExtractValueOp::create(b, loc, ty, packed, idx));
  return unpacked;
}

namespace {
enum class LLVMDeclKind { External, PrivateHelper };
} // namespace

static FailureOr<LLVM::LLVMFuncOp>
ensureLLVMFunctionDecl(ModuleOp module, Operation *diagOp, StringRef symName,
                       LLVM::LLVMFunctionType type, OpBuilder &moduleBuilder,
                       LLVMDeclKind declKind) {
  if (auto existing = module.lookupSymbol<LLVM::LLVMFuncOp>(symName)) {
    if (existing.getFunctionType() != type)
      return diagOp->emitError("symbol @")
             << symName << " exists with mismatched LLVM function type";
    return existing;
  }

  auto fn =
      LLVM::LLVMFuncOp::create(moduleBuilder, diagOp->getLoc(), symName, type);
  if (declKind == LLVMDeclKind::External)
    fn.setLinkage(LLVM::Linkage::External);
  else
    fn.setPrivate();
  return fn;
}

FailureOr<CoroLLVMRuntimeDecls>
ensureCoroLLVMRuntimeDecls(ModuleOp module, Operation *diagOp,
                           OpBuilder &moduleBuilder) {
  MLIRContext *ctx = module.getContext();
  Location loc = diagOp->getLoc();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto i32Ty = IntegerType::get(ctx, 32);
  auto voidTy = LLVM::LLVMVoidType::get(ctx);
  auto voidOfPtrTy = LLVM::LLVMFunctionType::get(voidTy, {ptrTy});
  auto ensureDecl = [&](StringRef symName, LLVM::LLVMFunctionType type,
                        LLVMDeclKind declKind) {
    return ensureLLVMFunctionDecl(module, diagOp, symName, type, moduleBuilder,
                                  declKind);
  };

  auto mallocFn = ensureDecl("coro.rt.llvm.alloc",
                             LLVM::LLVMFunctionType::get(ptrTy, {i32Ty}),
                             LLVMDeclKind::PrivateHelper);
  auto freeFn =
      ensureDecl("coro.rt.llvm.free", voidOfPtrTy, LLVMDeclKind::PrivateHelper);
  auto trapFn = ensureDecl("llvm.trap", LLVM::LLVMFunctionType::get(voidTy, {}),
                           LLVMDeclKind::External);
  auto coroSizeFn =
      ensureDecl("llvm.coro.size.i32", LLVM::LLVMFunctionType::get(i32Ty, {}),
                 LLVMDeclKind::External);
  auto coroResumeFn =
      ensureDecl("llvm.coro.resume", voidOfPtrTy, LLVMDeclKind::External);
  auto coroDestroyFn =
      ensureDecl("llvm.coro.destroy", voidOfPtrTy, LLVMDeclKind::External);
  if (failed(mallocFn) || failed(freeFn) || failed(trapFn) ||
      failed(coroSizeFn) || failed(coroResumeFn) || failed(coroDestroyFn))
    return failure();

  // Internal bump allocator state used to avoid host malloc/free imports.
  constexpr StringLiteral heapGlobalSym = "coro.rt.llvm.heap_ptr";
  constexpr int32_t initialHeapPointer = 70000;
  auto heapGlobal = module.lookupSymbol<LLVM::GlobalOp>(heapGlobalSym);
  if (!heapGlobal) {
    heapGlobal = LLVM::GlobalOp::create(
        moduleBuilder, loc, i32Ty, /*isConstant=*/false,
        LLVM::Linkage::Internal, heapGlobalSym,
        moduleBuilder.getI32IntegerAttr(initialHeapPointer), /*alignment=*/0,
        /*addrSpace=*/0);
  } else if (heapGlobal.getGlobalType() != i32Ty || heapGlobal.getConstant()) {
    return diagOp->emitError("existing @")
           << heapGlobalSym << " has incompatible type/constness";
  }

  if (mallocFn->empty()) {
    OpBuilder b(ctx);
    Block *entry = mallocFn->addEntryBlock(b);
    b.setInsertionPointToStart(entry);
    Value heapAddr =
        LLVM::AddressOfOp::create(b, loc, ptrTy, heapGlobal.getSymName());
    Value cur = LLVM::LoadOp::create(b, loc, i32Ty, heapAddr);
    Value c7 = createLLVMConstI32(b, loc, 7);
    Value cNeg8 = createLLVMConstI32(b, loc, -8);
    auto alignUpTo8 = [&](Value value) -> Value {
      return LLVM::AndOp::create(b, loc, LLVM::AddOp::create(b, loc, value, c7),
                                 cNeg8);
    };
    Value curAligned = alignUpTo8(cur);
    Value sizeAligned = alignUpTo8(entry->getArgument(0));
    Value next = LLVM::AddOp::create(b, loc, curAligned, sizeAligned);
    LLVM::StoreOp::create(b, loc, next, heapAddr);
    Value ptr = LLVM::IntToPtrOp::create(b, loc, ptrTy, curAligned);
    LLVM::ReturnOp::create(b, loc, ptr);
  }

  if (freeFn->empty()) {
    OpBuilder b(ctx);
    Block *entry = freeFn->addEntryBlock(b);
    b.setInsertionPointToStart(entry);
    LLVM::ReturnOp::create(b, loc, ValueRange());
  }

  return CoroLLVMRuntimeDecls{*mallocFn,   *freeFn,       *trapFn,
                              *coroSizeFn, *coroResumeFn, *coroDestroyFn};
}

void appendTrapBlock(Block *trapBlock, const CoroLLVMRuntimeDecls &decls,
                     Location loc) {
  OpBuilder b = OpBuilder::atBlockBegin(trapBlock);
  LLVM::CallOp::create(b, loc, decls.trapFn, ValueRange());
  LLVM::UnreachableOp::create(b, loc);
}

namespace {
struct ValidatedHandle {
  RuntimeObjectRef rt;
  Value nullPtr;
};
} // namespace

/// Emits the prologue shared by the handle-taking helpers: `entry` converts the
/// handle argument to a runtime object pointer and traps if it is null, then
/// `checkMagicBlock` branches to `validBlock` if the object's magic matches the
/// kind and traps otherwise.
static ValidatedHandle emitHandleValidation(Block *entry, Block *trapBlock,
                                            Block *checkMagicBlock,
                                            Block *validBlock, Location loc,
                                            const CoroLLVMKindInfo &info) {
  OpBuilder b = OpBuilder::atBlockBegin(entry);
  RuntimeObjectRef rt{LLVM::IntToPtrOp::create(
                          b, loc, LLVM::LLVMPointerType::get(b.getContext()),
                          entry->getArgument(0)),
                      info};
  Value nullPtr = createLLVMNullPtr(b, loc);
  Value isNull =
      LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, rt.ptr, nullPtr);
  LLVM::CondBrOp::create(b, loc, isNull, trapBlock, checkMagicBlock);

  b.setInsertionPointToStart(checkMagicBlock);
  Value magic = rt.load(b, loc, MagicField, b.getI64Type());
  Value magicOk = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, magic,
                                       createLLVMConstU64(b, loc, info.magic));
  LLVM::CondBrOp::create(b, loc, magicOk, validBlock, trapBlock);
  return {rt, nullPtr};
}

static void buildSpawnHelperBody(LLVM::LLVMFuncOp helper,
                                 const CoroLLVMKindInfo &info,
                                 const CoroLLVMRuntimeDecls &decls) {
  OpBuilder b(helper.getContext());
  Location loc = helper.getLoc();
  Block *entry = helper.addEntryBlock(b);
  b.setInsertionPointToStart(entry);

  Value nullPtr = createLLVMNullPtr(b, loc);
  Value sizePtr =
      LLVM::GEPOp::create(b, loc, nullPtr.getType(), info.runtimeType, nullPtr,
                          ArrayRef<LLVM::GEPArg>{1});
  Value sizeI32 = LLVM::PtrToIntOp::create(b, loc, b.getI32Type(), sizePtr);
  RuntimeObjectRef rt{
      LLVM::CallOp::create(b, loc, decls.mallocFn, sizeI32).getResult(), info};
  rt.store(b, loc, MagicField, createLLVMConstU64(b, loc, info.magic));
  rt.storeDone(b, loc, false);
  rt.clearFrame(b, loc);
  rt.storeFields(b, loc, SpawnArgsBase, entry->getArguments());

  Value handle = LLVM::PtrToIntOp::create(b, loc, b.getI64Type(), rt.ptr);
  LLVM::ReturnOp::create(b, loc, handle);
}

static void buildResumeHelperBody(LLVM::LLVMFuncOp helper,
                                  const CoroLLVMKindInfo &info,
                                  const CoroLLVMRuntimeDecls &decls) {
  OpBuilder b(helper.getContext());
  Location loc = helper.getLoc();
  Region &body = helper.getBody();
  Block *entry = helper.addEntryBlock(b);
  Block *trapBlock = &body.emplaceBlock();
  Block *checkMagicBlock = &body.emplaceBlock();
  Block *runBlock = &body.emplaceBlock();
  Block *startBlock = &body.emplaceBlock();
  Block *firstStartBlock = &body.emplaceBlock();
  Block *resumeExistingBlock = &body.emplaceBlock();
  Block *collectBlock = &body.emplaceBlock();
  Block *doneFastBlock = &body.emplaceBlock();

  Value handle = entry->getArgument(0);
  auto resumeArgs = entry->getArguments().drop_front();
  auto ptrTy = LLVM::LLVMPointerType::get(helper.getContext());
  ValidatedHandle validated = emitHandleValidation(
      entry, trapBlock, checkMagicBlock, runBlock, loc, info);
  const RuntimeObjectRef &rt = validated.rt;
  auto emitReturnPayloads = [&](Value done) {
    SmallVector<Value> resumeResults{handle, done};
    llvm::append_range(resumeResults, rt.loadFields(b, loc, info.payloadsBase,
                                                    info.payloadTypes));
    LLVM::ReturnOp::create(
        b, loc,
        packLLVMValues(b, loc, helper.getFunctionType().getReturnType(),
                       resumeResults));
  };

  b.setInsertionPointToStart(runBlock);
  Value doneBeforeResume = rt.load(b, loc, DoneField, b.getI1Type());
  LLVM::CondBrOp::create(b, loc, doneBeforeResume, doneFastBlock, startBlock);

  b.setInsertionPointToStart(doneFastBlock);
  emitReturnPayloads(doneBeforeResume);

  b.setInsertionPointToStart(startBlock);
  rt.storeFields(b, loc, info.resumeArgsBase, resumeArgs);
  Value frame = rt.load(b, loc, FrameField, ptrTy);
  Value isFirstStart = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq,
                                            frame, validated.nullPtr);
  LLVM::CondBrOp::create(b, loc, isFirstStart, firstStartBlock,
                         resumeExistingBlock);

  b.setInsertionPointToStart(firstStartBlock);
  SmallVector<Value> implArgs =
      rt.loadFields(b, loc, SpawnArgsBase, info.spawnArgTypes);
  llvm::append_range(implArgs, resumeArgs);
  implArgs.push_back(rt.ptr);
  LLVM::CallOp::create(b, loc, TypeRange{info.implPayloadPackedType},
                       SymbolRefAttr::get(info.implFunc), implArgs);
  LLVM::BrOp::create(b, loc, collectBlock);

  b.setInsertionPointToStart(resumeExistingBlock);
  LLVM::CallOp::create(b, loc, decls.coroResumeFn,
                       rt.load(b, loc, FrameField, ptrTy));
  LLVM::BrOp::create(b, loc, collectBlock);

  b.setInsertionPointToStart(collectBlock);
  emitReturnPayloads(rt.load(b, loc, DoneField, b.getI1Type()));

  appendTrapBlock(trapBlock, decls, loc);
}

static void buildIsDoneHelperBody(LLVM::LLVMFuncOp helper,
                                  const CoroLLVMKindInfo &info,
                                  const CoroLLVMRuntimeDecls &decls) {
  OpBuilder b(helper.getContext());
  Location loc = helper.getLoc();
  Region &body = helper.getBody();
  Block *entry = helper.addEntryBlock(b);
  Block *trapBlock = &body.emplaceBlock();
  Block *checkMagicBlock = &body.emplaceBlock();
  Block *retBlock = &body.emplaceBlock();

  RuntimeObjectRef rt = emitHandleValidation(entry, trapBlock, checkMagicBlock,
                                             retBlock, loc, info)
                            .rt;
  b.setInsertionPointToStart(retBlock);
  LLVM::ReturnOp::create(b, loc, rt.load(b, loc, DoneField, b.getI1Type()));

  appendTrapBlock(trapBlock, decls, loc);
}

static void buildCancelHelperBody(LLVM::LLVMFuncOp helper,
                                  const CoroLLVMKindInfo &info,
                                  const CoroLLVMRuntimeDecls &decls) {
  OpBuilder b(helper.getContext());
  Location loc = helper.getLoc();
  Region &body = helper.getBody();
  Block *entry = helper.addEntryBlock(b);
  Block *trapBlock = &body.emplaceBlock();
  Block *checkMagicBlock = &body.emplaceBlock();
  Block *freeBlock = &body.emplaceBlock();
  Block *retBlock = &body.emplaceBlock();
  Block *destroyBlock = &body.emplaceBlock();

  auto [rt, nullPtr] = emitHandleValidation(entry, trapBlock, checkMagicBlock,
                                            freeBlock, loc, info);

  b.setInsertionPointToStart(freeBlock);
  Value frame = rt.load(b, loc, FrameField,
                        LLVM::LLVMPointerType::get(helper.getContext()));
  Value neverStarted =
      LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, frame, nullPtr);
  LLVM::CondBrOp::create(b, loc, neverStarted, retBlock, destroyBlock);

  b.setInsertionPointToStart(destroyBlock);
  LLVM::CallOp::create(b, loc, decls.coroDestroyFn, frame);
  LLVM::BrOp::create(b, loc, retBlock);

  b.setInsertionPointToStart(retBlock);
  LLVM::CallOp::create(b, loc, decls.freeFn, rt.ptr);
  LLVM::ReturnOp::create(b, loc, ValueRange());

  appendTrapBlock(trapBlock, decls, loc);
}

LogicalResult buildKindHelpers(ModuleOp module, const CoroLLVMKindInfo &info,
                               const CoroLLVMRuntimeDecls &decls,
                               OpBuilder &moduleBuilder) {
  auto ensureHelper = [&](LLVM::LLVMFuncOp decl, CoroIntrinsicOp op) {
    return ensureLLVMFunctionDecl(module, decl, info.getHelperSymbol(op),
                                  decl.getFunctionType(), moduleBuilder,
                                  LLVMDeclKind::PrivateHelper);
  };
  auto spawnHelper = ensureHelper(info.spawnDecl, CoroIntrinsicOp::Spawn);
  auto resumeHelper = ensureHelper(info.resumeDecl, CoroIntrinsicOp::Resume);
  if (failed(spawnHelper) || failed(resumeHelper))
    return failure();
  LLVM::LLVMFuncOp isDoneHelper;
  if (info.isDoneDecl) {
    auto helper = ensureHelper(info.isDoneDecl, CoroIntrinsicOp::IsDone);
    if (failed(helper))
      return failure();
    isDoneHelper = *helper;
  }
  LLVM::LLVMFuncOp cancelHelper;
  if (info.cancelDecl) {
    auto helper = ensureHelper(info.cancelDecl, CoroIntrinsicOp::Cancel);
    if (failed(helper))
      return failure();
    cancelHelper = *helper;
  }

  if (spawnHelper->empty())
    buildSpawnHelperBody(*spawnHelper, info, decls);
  if (resumeHelper->empty())
    buildResumeHelperBody(*resumeHelper, info, decls);
  if (isDoneHelper && isDoneHelper.empty())
    buildIsDoneHelperBody(isDoneHelper, info, decls);
  if (cancelHelper && cancelHelper.empty())
    buildCancelHelperBody(cancelHelper, info, decls);
  return success();
}

} // namespace mlir::coro
