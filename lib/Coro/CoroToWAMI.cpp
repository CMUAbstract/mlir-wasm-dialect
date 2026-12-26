//===- CoroToWAMI.cpp - Coro intrinsics to WAMI stack switching -----------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Coro/CoroPasses.h"
#include "CoroIntrinsics.h"
#include "WAMI/WAMIAttrs.h"
#include "WAMI/WAMIOps.h"
#include "WAMI/WAMITypes.h"

#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/Twine.h"

namespace mlir::coro {

#define GEN_PASS_DEF_COROTOWAMI
#include "Coro/CoroPasses.h.inc"

namespace {
/// Value of a runtime slot's state global.
enum class SlotState : int32_t { Empty = 0, Ready = 1, Done = 2, Canceled = 3 };

/// Storage for the coroutine created by one coro.spawn call site.
struct RuntimeSlot {
  int64_t handleId = 0;
  FlatSymbolRefAttr srcContType;
  FlatSymbolRefAttr resumeContType;
  FlatSymbolRefAttr stateGlobal;
  FlatSymbolRefAttr contGlobal;
  SmallVector<Type> resumeArgTypes;
  SmallVector<Type> payloadTypes;

  Type getNullableContType() const {
    return wami::ContType::get(resumeContType.getContext(), resumeContType,
                               /*nullable=*/true);
  }
};

struct KindRuntime {
  SmallVector<RuntimeSlot, 1> slots;
  FlatSymbolRefAttr tagSym;
  FlatSymbolRefAttr helperSym;
  /// Null if the kind has several slots.
  FlatSymbolRefAttr singleSlotContHelperSym;

  /// The resume signature and continuation type shared by all slots.
  const RuntimeSlot &signature() const { return slots.front(); }
};
} // namespace

static Value createI32Const(OpBuilder &b, Location loc, int32_t value) {
  return wasmssa::ConstOp::create(b, loc, b.getI32IntegerAttr(value));
}

static Value createSlotStateConst(OpBuilder &b, Location loc, SlotState state) {
  return createI32Const(b, loc, static_cast<int32_t>(state));
}

static Value createHandleConst(OpBuilder &b, Location loc,
                               const RuntimeSlot &slot) {
  return wasmssa::ConstOp::create(b, loc, b.getI64IntegerAttr(slot.handleId));
}

static Value emitHandleMatches(OpBuilder &b, Location loc, Value handle,
                               const RuntimeSlot &slot) {
  return wasmssa::EqOp::create(b, loc, b.getI32Type(), handle,
                               createHandleConst(b, loc, slot));
}

static Value loadSlotState(OpBuilder &b, Location loc,
                           const RuntimeSlot &slot) {
  return wasmssa::GlobalGetOp::create(b, loc, b.getI32Type(), slot.stateGlobal);
}

static Value loadSlotCont(OpBuilder &b, Location loc, const RuntimeSlot &slot) {
  return wasmssa::GlobalGetOp::create(b, loc, slot.getNullableContType(),
                                      slot.contGlobal);
}

static Value createSelect(OpBuilder &b, Location loc, Value trueValue,
                          Value falseValue, Value condition) {
  return wami::SelectOp::create(b, loc, trueValue.getType(), trueValue,
                                falseValue, condition);
}

/// Returns the state of the slot that `handle` refers to, or Empty if there is
/// no such slot.
static Value selectSlotState(OpBuilder &b, Location loc, Value handle,
                             ArrayRef<RuntimeSlot> slots) {
  Value selectedState = createSlotStateConst(b, loc, SlotState::Empty);
  for (const RuntimeSlot &slot : slots) {
    Value match = emitHandleMatches(b, loc, handle, slot);
    selectedState =
        createSelect(b, loc, loadSlotState(b, loc, slot), selectedState, match);
  }
  return selectedState;
}

/// Returns whether `state` is Ready, and traps if it is Empty. Computes
/// Ready / state, which divides by zero for Empty, because WasmSSA has no
/// unreachable op.
static Value emitIsReadyOrTrapIfEmpty(OpBuilder &b, Location loc, Value state) {
  static_assert(static_cast<int32_t>(SlotState::Empty) == 0 &&
                static_cast<int32_t>(SlotState::Ready) == 1);
  Value ready = createSlotStateConst(b, loc, SlotState::Ready);
  return wasmssa::DivUIOp::create(b, loc, ready, state);
}

/// Returns the op defining @symName, or a null op if the symbol is free. Fails
/// if the symbol is defined by another kind of op.
template <typename OpT>
static FailureOr<OpT> lookupExistingSymbol(ModuleOp module, Operation *diagOp,
                                           StringRef symName) {
  Operation *existing = SymbolTable::lookupSymbolIn(module, symName);
  if (existing && !isa<OpT>(existing))
    return diagOp->emitError("symbol @")
           << symName << " already exists and is not "
           << OpT::getOperationName();
  return dyn_cast_if_present<OpT>(existing);
}

static FailureOr<FlatSymbolRefAttr>
ensureWamiTypeFunc(ModuleOp module, Operation *diagOp, StringRef symName,
                   FunctionType type, OpBuilder &moduleBuilder) {
  auto existing =
      lookupExistingSymbol<wami::TypeFuncOp>(module, diagOp, symName);
  if (failed(existing))
    return failure();
  if (!*existing)
    wami::TypeFuncOp::create(moduleBuilder, diagOp->getLoc(), symName, type);
  else if (existing->getType() != type)
    return diagOp->emitError("symbol @")
           << symName << " has mismatched wami.type.func signature";
  return FlatSymbolRefAttr::get(module.getContext(), symName);
}

static FailureOr<FlatSymbolRefAttr>
ensureWamiTypeCont(ModuleOp module, Operation *diagOp, StringRef symName,
                   FlatSymbolRefAttr funcTypeRef, OpBuilder &moduleBuilder) {
  auto existing =
      lookupExistingSymbol<wami::TypeContOp>(module, diagOp, symName);
  if (failed(existing))
    return failure();
  if (!*existing)
    wami::TypeContOp::create(moduleBuilder, diagOp->getLoc(), symName,
                             funcTypeRef.getValue());
  else if (existing->getFuncTypeAttr() != funcTypeRef)
    return diagOp->emitError("symbol @")
           << symName << " has mismatched wami.type.cont func_type";
  return FlatSymbolRefAttr::get(module.getContext(), symName);
}

static FailureOr<FlatSymbolRefAttr> ensureWamiTag(ModuleOp module,
                                                  StringRef symName,
                                                  FunctionType tagType,
                                                  OpBuilder &moduleBuilder) {
  auto existing = lookupExistingSymbol<wami::TagOp>(module, module, symName);
  if (failed(existing))
    return failure();
  if (!*existing)
    wami::TagOp::create(moduleBuilder, module.getLoc(), symName, tagType,
                        /*export_name=*/nullptr);
  else if (existing->getType() != tagType)
    return module.emitError("symbol @")
           << symName << " has mismatched wami.tag signature";
  return FlatSymbolRefAttr::get(module.getContext(), symName);
}

/// Ensures the continuation type of `implType` with its first `boundPrefix`
/// inputs already bound.
static FailureOr<FlatSymbolRefAttr>
ensureContTypeForBoundPrefix(ModuleOp module, Operation *diagOp, StringRef kind,
                             FunctionType implType, unsigned boundPrefix,
                             OpBuilder &moduleBuilder) {
  assert(boundPrefix <= implType.getNumInputs() &&
         "bound argument count exceeds implementation arity");
  auto unboundFuncType = FunctionType::get(
      module.getContext(), implType.getInputs().drop_front(boundPrefix),
      implType.getResults());
  std::string symSuffix = (kind + "_b" + Twine(boundPrefix)).str();
  FailureOr<FlatSymbolRefAttr> funcTypeRef = ensureWamiTypeFunc(
      module, diagOp, "coro_ft_" + symSuffix, unboundFuncType, moduleBuilder);
  if (failed(funcTypeRef))
    return failure();
  return ensureWamiTypeCont(module, diagOp, "coro_ct_" + symSuffix,
                            *funcTypeRef, moduleBuilder);
}

static LogicalResult checkExistingMutableGlobal(wasmssa::GlobalOp existing,
                                                Operation *diagOp,
                                                bool typeMatches,
                                                StringRef typeDescription) {
  if (!typeMatches)
    return diagOp->emitError("symbol @")
           << existing.getSymName() << " has mismatched " << typeDescription;
  if (!existing.getIsMutable())
    return diagOp->emitError("symbol @")
           << existing.getSymName() << " must be mutable";
  return success();
}

/// Creates mutable global @symName and returns a builder for its initializer.
static OpBuilder createMutableGlobal(OpBuilder &moduleBuilder, Location loc,
                                     StringRef symName, Type type) {
  auto global = wasmssa::GlobalOp::create(moduleBuilder, loc, symName, type,
                                          /*isMutable=*/true);
  return OpBuilder::atBlockBegin(&global.getInitializer().emplaceBlock());
}

static FailureOr<FlatSymbolRefAttr>
ensureSlotStateGlobal(ModuleOp module, Operation *diagOp, StringRef symName,
                      OpBuilder &moduleBuilder) {
  auto existing =
      lookupExistingSymbol<wasmssa::GlobalOp>(module, diagOp, symName);
  if (failed(existing))
    return failure();
  Location loc = diagOp->getLoc();
  if (!*existing) {
    OpBuilder init = createMutableGlobal(moduleBuilder, loc, symName,
                                         moduleBuilder.getI32Type());
    wasmssa::ReturnOp::create(
        init, loc, createSlotStateConst(init, loc, SlotState::Empty));
  } else if (failed(checkExistingMutableGlobal(
                 *existing, diagOp, existing->getType().isInteger(32),
                 "global type"))) {
    return failure();
  }
  return FlatSymbolRefAttr::get(module.getContext(), symName);
}

static FailureOr<FlatSymbolRefAttr>
ensureSlotContGlobal(ModuleOp module, Operation *diagOp, StringRef symName,
                     Type contNullableType, OpBuilder &moduleBuilder) {
  auto existing =
      lookupExistingSymbol<wasmssa::GlobalOp>(module, diagOp, symName);
  if (failed(existing))
    return failure();
  Location loc = diagOp->getLoc();
  if (!*existing) {
    OpBuilder init =
        createMutableGlobal(moduleBuilder, loc, symName, contNullableType);
    Value nullCont = wasmssa::RefNullOp::create(init, loc, contNullableType);
    wasmssa::ReturnOp::create(init, loc, nullCont);
  } else if (failed(checkExistingMutableGlobal(
                 *existing, diagOp, existing->getType() == contNullableType,
                 "continuation global type"))) {
    return failure();
  }
  return FlatSymbolRefAttr::get(module.getContext(), symName);
}

/// Ensures function @symName. A function that was just created has an
/// empty body for the caller to fill in.
static FailureOr<wasmssa::FuncOp> ensureHelperFunc(ModuleOp module,
                                                   StringRef symName,
                                                   FunctionType type,
                                                   OpBuilder &moduleBuilder) {
  auto existing =
      lookupExistingSymbol<wasmssa::FuncOp>(module, module, symName);
  if (failed(existing))
    return failure();
  if (!*existing)
    return wasmssa::FuncOp::create(moduleBuilder, module.getLoc(), symName,
                                   type);
  if (existing->getFunctionType() != type)
    return module.emitError("symbol @")
           << symName << " has mismatched helper signature";
  return *existing;
}

/// Ensures `coro.rt.cont.<kind>(handle)`, which returns the continuation of the
/// kind's only slot, or null if `handle` is not the slot's, so that resuming
/// the result traps. Branches rather than selecting a reference so that
/// runtimes without ref-select support can execute coroutines that have a
/// single spawn site.
static FailureOr<FlatSymbolRefAttr>
ensureSingleSlotContHelper(ModuleOp module, StringRef kind,
                           const RuntimeSlot &slot, OpBuilder &moduleBuilder) {
  Location loc = module.getLoc();
  Type contType = slot.getNullableContType();
  FailureOr<wasmssa::FuncOp> helperFunc = ensureHelperFunc(
      module, ("coro.rt.cont." + kind).str(),
      moduleBuilder.getFunctionType(moduleBuilder.getI64Type(), contType),
      moduleBuilder);
  if (failed(helperFunc))
    return failure();
  auto helperSym = FlatSymbolRefAttr::get(helperFunc->getSymNameAttr());
  if (!helperFunc->getBody().empty())
    return helperSym;

  Block *entry = helperFunc->addEntryBlock();
  Block *onMismatch = &helperFunc->getBody().emplaceBlock();
  OpBuilder b = OpBuilder::atBlockBegin(entry);
  Value handle = wasmssa::LocalGetOp::create(b, loc, entry->getArgument(0));
  Value matches = emitHandleMatches(b, loc, handle, slot);
  auto ifOp = wasmssa::IfOp::create(b, loc, matches, /*inputs=*/ValueRange(),
                                    /*target=*/onMismatch);
  b.setInsertionPointToStart(ifOp.createIfBlock());
  wasmssa::ReturnOp::create(b, loc, loadSlotCont(b, loc, slot));
  b.setInsertionPointToStart(onMismatch);
  Value nullCont = wami::RefNullOp::create(b, loc, contType);
  wasmssa::ReturnOp::create(b, loc, nullCont);
  return helperSym;
}

/// Ensures `coro.rt.resume.<kind>(cont, resume args...) -> (done, next cont,
/// payloads...)`, which resumes `cont` until it yields or returns.
static FailureOr<FlatSymbolRefAttr>
ensureCoroResumeHelper(ModuleOp module, StringRef kind,
                       const RuntimeSlot &signature, FlatSymbolRefAttr tagSym,
                       OpBuilder &moduleBuilder) {
  MLIRContext *ctx = module.getContext();
  Location loc = module.getLoc();
  ArrayRef<Type> payloadTypes = signature.payloadTypes;
  Type contNullableType = signature.getNullableContType();

  SmallVector<Type> helperInputs{contNullableType};
  llvm::append_range(helperInputs, signature.resumeArgTypes);
  SmallVector<Type> helperResults{moduleBuilder.getI32Type(), contNullableType};
  llvm::append_range(helperResults, payloadTypes);
  auto helperType = FunctionType::get(ctx, helperInputs, helperResults);

  FailureOr<wasmssa::FuncOp> helperFunc = ensureHelperFunc(
      module, ("coro.rt.resume." + kind).str(), helperType, moduleBuilder);
  if (failed(helperFunc))
    return failure();
  auto helperSym = FlatSymbolRefAttr::get(helperFunc->getSymNameAttr());
  if (!helperFunc->getBody().empty())
    return helperSym;

  Block *entry = helperFunc->addEntryBlock();
  OpBuilder entryBuilder = OpBuilder::atBlockBegin(entry);
  SmallVector<Value> helperArgs;
  for (BlockArgument argRef : entry->getArguments())
    helperArgs.push_back(
        wasmssa::LocalGetOp::create(entryBuilder, loc, argRef));

  Block *onSuspend = &helperFunc->getBody().emplaceBlock();
  for (Type payloadType : payloadTypes)
    onSuspend->addArgument(payloadType, loc);
  onSuspend->addArgument(contNullableType, loc);

  auto blockOp =
      wasmssa::BlockOp::create(entryBuilder, loc, ValueRange(), onSuspend);
  OpBuilder resumeBuilder =
      OpBuilder::atBlockBegin(&blockOp.getBody().emplaceBlock());
  ArrayAttr handlers = ArrayAttr::get(
      ctx, {wami::OnLabelHandlerAttr::get(ctx, tagSym, /*level=*/0)});
  auto resumeOp = wami::ResumeOp::create(
      resumeBuilder, loc, payloadTypes, helperArgs.front(),
      ArrayRef<Value>(helperArgs).drop_front(), signature.resumeContType,
      handlers);
  Value done = createI32Const(resumeBuilder, loc, 1);
  Value nullCont =
      wami::RefNullOp::create(resumeBuilder, loc, contNullableType);
  SmallVector<Value> completeReturn{done, nullCont};
  llvm::append_range(completeReturn, resumeOp->getResults());
  wasmssa::ReturnOp::create(resumeBuilder, loc, completeReturn);

  OpBuilder suspendBuilder = OpBuilder::atBlockBegin(onSuspend);
  Value notDone = createI32Const(suspendBuilder, loc, 0);
  SmallVector<Value> suspendReturn{notDone, onSuspend->getArguments().back()};
  llvm::append_range(suspendReturn, onSuspend->getArguments().drop_back());
  wasmssa::ReturnOp::create(suspendBuilder, loc, suspendReturn);

  return helperSym;
}

/// Calls the kind's resume helper on `cont` with the resume arguments of
/// `callOp`. The results are (done, next cont, payloads...).
static wasmssa::FuncCallOp emitResumeHelperCall(OpBuilder &b,
                                                wasmssa::FuncCallOp callOp,
                                                const KindRuntime &runtime,
                                                Value cont) {
  SmallVector<Value> operands{cont};
  llvm::append_range(operands, llvm::drop_begin(callOp.getOperands()));
  SmallVector<Type> resultTypes{b.getI32Type(), cont.getType()};
  llvm::append_range(resultTypes, runtime.signature().payloadTypes);
  return wasmssa::FuncCallOp::create(b, callOp.getLoc(), resultTypes,
                                     runtime.helperSym, operands);
}

static void replaceResumeResults(wasmssa::FuncCallOp callOp,
                                 wasmssa::FuncCallOp helperCall) {
  callOp.getResult(0).replaceAllUsesWith(callOp.getOperand(0));
  callOp.getResult(1).replaceAllUsesWith(helperCall.getResult(0));
  for (unsigned i = 2, e = callOp.getNumResults(); i < e; ++i)
    callOp.getResult(i).replaceAllUsesWith(helperCall.getResult(i));
}

static void lowerResumeSingleSlot(wasmssa::FuncCallOp callOp,
                                  const KindRuntime &runtime) {
  OpBuilder b(callOp);
  Location loc = callOp.getLoc();
  const RuntimeSlot &slot = runtime.slots.front();
  auto contCall = wasmssa::FuncCallOp::create(
      b, loc, slot.getNullableContType(), runtime.singleSlotContHelperSym,
      callOp.getOperand(0));
  wasmssa::FuncCallOp helperCall =
      emitResumeHelperCall(b, callOp, runtime, contCall.getResult(0));
  Value ready = createSlotStateConst(b, loc, SlotState::Ready);
  Value doneState = createSlotStateConst(b, loc, SlotState::Done);
  Value resumedState =
      createSelect(b, loc, doneState, ready, helperCall.getResult(0));
  wasmssa::GlobalSetOp::create(b, loc, slot.stateGlobal, resumedState);
  wasmssa::GlobalSetOp::create(b, loc, slot.contGlobal,
                               helperCall.getResult(1));
  replaceResumeResults(callOp, helperCall);
}

static void lowerResumeMultiSlot(wasmssa::FuncCallOp callOp,
                                 const KindRuntime &runtime) {
  OpBuilder b(callOp);
  Location loc = callOp.getLoc();
  ArrayRef<RuntimeSlot> slots = runtime.slots;
  Value nullCont = wami::RefNullOp::create(
      b, loc, runtime.signature().getNullableContType());

  SmallVector<Value> matches;
  for (const RuntimeSlot &slot : slots)
    matches.push_back(emitHandleMatches(b, loc, callOp.getOperand(0), slot));

  Value selectedCont = nullCont;
  Value selectedState = createSlotStateConst(b, loc, SlotState::Empty);
  for (auto [slot, match] : llvm::zip_equal(slots, matches)) {
    Value candidateCont = loadSlotCont(b, loc, slot);
    Value candidateState = loadSlotState(b, loc, slot);
    selectedCont = createSelect(b, loc, candidateCont, selectedCont, match);
    selectedState = createSelect(b, loc, candidateState, selectedState, match);
  }

  Value ready = createSlotStateConst(b, loc, SlotState::Ready);
  Value isReady =
      wasmssa::EqOp::create(b, loc, b.getI32Type(), selectedState, ready);
  Value safeCont = createSelect(b, loc, selectedCont, nullCont, isReady);
  wasmssa::FuncCallOp helperCall =
      emitResumeHelperCall(b, callOp, runtime, safeCont);
  Value doneState = createSlotStateConst(b, loc, SlotState::Done);
  Value resumedState =
      createSelect(b, loc, doneState, ready, helperCall.getResult(0));

  for (auto [slot, match] : llvm::zip_equal(slots, matches)) {
    Value oldState = loadSlotState(b, loc, slot);
    Value oldCont = loadSlotCont(b, loc, slot);
    Value stateWhenReady =
        createSelect(b, loc, resumedState, oldState, isReady);
    Value contWhenReady =
        createSelect(b, loc, helperCall.getResult(1), oldCont, isReady);
    Value finalState = createSelect(b, loc, stateWhenReady, oldState, match);
    Value finalCont = createSelect(b, loc, contWhenReady, oldCont, match);
    wasmssa::GlobalSetOp::create(b, loc, slot.stateGlobal, finalState);
    wasmssa::GlobalSetOp::create(b, loc, slot.contGlobal, finalCont);
  }
  replaceResumeResults(callOp, helperCall);
}

namespace {
/// Lowers the coro intrinsic calls of one module onto per-spawn-site runtime
/// slots and per-kind WAMI stack-switching symbols.
class CoroWAMILowering {
public:
  using IntrinsicCall = std::pair<wasmssa::FuncCallOp, CoroIntrinsicRef>;

  CoroWAMILowering(ModuleOp module, llvm::StringMap<wasmssa::FuncOp> implFuncs)
      : module(module), moduleBuilder(module.getContext()),
        implFuncs(std::move(implFuncs)) {
    moduleBuilder.setInsertionPointToStart(module.getBody());
  }

  LogicalResult allocateRuntimeSlots(ArrayRef<IntrinsicCall> calls);
  LogicalResult materializeKindRuntimes();
  /// Lowers every call, even after one failed, to report all errors.
  LogicalResult lowerIntrinsicCalls(ArrayRef<IntrinsicCall> calls);

private:
  LogicalResult allocateRuntimeSlot(wasmssa::FuncCallOp spawnOp,
                                    StringRef kind);
  FailureOr<FlatSymbolRefAttr> ensureKindTag(StringRef kind,
                                             TypeRange payloadTypes,
                                             TypeRange resumeArgTypes);
  LogicalResult materializeKindRuntime(StringRef kind, KindRuntime &runtime);
  KindRuntime *lookupKindRuntimeOrEmit(wasmssa::FuncCallOp callOp,
                                       StringRef kind);
  void lowerSpawn(wasmssa::FuncCallOp callOp, StringRef kind);
  LogicalResult lowerResume(wasmssa::FuncCallOp callOp, StringRef kind);
  LogicalResult lowerYield(wasmssa::FuncCallOp callOp, StringRef kind);
  LogicalResult lowerCancel(wasmssa::FuncCallOp callOp, StringRef kind);
  LogicalResult lowerIsDone(wasmssa::FuncCallOp callOp, StringRef kind);

  ModuleOp module;
  OpBuilder moduleBuilder;
  llvm::StringMap<wasmssa::FuncOp> implFuncs;
  llvm::MapVector<StringRef, KindRuntime> runtimeByKind;
  llvm::DenseMap<Operation *, unsigned> slotIndexBySpawn;
  int64_t nextHandleId = 1;
};
} // namespace

LogicalResult
CoroWAMILowering::allocateRuntimeSlots(ArrayRef<IntrinsicCall> calls) {
  for (auto [callOp, intrinsic] : calls) {
    if (!implFuncs.contains(intrinsic.kind))
      return callOp.emitError("missing implementation symbol @")
             << buildImplSymbolForKind(intrinsic.kind);
    if (intrinsic.op == CoroIntrinsicOp::Spawn &&
        failed(allocateRuntimeSlot(callOp, intrinsic.kind)))
      return failure();
  }
  return success();
}

LogicalResult CoroWAMILowering::materializeKindRuntimes() {
  for (auto &[kind, runtime] : runtimeByKind) {
    if (failed(materializeKindRuntime(kind, runtime)))
      return failure();
  }
  return success();
}

LogicalResult CoroWAMILowering::allocateRuntimeSlot(wasmssa::FuncCallOp spawnOp,
                                                    StringRef kind) {
  if (spawnOp.getNumResults() != 1 ||
      !spawnOp.getResult(0).getType().isInteger(64))
    return spawnOp.emitError("coro.spawn.* must return a single i64 handle");

  FunctionType implType = implFuncs.lookup(kind).getFunctionType();
  unsigned boundCount = spawnOp.getNumOperands();
  if (boundCount > implType.getNumInputs())
    return spawnOp.emitError(
        "spawn argument count exceeds implementation input arity");

  FailureOr<FlatSymbolRefAttr> srcContType = ensureContTypeForBoundPrefix(
      module, spawnOp, kind, implType, /*boundPrefix=*/0, moduleBuilder);
  if (failed(srcContType))
    return failure();
  FailureOr<FlatSymbolRefAttr> resumeContType = ensureContTypeForBoundPrefix(
      module, spawnOp, kind, implType, boundCount, moduleBuilder);
  if (failed(resumeContType))
    return failure();

  RuntimeSlot slot;
  slot.handleId = nextHandleId++;
  slot.srcContType = *srcContType;
  slot.resumeContType = *resumeContType;
  llvm::append_range(slot.resumeArgTypes,
                     implType.getInputs().drop_front(boundCount));
  llvm::append_range(slot.payloadTypes, implType.getResults());

  std::string slotStem = ("coro_slot_" + Twine(slot.handleId)).str();
  FailureOr<FlatSymbolRefAttr> stateGlobal = ensureSlotStateGlobal(
      module, spawnOp, slotStem + "_state", moduleBuilder);
  if (failed(stateGlobal))
    return failure();
  FailureOr<FlatSymbolRefAttr> contGlobal =
      ensureSlotContGlobal(module, spawnOp, slotStem + "_cont",
                           slot.getNullableContType(), moduleBuilder);
  if (failed(contGlobal))
    return failure();
  slot.stateGlobal = *stateGlobal;
  slot.contGlobal = *contGlobal;

  SmallVectorImpl<RuntimeSlot> &slots = runtimeByKind[kind].slots;
  slotIndexBySpawn[spawnOp] = slots.size();
  slots.push_back(std::move(slot));
  return success();
}

FailureOr<FlatSymbolRefAttr>
CoroWAMILowering::ensureKindTag(StringRef kind, TypeRange payloadTypes,
                                TypeRange resumeArgTypes) {
  return ensureWamiTag(
      module, ("coro_tag_" + kind).str(),
      FunctionType::get(module.getContext(), payloadTypes, resumeArgTypes),
      moduleBuilder);
}

LogicalResult CoroWAMILowering::materializeKindRuntime(StringRef kind,
                                                       KindRuntime &runtime) {
  assert(!runtime.slots.empty() &&
         "kind runtime exists only for spawned kinds");
  const RuntimeSlot &signature = runtime.signature();
  for (const RuntimeSlot &slot : runtime.slots) {
    if (slot.resumeArgTypes != signature.resumeArgTypes ||
        slot.payloadTypes != signature.payloadTypes ||
        slot.resumeContType != signature.resumeContType)
      return module.emitError("inconsistent runtime slot signatures for kind '")
             << kind << "'";
  }

  FailureOr<FlatSymbolRefAttr> tagSym =
      ensureKindTag(kind, signature.payloadTypes, signature.resumeArgTypes);
  if (failed(tagSym))
    return failure();
  FailureOr<FlatSymbolRefAttr> helperSym =
      ensureCoroResumeHelper(module, kind, signature, *tagSym, moduleBuilder);
  if (failed(helperSym))
    return failure();
  runtime.tagSym = *tagSym;
  runtime.helperSym = *helperSym;
  if (runtime.slots.size() > 1)
    return success();
  FailureOr<FlatSymbolRefAttr> contHelperSym =
      ensureSingleSlotContHelper(module, kind, signature, moduleBuilder);
  if (failed(contHelperSym))
    return failure();
  runtime.singleSlotContHelperSym = *contHelperSym;
  return success();
}

KindRuntime *
CoroWAMILowering::lookupKindRuntimeOrEmit(wasmssa::FuncCallOp callOp,
                                          StringRef kind) {
  auto *it = runtimeByKind.find(kind);
  if (it != runtimeByKind.end())
    return &it->second;
  callOp.emitError("missing runtime state for kind '") << kind << "'";
  return nullptr;
}

void CoroWAMILowering::lowerSpawn(wasmssa::FuncCallOp callOp, StringRef kind) {
  assert(slotIndexBySpawn.contains(callOp) && "spawn has no runtime slot");
  const RuntimeSlot &slot =
      runtimeByKind.find(kind)->second.slots[slotIndexBySpawn.lookup(callOp)];
  MLIRContext *ctx = module.getContext();
  auto implSym = FlatSymbolRefAttr::get(ctx, buildImplSymbolForKind(kind));

  OpBuilder b(callOp);
  Location loc = callOp.getLoc();
  Value funcRef = wami::RefFuncOp::create(
      b, loc, wami::FuncRefType::get(ctx, implSym), implSym);
  Value cont = wami::ContNewOp::create(
      b, loc, wami::ContType::get(ctx, slot.srcContType, /*nullable=*/false),
      funcRef, slot.srcContType);
  if (callOp.getNumOperands() > 0)
    cont = wami::ContBindOp::create(
        b, loc,
        wami::ContType::get(ctx, slot.resumeContType, /*nullable=*/false), cont,
        callOp.getOperands(), slot.srcContType, slot.resumeContType);

  Value ready = createSlotStateConst(b, loc, SlotState::Ready);
  wasmssa::GlobalSetOp::create(b, loc, slot.contGlobal, cont);
  wasmssa::GlobalSetOp::create(b, loc, slot.stateGlobal, ready);
  callOp.getResult(0).replaceAllUsesWith(createHandleConst(b, loc, slot));
}

LogicalResult CoroWAMILowering::lowerResume(wasmssa::FuncCallOp callOp,
                                            StringRef kind) {
  if (callOp.getNumOperands() < 1)
    return callOp.emitError("coro.resume.* requires a handle operand");
  if (!callOp.getOperand(0).getType().isInteger(64))
    return callOp.emitError("coro.resume.* handle operand must be i64");
  if (callOp.getNumResults() < 2 ||
      !callOp.getResult(0).getType().isInteger(64) ||
      !callOp.getResult(1).getType().isInteger(32))
    return callOp.emitError("coro.resume.* lowered signature must be "
                            "(i64, i32, payload...)");

  KindRuntime *runtime = lookupKindRuntimeOrEmit(callOp, kind);
  if (!runtime)
    return failure();
  const RuntimeSlot &signature = runtime->signature();
  if (!llvm::equal(llvm::drop_begin(callOp.getOperandTypes()),
                   signature.resumeArgTypes))
    return callOp.emitError(
        "resume argument types do not match continuation type");
  if (!llvm::equal(llvm::drop_begin(callOp.getResultTypes(), 2),
                   signature.payloadTypes))
    return callOp.emitError(
        "resume payload result types do not match implementation");

  if (runtime->singleSlotContHelperSym)
    lowerResumeSingleSlot(callOp, *runtime);
  else
    lowerResumeMultiSlot(callOp, *runtime);
  return success();
}

LogicalResult CoroWAMILowering::lowerYield(wasmssa::FuncCallOp callOp,
                                           StringRef kind) {
  if (!llvm::equal(callOp.getOperandTypes(),
                   implFuncs.lookup(kind).getFunctionType().getResults()))
    return callOp.emitError(
        "yield payload types must match resume payload types");
  auto *runtimeIt = runtimeByKind.find(kind);
  bool isSpawned = runtimeIt != runtimeByKind.end();
  if (isSpawned && !llvm::equal(callOp.getResultTypes(),
                                runtimeIt->second.signature().resumeArgTypes))
    return callOp.emitError(
        "yield result types must match resume argument types");

  FailureOr<FlatSymbolRefAttr> tagSym =
      isSpawned ? runtimeIt->second.tagSym
                : ensureKindTag(kind, callOp.getOperandTypes(),
                                callOp.getResultTypes());
  if (failed(tagSym))
    return failure();

  OpBuilder b(callOp);
  auto suspendOp =
      wami::SuspendOp::create(b, callOp.getLoc(), callOp.getResultTypes(),
                              *tagSym, callOp.getOperands());
  callOp.replaceAllUsesWith(suspendOp->getResults());
  return success();
}

LogicalResult CoroWAMILowering::lowerCancel(wasmssa::FuncCallOp callOp,
                                            StringRef kind) {
  if (callOp.getNumOperands() != 1 ||
      !callOp.getOperand(0).getType().isInteger(64) ||
      callOp.getNumResults() != 0)
    return callOp.emitError("coro.cancel.* must have type (i64) -> ()");
  KindRuntime *runtime = lookupKindRuntimeOrEmit(callOp, kind);
  if (!runtime)
    return failure();

  OpBuilder b(callOp);
  Location loc = callOp.getLoc();
  Value state = selectSlotState(b, loc, callOp.getOperand(0), runtime->slots);
  emitIsReadyOrTrapIfEmpty(b, loc, state);
  Value nullCont = wami::RefNullOp::create(
      b, loc, runtime->signature().getNullableContType());
  Value canceled = createSlotStateConst(b, loc, SlotState::Canceled);
  for (const RuntimeSlot &slot : runtime->slots) {
    Value match = emitHandleMatches(b, loc, callOp.getOperand(0), slot);
    Value oldState = loadSlotState(b, loc, slot);
    Value oldCont = loadSlotCont(b, loc, slot);
    Value newState = createSelect(b, loc, canceled, oldState, match);
    Value newCont = createSelect(b, loc, nullCont, oldCont, match);
    wasmssa::GlobalSetOp::create(b, loc, slot.stateGlobal, newState);
    wasmssa::GlobalSetOp::create(b, loc, slot.contGlobal, newCont);
  }
  return success();
}

LogicalResult CoroWAMILowering::lowerIsDone(wasmssa::FuncCallOp callOp,
                                            StringRef kind) {
  if (callOp.getNumOperands() != 1 ||
      !callOp.getOperand(0).getType().isInteger(64) ||
      callOp.getNumResults() != 1 ||
      !callOp.getResult(0).getType().isInteger(32))
    return callOp.emitError(
        "coro.is_done.* lowered signature must be (i64) -> i32");
  KindRuntime *runtime = lookupKindRuntimeOrEmit(callOp, kind);
  if (!runtime)
    return failure();

  OpBuilder b(callOp);
  Location loc = callOp.getLoc();
  Value state = selectSlotState(b, loc, callOp.getOperand(0), runtime->slots);
  Value isReady = emitIsReadyOrTrapIfEmpty(b, loc, state);
  Value done = wasmssa::EqzOp::create(b, loc, b.getI32Type(), isReady);
  callOp.getResult(0).replaceAllUsesWith(done);
  return success();
}

LogicalResult
CoroWAMILowering::lowerIntrinsicCalls(ArrayRef<IntrinsicCall> calls) {
  bool anyLoweringFailed = false;
  for (auto [callOp, intrinsic] : calls) {
    LogicalResult result = success();
    switch (intrinsic.op) {
    case CoroIntrinsicOp::Spawn:
      lowerSpawn(callOp, intrinsic.kind);
      break;
    case CoroIntrinsicOp::Resume:
      result = lowerResume(callOp, intrinsic.kind);
      break;
    case CoroIntrinsicOp::Yield:
      result = lowerYield(callOp, intrinsic.kind);
      break;
    case CoroIntrinsicOp::Cancel:
      result = lowerCancel(callOp, intrinsic.kind);
      break;
    case CoroIntrinsicOp::IsDone:
      result = lowerIsDone(callOp, intrinsic.kind);
      break;
    }
    anyLoweringFailed |= failed(result);
  }
  return failure(anyLoweringFailed);
}

static void eraseUnusedIntrinsicImports(ModuleOp module) {
  for (wasmssa::FuncImportOp importOp :
       llvm::make_early_inc_range(module.getOps<wasmssa::FuncImportOp>())) {
    if (isCoroIntrinsicSymbol(importOp.getSymName()) &&
        SymbolTable::symbolKnownUseEmpty(importOp, module))
      importOp.erase();
  }
}

namespace {
struct CoroToWAMI final : impl::CoroToWAMIBase<CoroToWAMI> {
  using CoroToWAMIBase::CoroToWAMIBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    llvm::StringMap<wasmssa::FuncOp> implFuncs;
    for (wasmssa::FuncOp funcOp : module.getOps<wasmssa::FuncOp>()) {
      if (auto kind = getCoroImplKind(funcOp.getSymName()))
        implFuncs[*kind] = funcOp;
    }

    SmallVector<CoroWAMILowering::IntrinsicCall> intrinsicCalls;
    module.walk([&](wasmssa::FuncCallOp callOp) {
      if (auto intrinsic = getCalledCoroIntrinsic(callOp))
        intrinsicCalls.emplace_back(callOp, *intrinsic);
    });

    CoroWAMILowering lowering(module, std::move(implFuncs));
    if (failed(lowering.allocateRuntimeSlots(intrinsicCalls)) ||
        failed(lowering.materializeKindRuntimes()) ||
        failed(lowering.lowerIntrinsicCalls(intrinsicCalls)))
      return signalPassFailure();

    for (auto [callOp, intrinsic] : intrinsicCalls)
      callOp.erase();
    eraseUnusedIntrinsicImports(module);
  }
};
} // namespace

} // namespace mlir::coro
