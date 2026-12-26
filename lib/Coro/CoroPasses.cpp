//===- CoroPasses.cpp - Coro passes ------------------------------*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements passes for the coroutine intrinsic ABI.
//
//===----------------------------------------------------------------------===//

#include "Coro/CoroPasses.h"
#include "WAMI/WAMIDialect.h"
#include "WAMI/WAMIOps.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/Twine.h"

#include <optional>
#include <string>

namespace mlir::coro {

#define GEN_PASS_DEF_COROVERIFYINTRINSICS
#define GEN_PASS_DEF_CORONORMALIZE
#define GEN_PASS_DEF_COROTOWAMI
#define GEN_PASS_DEF_COROTOLLVM
#include "Coro/CoroPasses.h.inc"

namespace {

enum class CoroIntrinsicOp {
  Spawn,
  Resume,
  Yield,
  IsDone,
  Cancel,
};

struct CoroIntrinsicRef {
  CoroIntrinsicOp op;
  StringRef kind;
};

struct KindUsage {
  SmallVector<Type> spawnArgTypes;
  SmallVector<Type> resumeArgTypes;
  SmallVector<Type> resumePayloadTypes;
};

constexpr StringLiteral implSymbolPrefix("coro.impl.");

/// Parses `coro.<op>.<kind>`.
static std::optional<CoroIntrinsicRef> parseCoroIntrinsicName(StringRef name) {
  if (!name.consume_front("coro."))
    return std::nullopt;
  auto [opName, kind] = name.split('.');
  if (kind.empty())
    return std::nullopt;
  auto op = llvm::StringSwitch<std::optional<CoroIntrinsicOp>>(opName)
                .Case("spawn", CoroIntrinsicOp::Spawn)
                .Case("resume", CoroIntrinsicOp::Resume)
                .Case("yield", CoroIntrinsicOp::Yield)
                .Case("is_done", CoroIntrinsicOp::IsDone)
                .Case("cancel", CoroIntrinsicOp::Cancel)
                .Default(std::nullopt);
  if (!op)
    return std::nullopt;
  return CoroIntrinsicRef{*op, kind};
}

static bool isCoroIntrinsicSymbol(StringRef name) {
  return parseCoroIntrinsicName(name).has_value();
}

/// Returns the intrinsic a direct call refers to, if any.
template <typename CallOpT>
static std::optional<CoroIntrinsicRef> getCalledCoroIntrinsic(CallOpT callOp) {
  FlatSymbolRefAttr callee = callOp.getCalleeAttr();
  return callee ? parseCoroIntrinsicName(callee.getValue()) : std::nullopt;
}

/// Returns `<kind>` if `symName` is `coro.impl.<kind>`.
static std::optional<StringRef> getCoroImplKind(StringRef symName) {
  if (!symName.consume_front(implSymbolPrefix))
    return std::nullopt;
  return symName;
}

static std::string buildImplSymbolForKind(StringRef kind) {
  return (implSymbolPrefix + kind).str();
}

static std::string sanitizeSymbolPiece(StringRef raw) {
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  if (out.empty())
    out = "anon";
  return out;
}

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

//===----------------------------------------------------------------------===//
// CoroVerifyIntrinsics Pass
//===----------------------------------------------------------------------===//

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

//===----------------------------------------------------------------------===//
// CoroNormalize Pass
//===----------------------------------------------------------------------===//

class CoroNormalize : public impl::CoroNormalizeBase<CoroNormalize> {
public:
  using impl::CoroNormalizeBase<CoroNormalize>::CoroNormalizeBase;

  void runOnOperation() final {
    for (func::FuncOp funcOp : getOperation().getOps<func::FuncOp>()) {
      if (!isCoroIntrinsicSymbol(funcOp.getSymName()))
        continue;
      if (!funcOp.isDeclaration()) {
        funcOp.emitError("coro intrinsic symbols must be declarations");
        return signalPassFailure();
      }
      funcOp.setVisibility(SymbolTable::Visibility::Private);
    }
  }
};

//===----------------------------------------------------------------------===//
// CoroToWAMI Pass
//===----------------------------------------------------------------------===//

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

  /// The resume signature and continuation type shared by all slots.
  const RuntimeSlot &signature() const { return slots.front(); }
};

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

static FailureOr<FlatSymbolRefAttr>
ensureWamiTag(ModuleOp module, Operation *diagOp, StringRef symName,
              FunctionType tagType, OpBuilder &moduleBuilder) {
  auto existing = lookupExistingSymbol<wami::TagOp>(module, diagOp, symName);
  if (failed(existing))
    return failure();
  if (!*existing)
    wami::TagOp::create(moduleBuilder, diagOp->getLoc(), symName, tagType,
                        /*export_name=*/nullptr);
  else if (existing->getType() != tagType)
    return diagOp->emitError("symbol @")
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
  std::string symSuffix =
      (sanitizeSymbolPiece(kind) + "_b" + Twine(boundPrefix)).str();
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

/// Ensures `coro.rt.resume.<kind>(cont, resume args...) -> (done, next cont,
/// payloads...)`, which resumes `cont` until it yields or returns.
static FailureOr<FlatSymbolRefAttr>
ensureCoroResumeHelper(ModuleOp module, Operation *diagOp, StringRef kind,
                       const RuntimeSlot &signature, FlatSymbolRefAttr tagSym,
                       OpBuilder &moduleBuilder) {
  MLIRContext *ctx = module.getContext();
  Location loc = diagOp->getLoc();
  ArrayRef<Type> payloadTypes = signature.payloadTypes;
  Type contNullableType = signature.getNullableContType();

  SmallVector<Type> helperInputs{contNullableType};
  llvm::append_range(helperInputs, signature.resumeArgTypes);
  SmallVector<Type> helperResults{moduleBuilder.getI32Type(), contNullableType};
  llvm::append_range(helperResults, payloadTypes);
  auto helperType = FunctionType::get(ctx, helperInputs, helperResults);

  std::string helperSym = "coro.rt.resume." + sanitizeSymbolPiece(kind);
  auto existing =
      lookupExistingSymbol<wasmssa::FuncOp>(module, diagOp, helperSym);
  if (failed(existing))
    return failure();
  if (*existing) {
    if (existing->getFunctionType() != helperType)
      return diagOp->emitError("symbol @")
             << helperSym << " has mismatched helper signature";
    return FlatSymbolRefAttr::get(ctx, helperSym);
  }

  auto helperFunc =
      wasmssa::FuncOp::create(moduleBuilder, loc, helperSym, helperType);
  Block *entry = helperFunc.addEntryBlock();
  OpBuilder entryBuilder = OpBuilder::atBlockBegin(entry);
  SmallVector<Value> helperArgs;
  for (BlockArgument argRef : entry->getArguments())
    helperArgs.push_back(
        wasmssa::LocalGetOp::create(entryBuilder, loc, argRef));

  Block *onSuspend = &helperFunc.getBody().emplaceBlock();
  for (Type payloadType : payloadTypes)
    onSuspend->addArgument(payloadType, loc);
  onSuspend->addArgument(contNullableType, loc);

  auto blockOp =
      wasmssa::BlockOp::create(entryBuilder, loc, ValueRange(), onSuspend);
  OpBuilder resumeBuilder =
      OpBuilder::atBlockBegin(&blockOp.getBody().emplaceBlock());
  ArrayAttr handlers =
      ArrayAttr::get(ctx, {wami::OnLabelHandlerAttr::get(ctx, tagSym, 0)});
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

  return FlatSymbolRefAttr::get(ctx, helperSym);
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

/// Avoids reference-typed select materialization so runtimes without
/// ref-select support can execute coroutines that have a single spawn site.
static void lowerResumeSingleSlot(wasmssa::FuncCallOp callOp,
                                  const KindRuntime &runtime) {
  OpBuilder b(callOp);
  Location loc = callOp.getLoc();
  const RuntimeSlot &slot = runtime.slots.front();
  Value oldCont = loadSlotCont(b, loc, slot);
  // This load is dead; it is kept so that the emitted module stays the same.
  loadSlotState(b, loc, slot);
  wasmssa::FuncCallOp helperCall =
      emitResumeHelperCall(b, callOp, runtime, oldCont);
  Value ready = createSlotStateConst(b, loc, SlotState::Ready);
  Value doneState = createSlotStateConst(b, loc, SlotState::Done);
  Value resumedState =
      createSelect(b, loc, doneState, ready, helperCall.getResult(0));
  wasmssa::GlobalSetOp::create(b, loc, slot.stateGlobal, resumedState);
  wasmssa::GlobalSetOp::create(b, loc, slot.contGlobal,
                               helperCall.getResult(1));
  replaceResumeResults(callOp, helperCall);
}

/// Stops after selecting the slot if `selectOnly` is set.
static void lowerResumeMultiSlot(wasmssa::FuncCallOp callOp,
                                 const KindRuntime &runtime, bool selectOnly) {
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
  if (selectOnly)
    return;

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

static Type parseWamiTypeOrEmit(Operation *at, const Twine &typeText) {
  std::string text = typeText.str();
  Type parsed = mlir::parseType(text, at->getContext());
  if (!parsed)
    at->emitError("failed to parse generated WAMI type: ") << text;
  return parsed;
}

/// Lowers the coro intrinsic calls of one module onto per-spawn-site runtime
/// slots and per-kind WAMI stack-switching symbols.
class CoroWAMILowering {
public:
  explicit CoroWAMILowering(ModuleOp module)
      : module(module), moduleBuilder(module.getContext()) {
    moduleBuilder.setInsertionPointToStart(module.getBody());
  }

  LogicalResult allocateRuntimeSlot(wasmssa::FuncCallOp spawnOp,
                                    StringRef kind);
  LogicalResult materializeKindRuntime(StringRef kind, KindRuntime &runtime);
  void lowerIntrinsicCall(wasmssa::FuncCallOp callOp,
                          const CoroIntrinsicRef &intrinsic);

  ModuleOp module;
  OpBuilder moduleBuilder;
  llvm::StringMap<wasmssa::FuncOp> implFuncs;
  llvm::StringMap<KindRuntime> runtimeByKind;
  /// Once a call failed to lower, the module is going to be discarded: later
  /// calls are still checked, but multi-slot resume and is_done lowering stop
  /// midway. Where they stop determines the SSA names printed in the notes of
  /// later diagnostics.
  bool anyLoweringFailed = false;

private:
  KindRuntime *lookupKindRuntimeOrEmit(wasmssa::FuncCallOp callOp,
                                       StringRef kind);
  LogicalResult lowerSpawn(wasmssa::FuncCallOp callOp, StringRef kind);
  LogicalResult lowerResume(wasmssa::FuncCallOp callOp, StringRef kind);
  LogicalResult lowerYield(wasmssa::FuncCallOp callOp, StringRef kind);
  LogicalResult lowerCancel(wasmssa::FuncCallOp callOp, StringRef kind);
  LogicalResult lowerIsDone(wasmssa::FuncCallOp callOp, StringRef kind);

  llvm::DenseMap<Operation *, unsigned> slotIndexBySpawn;
  int64_t nextHandleId = 1;
};

LogicalResult CoroWAMILowering::allocateRuntimeSlot(wasmssa::FuncCallOp spawnOp,
                                                    StringRef kind) {
  if (spawnOp.getNumResults() != 1 ||
      !spawnOp.getResult(0).getType().isInteger(64))
    return spawnOp.emitError("coro.spawn.* must return a single i64 handle");

  auto implIt = implFuncs.find(kind);
  if (implIt == implFuncs.end())
    return spawnOp.emitError("missing implementation symbol @")
           << buildImplSymbolForKind(kind);

  FunctionType implType = implIt->second.getFunctionType();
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

  std::string slotStem =
      ("coro_slot_" + sanitizeSymbolPiece(kind) + "_" + Twine(slot.handleId))
          .str();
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

  auto tagType = FunctionType::get(module.getContext(), signature.payloadTypes,
                                   signature.resumeArgTypes);
  FailureOr<FlatSymbolRefAttr> tagSym =
      ensureWamiTag(module, module, "coro_tag_" + sanitizeSymbolPiece(kind),
                    tagType, moduleBuilder);
  if (failed(tagSym))
    return failure();
  FailureOr<FlatSymbolRefAttr> helperSym = ensureCoroResumeHelper(
      module, module, kind, signature, *tagSym, moduleBuilder);
  if (failed(helperSym))
    return failure();
  runtime.tagSym = *tagSym;
  runtime.helperSym = *helperSym;
  return success();
}

KindRuntime *
CoroWAMILowering::lookupKindRuntimeOrEmit(wasmssa::FuncCallOp callOp,
                                          StringRef kind) {
  auto it = runtimeByKind.find(kind);
  if (it != runtimeByKind.end())
    return &it->second;
  callOp.emitError("missing runtime state for kind '") << kind << "'";
  return nullptr;
}

LogicalResult CoroWAMILowering::lowerSpawn(wasmssa::FuncCallOp callOp,
                                           StringRef kind) {
  assert(slotIndexBySpawn.contains(callOp) && "spawn has no runtime slot");
  const RuntimeSlot &slot =
      runtimeByKind.find(kind)->second.slots[slotIndexBySpawn.lookup(callOp)];
  MLIRContext *ctx = module.getContext();
  std::string implSym = buildImplSymbolForKind(kind);
  Type funcrefType =
      parseWamiTypeOrEmit(callOp, "!wami.funcref<@" + implSym + ">");
  if (!funcrefType)
    return failure();

  OpBuilder b(callOp);
  Location loc = callOp.getLoc();
  Value funcRef = wami::RefFuncOp::create(b, loc, funcrefType, implSym);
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
  return success();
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

  if (runtime->slots.size() == 1)
    lowerResumeSingleSlot(callOp, *runtime);
  else
    lowerResumeMultiSlot(callOp, *runtime, /*selectOnly=*/anyLoweringFailed);
  return success();
}

LogicalResult CoroWAMILowering::lowerYield(wasmssa::FuncCallOp callOp,
                                           StringRef kind) {
  auto runtimeIt = runtimeByKind.find(kind);
  if (runtimeIt == runtimeByKind.end())
    return callOp.emitError("missing runtime kind info for coro.yield.")
           << kind;
  const KindRuntime &runtime = runtimeIt->second;
  if (!llvm::equal(callOp.getOperandTypes(), runtime.signature().payloadTypes))
    return callOp.emitError(
        "yield payload types must match resume payload types");
  if (!llvm::equal(callOp.getResultTypes(), runtime.signature().resumeArgTypes))
    return callOp.emitError(
        "yield result types must match resume argument types");

  OpBuilder b(callOp);
  auto suspendOp =
      wami::SuspendOp::create(b, callOp.getLoc(), callOp.getResultTypes(),
                              runtime.tagSym, callOp.getOperands());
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
  Value selectedState = createSlotStateConst(b, loc, SlotState::Empty);
  for (const RuntimeSlot &slot : runtime->slots) {
    Value match = emitHandleMatches(b, loc, callOp.getOperand(0), slot);
    selectedState =
        createSelect(b, loc, loadSlotState(b, loc, slot), selectedState, match);
  }
  if (anyLoweringFailed)
    return success();
  Value ready = createSlotStateConst(b, loc, SlotState::Ready);
  Value isReady =
      wasmssa::EqOp::create(b, loc, b.getI32Type(), selectedState, ready);
  Value done = wasmssa::EqzOp::create(b, loc, b.getI32Type(), isReady);
  callOp.getResult(0).replaceAllUsesWith(done);
  return success();
}

void CoroWAMILowering::lowerIntrinsicCall(wasmssa::FuncCallOp callOp,
                                          const CoroIntrinsicRef &intrinsic) {
  LogicalResult result = success();
  switch (intrinsic.op) {
  case CoroIntrinsicOp::Spawn:
    result = lowerSpawn(callOp, intrinsic.kind);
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

static void eraseUnusedCoroImports(ModuleOp module) {
  llvm::StringSet<> usedCallees;
  module.walk([&](wasmssa::FuncCallOp callOp) {
    usedCallees.insert(callOp.getCallee());
  });
  for (wasmssa::FuncImportOp importOp :
       llvm::make_early_inc_range(module.getOps<wasmssa::FuncImportOp>())) {
    if (importOp.getSymName().starts_with("coro.") &&
        !usedCallees.contains(importOp.getSymName()))
      importOp.erase();
  }
}

class CoroToWAMI : public impl::CoroToWAMIBase<CoroToWAMI> {
public:
  using impl::CoroToWAMIBase<CoroToWAMI>::CoroToWAMIBase;

  void runOnOperation() final {
    ModuleOp module = getOperation();
    CoroWAMILowering lowering(module);
    for (wasmssa::FuncOp funcOp : module.getOps<wasmssa::FuncOp>()) {
      if (auto kind = getCoroImplKind(funcOp.getSymName()))
        lowering.implFuncs[*kind] = funcOp;
    }
    if (lowering.implFuncs.empty())
      return;

    SmallVector<std::pair<wasmssa::FuncCallOp, CoroIntrinsicRef>>
        intrinsicCalls;
    module.walk([&](wasmssa::FuncCallOp callOp) {
      if (auto intrinsic = getCalledCoroIntrinsic(callOp))
        intrinsicCalls.emplace_back(callOp, *intrinsic);
    });

    for (auto [callOp, intrinsic] : intrinsicCalls) {
      if (intrinsic.op == CoroIntrinsicOp::Spawn &&
          failed(lowering.allocateRuntimeSlot(callOp, intrinsic.kind)))
        return signalPassFailure();
    }
    for (auto &[kind, runtime] : lowering.runtimeByKind) {
      if (failed(lowering.materializeKindRuntime(kind, runtime)))
        return signalPassFailure();
    }

    for (auto [callOp, intrinsic] : intrinsicCalls)
      lowering.lowerIntrinsicCall(callOp, intrinsic);
    if (lowering.anyLoweringFailed)
      return signalPassFailure();

    for (auto [callOp, intrinsic] : intrinsicCalls)
      callOp.erase();
    eraseUnusedCoroImports(module);
  }
};

//===----------------------------------------------------------------------===//
// CoroToLLVM Pass
//===----------------------------------------------------------------------===//

struct CoroLLVMRuntimeDecls {
  LLVM::LLVMFuncOp mallocFn;
  LLVM::LLVMFuncOp freeFn;
  LLVM::LLVMFuncOp trapFn;
  LLVM::LLVMFuncOp coroSizeFn;
  LLVM::LLVMFuncOp coroResumeFn;
  LLVM::LLVMFuncOp coroDestroyFn;
};

struct CoroLLVMKindInfo {
  std::string kind;
  LLVM::LLVMFuncOp spawnDecl;
  LLVM::LLVMFuncOp resumeDecl;
  LLVM::LLVMFuncOp isDoneDecl;
  LLVM::LLVMFuncOp cancelDecl;
  LLVM::LLVMFuncOp yieldDecl;
  LLVM::LLVMFuncOp implFunc;

  SmallVector<Type> spawnArgTypes;
  SmallVector<Type> resumeArgTypes;
  SmallVector<Type> payloadTypes;
  Type implPayloadPackedType;
  Type yieldResumePackedType;
  LLVM::LLVMStructType runtimeType;

  unsigned magicField = 0;
  unsigned doneField = 1;
  unsigned frameField = 2;
  unsigned spawnBase = 3;
  unsigned resumeBase = 3;
  unsigned payloadBase = 3;
  uint64_t magic = 0;
  bool hasYield = false;

  std::string spawnHelperSym;
  std::string resumeHelperSym;
  std::string isDoneHelperSym;
  std::string cancelHelperSym;
};

static Value createLLVMConstI1(OpBuilder &b, Location loc, bool value) {
  return LLVM::ConstantOp::create(b, loc, b.getI1Type(), b.getBoolAttr(value));
}

static Value createLLVMConstI32(OpBuilder &b, Location loc, int32_t value) {
  return LLVM::ConstantOp::create(b, loc, b.getI32Type(),
                                  b.getI32IntegerAttr(value));
}

static Value createLLVMConstU64(OpBuilder &b, Location loc, uint64_t value) {
  return LLVM::ConstantOp::create(
      b, loc, b.getI64Type(),
      b.getIntegerAttr(b.getI64Type(), APInt(/*numBits=*/64, value)));
}

static Value createLLVMNullPtr(OpBuilder &b, Location loc) {
  return LLVM::ZeroOp::create(b, loc,
                              LLVM::LLVMPointerType::get(b.getContext()));
}

static Value createRuntimeFieldPtr(OpBuilder &b, Location loc, Value rtPtr,
                                   LLVM::LLVMStructType runtimeTy,
                                   unsigned fieldIndex) {
  auto ptrTy = LLVM::LLVMPointerType::get(b.getContext());
  return LLVM::GEPOp::create(
      b, loc, ptrTy, runtimeTy, rtPtr,
      ArrayRef<LLVM::GEPArg>{0, static_cast<int32_t>(fieldIndex)});
}

static Value loadRuntimeField(OpBuilder &b, Location loc, Value rtPtr,
                              LLVM::LLVMStructType runtimeTy, Type fieldTy,
                              unsigned fieldIndex) {
  Value fieldPtr = createRuntimeFieldPtr(b, loc, rtPtr, runtimeTy, fieldIndex);
  return LLVM::LoadOp::create(b, loc, fieldTy, fieldPtr);
}

static void storeRuntimeField(OpBuilder &b, Location loc, Value rtPtr,
                              LLVM::LLVMStructType runtimeTy, unsigned fieldIdx,
                              Value value) {
  Value fieldPtr = createRuntimeFieldPtr(b, loc, rtPtr, runtimeTy, fieldIdx);
  LLVM::StoreOp::create(b, loc, value, fieldPtr);
}

static Type getPackedLLVMTypeForValues(MLIRContext *ctx,
                                       ArrayRef<Type> values) {
  if (values.empty())
    return LLVM::LLVMVoidType::get(ctx);
  if (values.size() == 1)
    return values.front();
  return LLVM::LLVMStructType::getLiteral(ctx, values);
}

static Value packLLVMValues(OpBuilder &b, Location loc, Type packedType,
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

static SmallVector<Value> unpackLLVMValues(OpBuilder &b, Location loc,
                                           Value packed,
                                           ArrayRef<Type> unpackedTypes) {
  SmallVector<Value> out;
  if (unpackedTypes.empty())
    return out;
  if (unpackedTypes.size() == 1) {
    out.push_back(packed);
    return out;
  }
  out.reserve(unpackedTypes.size());
  for (auto [idx, ty] : llvm::enumerate(unpackedTypes))
    out.push_back(LLVM::ExtractValueOp::create(b, loc, ty, packed, idx));
  return out;
}

static Value buildResumeTupleValue(OpBuilder &b, Location loc, Type tupleTy,
                                   Value handle, Value done,
                                   ArrayRef<Value> payloads) {
  auto structTy = dyn_cast<LLVM::LLVMStructType>(tupleTy);
  if (!structTy)
    return Value();

  Value tuple = LLVM::UndefOp::create(b, loc, tupleTy);
  tuple =
      LLVM::InsertValueOp::create(b, loc, tuple, handle, ArrayRef<int64_t>{0});
  tuple =
      LLVM::InsertValueOp::create(b, loc, tuple, done, ArrayRef<int64_t>{1});
  for (auto [idx, payload] : llvm::enumerate(payloads))
    tuple = LLVM::InsertValueOp::create(
        b, loc, tuple, payload,
        ArrayRef<int64_t>{static_cast<int64_t>(idx) + 2});
  return tuple;
}

static FailureOr<LLVM::LLVMFuncOp>
ensureLLVMFunctionDecl(ModuleOp module, Operation *diagOp, StringRef symName,
                       LLVM::LLVMFunctionType type, OpBuilder &moduleBuilder,
                       bool isExternal, bool makePrivate = false) {
  if (auto existing = module.lookupSymbol<LLVM::LLVMFuncOp>(symName)) {
    if (existing.getFunctionType() != type)
      return diagOp->emitError("symbol @")
             << symName << " exists with mismatched LLVM function type";
    return existing;
  }

  auto fn =
      LLVM::LLVMFuncOp::create(moduleBuilder, diagOp->getLoc(), symName, type);
  if (isExternal)
    fn.setLinkage(LLVM::Linkage::External);
  if (makePrivate)
    fn.setPrivate();
  return fn;
}

static FailureOr<CoroLLVMRuntimeDecls>
ensureCoroLLVMRuntimeDecls(ModuleOp module, Operation *diagOp,
                           OpBuilder &moduleBuilder) {
  MLIRContext *ctx = module.getContext();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto i32Ty = IntegerType::get(ctx, 32);
  auto voidTy = LLVM::LLVMVoidType::get(ctx);

  CoroLLVMRuntimeDecls decls;

  auto mallocTy = LLVM::LLVMFunctionType::get(ptrTy, {i32Ty}, false);
  auto freeTy = LLVM::LLVMFunctionType::get(voidTy, {ptrTy}, false);
  auto trapTy = LLVM::LLVMFunctionType::get(voidTy, {}, false);
  auto coroSizeTy = LLVM::LLVMFunctionType::get(i32Ty, {}, false);
  auto coroResumeTy = LLVM::LLVMFunctionType::get(voidTy, {ptrTy}, false);
  auto coroDestroyTy = LLVM::LLVMFunctionType::get(voidTy, {ptrTy}, false);

  auto mallocFn = ensureLLVMFunctionDecl(
      module, diagOp, "coro.rt.llvm.alloc", mallocTy, moduleBuilder,
      /*isExternal=*/false, /*makePrivate=*/true);
  auto freeFn = ensureLLVMFunctionDecl(
      module, diagOp, "coro.rt.llvm.free", freeTy, moduleBuilder,
      /*isExternal=*/false, /*makePrivate=*/true);
  auto trapFn =
      ensureLLVMFunctionDecl(module, diagOp, "llvm.trap", trapTy, moduleBuilder,
                             /*isExternal=*/true);
  auto coroSizeFn = ensureLLVMFunctionDecl(module, diagOp, "llvm.coro.size.i32",
                                           coroSizeTy, moduleBuilder,
                                           /*isExternal=*/true);
  auto coroResumeFn = ensureLLVMFunctionDecl(module, diagOp, "llvm.coro.resume",
                                             coroResumeTy, moduleBuilder,
                                             /*isExternal=*/true);
  auto coroDestroyFn = ensureLLVMFunctionDecl(
      module, diagOp, "llvm.coro.destroy", coroDestroyTy, moduleBuilder,
      /*isExternal=*/true);

  if (failed(mallocFn) || failed(freeFn) || failed(trapFn) ||
      failed(coroSizeFn) || failed(coroResumeFn) || failed(coroDestroyFn))
    return failure();

  // Internal bump allocator state used to avoid host malloc/free imports.
  constexpr const char *heapGlobalSym = "coro.rt.llvm.heap_ptr";
  LLVM::GlobalOp heapGlobal =
      module.lookupSymbol<LLVM::GlobalOp>(heapGlobalSym);
  if (!heapGlobal) {
    heapGlobal = LLVM::GlobalOp::create(
        moduleBuilder, diagOp->getLoc(), i32Ty,
        /*isConstant=*/false, LLVM::Linkage::Internal, heapGlobalSym,
        moduleBuilder.getI32IntegerAttr(70000), /*alignment=*/0,
        /*addrSpace=*/0);
  } else if (heapGlobal.getGlobalType() != i32Ty || heapGlobal.getConstant()) {
    diagOp->emitError("existing @")
        << heapGlobalSym << " has incompatible type/constness";
    return failure();
  }

  if ((*mallocFn).empty()) {
    OpBuilder allocBuilder(ctx);
    Block *entry = (*mallocFn).addEntryBlock(allocBuilder);
    allocBuilder.setInsertionPointToStart(entry);
    Value heapAddr = LLVM::AddressOfOp::create(allocBuilder, diagOp->getLoc(),
                                               ptrTy, heapGlobal.getSymName());
    Value cur =
        LLVM::LoadOp::create(allocBuilder, diagOp->getLoc(), i32Ty, heapAddr);
    Value c7 = createLLVMConstI32(allocBuilder, diagOp->getLoc(), 7);
    Value cNeg8 = createLLVMConstI32(allocBuilder, diagOp->getLoc(), -8);
    Value curAligned = LLVM::AndOp::create(
        allocBuilder, diagOp->getLoc(),
        LLVM::AddOp::create(allocBuilder, diagOp->getLoc(), cur, c7), cNeg8);
    Value size = entry->getArgument(0);
    Value sizeAligned = LLVM::AndOp::create(
        allocBuilder, diagOp->getLoc(),
        LLVM::AddOp::create(allocBuilder, diagOp->getLoc(), size, c7), cNeg8);
    Value next = LLVM::AddOp::create(allocBuilder, diagOp->getLoc(), curAligned,
                                     sizeAligned);
    LLVM::StoreOp::create(allocBuilder, diagOp->getLoc(), next, heapAddr);
    Value ptr = LLVM::IntToPtrOp::create(allocBuilder, diagOp->getLoc(), ptrTy,
                                         curAligned);
    LLVM::ReturnOp::create(allocBuilder, diagOp->getLoc(), ptr);
  }

  if ((*freeFn).empty()) {
    OpBuilder freeBuilder(ctx);
    Block *entry = (*freeFn).addEntryBlock(freeBuilder);
    freeBuilder.setInsertionPointToStart(entry);
    LLVM::ReturnOp::create(freeBuilder, diagOp->getLoc(), ValueRange());
  }

  decls.mallocFn = *mallocFn;
  decls.freeFn = *freeFn;
  decls.trapFn = *trapFn;
  decls.coroSizeFn = *coroSizeFn;
  decls.coroResumeFn = *coroResumeFn;
  decls.coroDestroyFn = *coroDestroyFn;
  return decls;
}

static LogicalResult
decodeResumeSignature(Operation *diagOp, LLVM::LLVMFuncOp resumeDecl,
                      SmallVectorImpl<Type> &resumeArgTypes,
                      SmallVectorImpl<Type> &payloadTypes) {
  LLVM::LLVMFunctionType ty = resumeDecl.getFunctionType();
  ArrayRef<Type> params = ty.getParams();
  if (params.empty() || !params.front().isInteger(64))
    return diagOp->emitError(
        "coro.resume.* must have leading i64 handle parameter");
  resumeArgTypes.assign(params.begin() + 1, params.end());

  auto retStruct = dyn_cast<LLVM::LLVMStructType>(ty.getReturnType());
  if (!retStruct || retStruct.getBody().size() < 2)
    return diagOp->emitError(
        "coro.resume.* must return LLVM struct (i64, i1, payload...)");

  ArrayRef<Type> elems = retStruct.getBody();
  if (!elems[0].isInteger(64) || !elems[1].isInteger(1))
    return diagOp->emitError(
        "coro.resume.* result struct must start with (i64, i1)");

  payloadTypes.assign(elems.begin() + 2, elems.end());
  return success();
}

static void appendTrapBlock(LLVM::LLVMFuncOp helperFunc, Block *trapBlock,
                            const CoroLLVMRuntimeDecls &decls, Location loc) {
  OpBuilder tb = OpBuilder::atBlockBegin(trapBlock);
  LLVM::CallOp::create(tb, loc, TypeRange(), SymbolRefAttr::get(decls.trapFn),
                       ValueRange());
  LLVM::UnreachableOp::create(tb, loc);
}

class CoroToLLVM : public impl::CoroToLLVMBase<CoroToLLVM> {
public:
  using impl::CoroToLLVMBase<CoroToLLVM>::CoroToLLVMBase;

  void runOnOperation() final {
    ModuleOp module = getOperation();
    MLIRContext *ctx = module.getContext();
    auto ptrTy = LLVM::LLVMPointerType::get(ctx);

    if (module.getOps<LLVM::LLVMFuncOp>().empty()) {
      bool hasFuncCoro = false;
      for (func::FuncOp f : module.getOps<func::FuncOp>()) {
        if (isCoroIntrinsicSymbol(f.getSymName()) ||
            getCoroImplKind(f.getSymName())) {
          hasFuncCoro = true;
          break;
        }
      }
      if (hasFuncCoro) {
        module.emitError(
            "coro-to-llvm expects LLVM dialect input; run standard "
            "func/cf/scf/arithmetic-to-LLVM lowering first");
        signalPassFailure();
      }
      return;
    }

    llvm::StringMap<CoroLLVMKindInfo> infosByKind;
    for (LLVM::LLVMFuncOp fn : module.getOps<LLVM::LLVMFuncOp>()) {
      StringRef sym = fn.getSymName();
      if (auto kind = getCoroImplKind(sym)) {
        CoroLLVMKindInfo &info = infosByKind[*kind];
        info.kind = kind->str();
        info.implFunc = fn;
        continue;
      }

      auto intrinsic = parseCoroIntrinsicName(sym);
      if (!intrinsic)
        continue;
      CoroLLVMKindInfo &info = infosByKind[intrinsic->kind];
      info.kind = intrinsic->kind;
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

    if (infosByKind.empty())
      return;

    OpBuilder moduleBuilder(ctx);
    moduleBuilder.setInsertionPointToStart(module.getBody());

    FailureOr<CoroLLVMRuntimeDecls> runtimeDecls =
        ensureCoroLLVMRuntimeDecls(module, module, moduleBuilder);
    if (failed(runtimeDecls)) {
      signalPassFailure();
      return;
    }

    SmallVector<CoroLLVMKindInfo *> orderedKinds;
    orderedKinds.reserve(infosByKind.size());
    for (auto &it : infosByKind)
      orderedKinds.push_back(&it.second);

    llvm::sort(orderedKinds,
               [](const CoroLLVMKindInfo *a, const CoroLLVMKindInfo *b) {
                 return a->kind < b->kind;
               });

    bool passFailed = false;
    for (CoroLLVMKindInfo *info : orderedKinds) {
      if (!info->spawnDecl || !info->resumeDecl || !info->implFunc) {
        module.emitError(
            "coro-to-llvm requires @coro.spawn.<kind>, "
            "@coro.resume.<kind>, and @coro.impl.<kind> for kind '")
            << info->kind << "'";
        passFailed = true;
        break;
      }

      LLVM::LLVMFunctionType spawnTy = info->spawnDecl.getFunctionType();
      if (!spawnTy.getReturnType().isInteger(64)) {
        info->spawnDecl.emitError("coro.spawn.* must return i64");
        passFailed = true;
        break;
      }
      info->spawnArgTypes.assign(spawnTy.getParams().begin(),
                                 spawnTy.getParams().end());

      if (failed(decodeResumeSignature(info->resumeDecl, info->resumeDecl,
                                       info->resumeArgTypes,
                                       info->payloadTypes))) {
        passFailed = true;
        break;
      }

      info->implPayloadPackedType =
          info->implFunc.getFunctionType().getReturnType();
      info->yieldResumePackedType =
          getPackedLLVMTypeForValues(ctx, info->resumeArgTypes);

      Type expectedImplReturn =
          getPackedLLVMTypeForValues(ctx, info->payloadTypes);
      if (expectedImplReturn != info->implPayloadPackedType) {
        info->implFunc.emitError(
            "impl return type does not match payload type packing for kind '")
            << info->kind << "'";
        passFailed = true;
        break;
      }

      LLVM::LLVMFunctionType implTy = info->implFunc.getFunctionType();
      SmallVector<Type> expectedImplParams;
      expectedImplParams.append(info->spawnArgTypes.begin(),
                                info->spawnArgTypes.end());
      expectedImplParams.append(info->resumeArgTypes.begin(),
                                info->resumeArgTypes.end());
      if (!llvm::equal(implTy.getParams(), expectedImplParams)) {
        info->implFunc.emitError("impl parameter types must equal spawn args + "
                                 "resume args for kind '")
            << info->kind << "'";
        passFailed = true;
        break;
      }

      if (info->yieldDecl) {
        LLVM::LLVMFunctionType yieldTy = info->yieldDecl.getFunctionType();
        ArrayRef<Type> yieldParams = yieldTy.getParams();
        if (!llvm::equal(yieldParams, info->payloadTypes)) {
          info->yieldDecl.emitError(
              "coro.yield.* operand types must match payload types");
          passFailed = true;
          break;
        }
        if (yieldTy.getReturnType() != info->yieldResumePackedType) {
          info->yieldDecl.emitError("coro.yield.* result type must match "
                                    "packed resume argument type");
          passFailed = true;
          break;
        }
      }

      // Runtime object layout:
      // [0]=magic(i64), [1]=done(i1), [2]=frame(ptr),
      // [spawn args...], [resume args...], [payload...]
      SmallVector<Type> fields;
      fields.push_back(IntegerType::get(ctx, 64));
      fields.push_back(IntegerType::get(ctx, 1));
      fields.push_back(ptrTy);
      info->spawnBase = fields.size();
      fields.append(info->spawnArgTypes.begin(), info->spawnArgTypes.end());
      info->resumeBase = fields.size();
      fields.append(info->resumeArgTypes.begin(), info->resumeArgTypes.end());
      info->payloadBase = fields.size();
      fields.append(info->payloadTypes.begin(), info->payloadTypes.end());
      info->runtimeType = LLVM::LLVMStructType::getLiteral(ctx, fields);

      info->magic = static_cast<uint64_t>(llvm::hash_value(info->kind));
      if (info->magic == 0)
        info->magic = 1;

      std::string k = sanitizeSymbolPiece(info->kind);
      info->spawnHelperSym = ("coro.rt.llvm.spawn." + k);
      info->resumeHelperSym = ("coro.rt.llvm.resume." + k);
      info->isDoneHelperSym = ("coro.rt.llvm.is_done." + k);
      info->cancelHelperSym = ("coro.rt.llvm.cancel." + k);
    }

    if (passFailed) {
      signalPassFailure();
      return;
    }

    // 1) Rebuild implementation functions with runtime pointer argument and
    //    lower yield calls to llvm.coro suspend/resume logic.
    for (CoroLLVMKindInfo *info : orderedKinds) {
      LLVM::LLVMFuncOp implFn = info->implFunc;
      if (!implFn.use_empty()) {
        implFn.emitError("direct calls to @coro.impl.* are not supported in "
                         "coro-to-llvm; use coro intrinsics only");
        passFailed = true;
        break;
      }

      if (implFn.empty()) {
        implFn.emitError("coro implementation must have a body");
        passFailed = true;
        break;
      }

      LLVM::LLVMFunctionType oldTy = implFn.getFunctionType();
      SmallVector<Type> newParams(oldTy.getParams().begin(),
                                  oldTy.getParams().end());
      newParams.push_back(ptrTy);
      auto newTy = LLVM::LLVMFunctionType::get(oldTy.getReturnType(), newParams,
                                               oldTy.isVarArg());
      implFn.setFunctionType(newTy);
      Block &entry = implFn.getBody().front();
      BlockArgument rtArg = entry.addArgument(ptrTy, implFn.getLoc());
      SmallVector<LLVM::ReturnOp> originalReturns;
      implFn.walk(
          [&](LLVM::ReturnOp retOp) { originalReturns.push_back(retOp); });

      SmallVector<LLVM::CallOp> yields;
      implFn.walk([&](LLVM::CallOp callOp) {
        auto intrinsic = getCalledCoroIntrinsic(callOp);
        if (!intrinsic || intrinsic->op != CoroIntrinsicOp::Yield)
          return;
        if (intrinsic->kind != info->kind) {
          callOp.emitError("yield kind does not match impl kind");
          passFailed = true;
          return;
        }
        yields.push_back(callOp);
      });
      if (passFailed)
        break;

      info->hasYield = !yields.empty();

      Value coroId;
      Value coroHdl;
      Block *commonSuspendBlock = nullptr;
      if (info->hasYield) {
        implFn->setAttr(
            "passthrough",
            ArrayAttr::get(ctx, {StringAttr::get(ctx, "presplitcoroutine")}));

        OpBuilder eb = OpBuilder::atBlockBegin(&entry);
        Value zeroI32 = createLLVMConstI32(eb, implFn.getLoc(), 0);
        Value nullPtr = createLLVMNullPtr(eb, implFn.getLoc());
        coroId =
            LLVM::CoroIdOp::create(eb, implFn.getLoc(), TokenType::get(ctx),
                                   zeroI32, nullPtr, nullPtr, nullPtr)
                .getRes();
        Value frameSizeI32 =
            LLVM::CallOp::create(
                eb, implFn.getLoc(), TypeRange{eb.getI32Type()},
                SymbolRefAttr::get(runtimeDecls->coroSizeFn), ValueRange())
                .getResult();
        Value frameMem =
            LLVM::CallOp::create(eb, implFn.getLoc(), TypeRange{ptrTy},
                                 SymbolRefAttr::get(runtimeDecls->mallocFn),
                                 frameSizeI32)
                .getResult();
        coroHdl = LLVM::CoroBeginOp::create(eb, implFn.getLoc(), ptrTy, coroId,
                                            frameMem)
                      .getRes();
        storeRuntimeField(eb, implFn.getLoc(), rtArg, info->runtimeType,
                          info->frameField, coroHdl);

        // Use a single suspend-return block per coroutine impl so LLVM sees
        // exactly one fallthrough coro.end in the function.
        Region &r = implFn.getBody();
        commonSuspendBlock = new Block();
        r.push_back(commonSuspendBlock);
        OpBuilder sb = OpBuilder::atBlockBegin(commonSuspendBlock);
        Value noneToken = LLVM::NoneTokenOp::create(sb, implFn.getLoc());
        Value unwind = createLLVMConstI1(sb, implFn.getLoc(), false);
        LLVM::CoroEndOp::create(sb, implFn.getLoc(),
                                LLVM::LLVMVoidType::get(ctx), coroHdl, unwind,
                                noneToken);
        SmallVector<Value> rets;
        if (!isa<LLVM::LLVMVoidType>(info->implPayloadPackedType))
          rets.push_back(LLVM::UndefOp::create(sb, implFn.getLoc(),
                                               info->implPayloadPackedType));
        LLVM::ReturnOp::create(sb, implFn.getLoc(), rets);
      }

      // Rewrite each yield to real suspend/resume machinery.
      for (LLVM::CallOp yieldCall : yields) {
        if (!yieldCall || !yieldCall->getBlock())
          continue;

        Block *preBlock = yieldCall->getBlock();
        auto nextIt = std::next(Block::iterator(yieldCall));
        Block *contBlock = preBlock->splitBlock(nextIt);

        // Thread resumed value into continuation block.
        if (yieldCall.getNumResults() == 1)
          contBlock->addArgument(yieldCall.getResult().getType(),
                                 yieldCall.getLoc());

        if (yieldCall.getNumResults() == 1) {
          Value oldRes = yieldCall.getResult();
          Value contArg = contBlock->getArgument(0);
          oldRes.replaceAllUsesWith(contArg);
        }

        // Create resume/cleanup blocks.
        Region &r = implFn.getBody();
        Block *resumeBlock = new Block();
        Block *cleanupBlock = new Block();
        r.push_back(resumeBlock);
        r.push_back(cleanupBlock);

        OpBuilder pb(yieldCall);
        for (auto [idx, payload] : llvm::enumerate(yieldCall.getOperands())) {
          storeRuntimeField(pb, yieldCall.getLoc(), rtArg, info->runtimeType,
                            info->payloadBase + idx, payload);
        }
        storeRuntimeField(pb, yieldCall.getLoc(), rtArg, info->runtimeType,
                          info->doneField,
                          createLLVMConstI1(pb, yieldCall.getLoc(), false));

        Value saveTok = LLVM::CoroSaveOp::create(pb, yieldCall.getLoc(),
                                                 TokenType::get(ctx), coroHdl)
                            .getRes();
        Value isFinal = createLLVMConstI1(pb, yieldCall.getLoc(), false);
        Value suspendCode =
            LLVM::CoroSuspendOp::create(pb, yieldCall.getLoc(), pb.getI8Type(),
                                        saveTok, isFinal)
                .getRes();
        Value suspendCodeI32 = LLVM::SExtOp::create(
            pb, yieldCall.getLoc(), pb.getI32Type(), suspendCode);

        SmallVector<int32_t, 2> caseVals = {0, 1};
        SmallVector<Block *, 2> caseDests = {resumeBlock, cleanupBlock};
        LLVM::SwitchOp::create(
            pb, yieldCall.getLoc(), suspendCodeI32,
            /*defaultDestination=*/commonSuspendBlock,
            /*defaultOperands=*/ValueRange(),
            /*caseValues=*/caseVals,
            /*caseDestinations=*/caseDests,
            /*caseOperands=*/ArrayRef<ValueRange>({ValueRange(), ValueRange()}),
            /*branchWeights=*/ArrayRef<int32_t>());
        yieldCall.erase();

        // Resume block: load resume args and continue.
        OpBuilder rb = OpBuilder::atBlockBegin(resumeBlock);
        SmallVector<Value> resumeValues;
        for (auto [idx, ty] : llvm::enumerate(info->resumeArgTypes)) {
          resumeValues.push_back(loadRuntimeField(rb, implFn.getLoc(), rtArg,
                                                  info->runtimeType, ty,
                                                  info->resumeBase + idx));
        }
        SmallVector<Value> brArgs;
        if (!resumeValues.empty()) {
          Value packed = packLLVMValues(
              rb, implFn.getLoc(), info->yieldResumePackedType, resumeValues);
          brArgs.push_back(packed);
        }
        LLVM::BrOp::create(rb, implFn.getLoc(), brArgs, contBlock);

        // Cleanup block: free frame (destroy path), set state, then go suspend.
        OpBuilder cb = OpBuilder::atBlockBegin(cleanupBlock);
        Value frameMem = LLVM::CoroFreeOp::create(cb, implFn.getLoc(), ptrTy,
                                                  coroId, coroHdl)
                             .getRes();
        LLVM::CallOp::create(cb, implFn.getLoc(), TypeRange(),
                             SymbolRefAttr::get(runtimeDecls->freeFn),
                             frameMem);
        storeRuntimeField(cb, implFn.getLoc(), rtArg, info->runtimeType,
                          info->frameField,
                          createLLVMNullPtr(cb, implFn.getLoc()));
        storeRuntimeField(cb, implFn.getLoc(), rtArg, info->runtimeType,
                          info->doneField,
                          createLLVMConstI1(cb, implFn.getLoc(), true));
        LLVM::BrOp::create(cb, implFn.getLoc(), ValueRange(),
                           commonSuspendBlock);
      }

      // Rewrite original returns to publish done/payload.
      for (LLVM::ReturnOp retOp : originalReturns) {
        if (!retOp || !retOp->getBlock())
          continue;

        OpBuilder rb(retOp);
        SmallVector<Value> payloadValues;
        if (!info->payloadTypes.empty()) {
          if (retOp.getNumOperands() != 1) {
            retOp.emitError("impl return must carry packed payload value");
            passFailed = true;
            break;
          }
          payloadValues = unpackLLVMValues(
              rb, retOp.getLoc(), retOp.getOperand(0), info->payloadTypes);
        }
        for (auto [idx, payload] : llvm::enumerate(payloadValues)) {
          storeRuntimeField(rb, retOp.getLoc(), rtArg, info->runtimeType,
                            info->payloadBase + idx, payload);
        }
        storeRuntimeField(rb, retOp.getLoc(), rtArg, info->runtimeType,
                          info->doneField,
                          createLLVMConstI1(rb, retOp.getLoc(), true));
        if (!info->hasYield) {
          // Non-suspending impls complete immediately and never own a coro
          // frame.
          storeRuntimeField(rb, retOp.getLoc(), rtArg, info->runtimeType,
                            info->frameField,
                            createLLVMNullPtr(rb, retOp.getLoc()));
          continue;
        }

        // For suspending coroutines, lower source-level return to LLVM final
        // suspend form. A direct return from a resumed coroutine is not valid
        // and gets lowered to unreachable by coro-split.
        Region &r = implFn.getBody();
        Block *trapBlock = new Block();
        Block *cleanupBlock = new Block();
        r.push_back(trapBlock);
        r.push_back(cleanupBlock);

        Value noneToken = LLVM::NoneTokenOp::create(rb, retOp.getLoc());
        Value isFinal = createLLVMConstI1(rb, retOp.getLoc(), true);
        Value suspendCode =
            LLVM::CoroSuspendOp::create(rb, retOp.getLoc(), rb.getI8Type(),
                                        noneToken, isFinal)
                .getRes();
        Value suspendCodeI32 = LLVM::SExtOp::create(
            rb, retOp.getLoc(), rb.getI32Type(), suspendCode);
        SmallVector<int32_t, 2> caseVals = {0, 1};
        SmallVector<Block *, 2> caseDests = {trapBlock, cleanupBlock};
        LLVM::SwitchOp::create(
            rb, retOp.getLoc(), suspendCodeI32,
            /*defaultDestination=*/commonSuspendBlock,
            /*defaultOperands=*/ValueRange(),
            /*caseValues=*/caseVals,
            /*caseDestinations=*/caseDests,
            /*caseOperands=*/ArrayRef<ValueRange>({ValueRange(), ValueRange()}),
            /*branchWeights=*/ArrayRef<int32_t>());
        retOp.erase();

        appendTrapBlock(implFn, trapBlock, *runtimeDecls, implFn.getLoc());

        OpBuilder cb = OpBuilder::atBlockBegin(cleanupBlock);
        Value frameMem = LLVM::CoroFreeOp::create(cb, implFn.getLoc(), ptrTy,
                                                  coroId, coroHdl)
                             .getRes();
        LLVM::CallOp::create(cb, implFn.getLoc(), TypeRange(),
                             SymbolRefAttr::get(runtimeDecls->freeFn),
                             frameMem);
        storeRuntimeField(cb, implFn.getLoc(), rtArg, info->runtimeType,
                          info->frameField,
                          createLLVMNullPtr(cb, implFn.getLoc()));
        LLVM::BrOp::create(cb, implFn.getLoc(), ValueRange(),
                           commonSuspendBlock);
      }
      if (passFailed)
        break;

      // Create per-kind runtime helper functions.
      auto spawnHelperTy = info->spawnDecl.getFunctionType();
      auto resumeHelperTy = info->resumeDecl.getFunctionType();
      auto doneHelperTy = info->isDoneDecl ? info->isDoneDecl.getFunctionType()
                                           : LLVM::LLVMFunctionType();
      auto cancelHelperTy = info->cancelDecl
                                ? info->cancelDecl.getFunctionType()
                                : LLVM::LLVMFunctionType();

      auto spawnHelper = ensureLLVMFunctionDecl(
          module, info->spawnDecl, info->spawnHelperSym, spawnHelperTy,
          moduleBuilder, /*isExternal=*/false, /*makePrivate=*/true);
      auto resumeHelper = ensureLLVMFunctionDecl(
          module, info->resumeDecl, info->resumeHelperSym, resumeHelperTy,
          moduleBuilder, /*isExternal=*/false, /*makePrivate=*/true);
      if (failed(spawnHelper) || failed(resumeHelper)) {
        passFailed = true;
        break;
      }

      std::optional<LLVM::LLVMFuncOp> doneHelper;
      std::optional<LLVM::LLVMFuncOp> cancelHelper;
      if (info->isDoneDecl) {
        FailureOr<LLVM::LLVMFuncOp> helper = ensureLLVMFunctionDecl(
            module, info->isDoneDecl, info->isDoneHelperSym, doneHelperTy,
            moduleBuilder, /*isExternal=*/false, /*makePrivate=*/true);
        if (failed(helper)) {
          passFailed = true;
          break;
        }
        doneHelper = *helper;
      }
      if (info->cancelDecl) {
        FailureOr<LLVM::LLVMFuncOp> helper = ensureLLVMFunctionDecl(
            module, info->cancelDecl, info->cancelHelperSym, cancelHelperTy,
            moduleBuilder, /*isExternal=*/false, /*makePrivate=*/true);
        if (failed(helper)) {
          passFailed = true;
          break;
        }
        cancelHelper = *helper;
      }

      // Build spawn helper body.
      if (spawnHelper->empty()) {
        OpBuilder sb(ctx);
        Block *entryBlock = spawnHelper->addEntryBlock(sb);
        sb.setInsertionPointToStart(entryBlock);

        Value nullPtr = createLLVMNullPtr(sb, spawnHelper->getLoc());
        Value sizePtr = LLVM::GEPOp::create(sb, spawnHelper->getLoc(), ptrTy,
                                            info->runtimeType, nullPtr,
                                            ArrayRef<LLVM::GEPArg>{1});
        Value sizeI32 = LLVM::PtrToIntOp::create(sb, spawnHelper->getLoc(),
                                                 sb.getI32Type(), sizePtr);
        Value rtPtr = LLVM::CallOp::create(
                          sb, spawnHelper->getLoc(), TypeRange{ptrTy},
                          SymbolRefAttr::get(runtimeDecls->mallocFn), sizeI32)
                          .getResult();

        storeRuntimeField(
            sb, spawnHelper->getLoc(), rtPtr, info->runtimeType,
            info->magicField,
            createLLVMConstU64(sb, spawnHelper->getLoc(), info->magic));
        storeRuntimeField(sb, spawnHelper->getLoc(), rtPtr, info->runtimeType,
                          info->doneField,
                          createLLVMConstI1(sb, spawnHelper->getLoc(), false));
        storeRuntimeField(sb, spawnHelper->getLoc(), rtPtr, info->runtimeType,
                          info->frameField,
                          createLLVMNullPtr(sb, spawnHelper->getLoc()));

        for (auto [idx, arg] : llvm::enumerate(entryBlock->getArguments())) {
          storeRuntimeField(sb, spawnHelper->getLoc(), rtPtr, info->runtimeType,
                            info->spawnBase + idx, arg);
        }

        Value handle = LLVM::PtrToIntOp::create(sb, spawnHelper->getLoc(),
                                                sb.getI64Type(), rtPtr);
        LLVM::ReturnOp::create(sb, spawnHelper->getLoc(), handle);
      }

      // Build resume helper body.
      if (resumeHelper->empty()) {
        OpBuilder rb(ctx);
        Block *entryBlock = resumeHelper->addEntryBlock(rb);
        Region &r = resumeHelper->getBody();
        auto *trapBlock = new Block();
        auto *checkDoneBlock = new Block();
        auto *runBlock = new Block();
        auto *startBlock = new Block();
        auto *firstStartBlock = new Block();
        auto *resumeExistingBlock = new Block();
        auto *collectBlock = new Block();
        r.push_back(trapBlock);
        r.push_back(checkDoneBlock);
        r.push_back(runBlock);
        r.push_back(startBlock);
        r.push_back(firstStartBlock);
        r.push_back(resumeExistingBlock);
        r.push_back(collectBlock);

        // entry: decode handle + validate magic
        rb.setInsertionPointToStart(entryBlock);
        Value handle = entryBlock->getArgument(0);
        Value rtPtr =
            LLVM::IntToPtrOp::create(rb, resumeHelper->getLoc(), ptrTy, handle);
        Value nullPtr = createLLVMNullPtr(rb, resumeHelper->getLoc());
        Value isNull =
            LLVM::ICmpOp::create(rb, resumeHelper->getLoc(),
                                 LLVM::ICmpPredicate::eq, rtPtr, nullPtr);
        LLVM::CondBrOp::create(rb, resumeHelper->getLoc(), isNull, trapBlock,
                               ValueRange(), checkDoneBlock, ValueRange());

        // check magic / done
        OpBuilder cb = OpBuilder::atBlockBegin(checkDoneBlock);
        Value magic = loadRuntimeField(cb, resumeHelper->getLoc(), rtPtr,
                                       info->runtimeType, cb.getI64Type(),
                                       info->magicField);
        Value magicOk = LLVM::ICmpOp::create(
            cb, resumeHelper->getLoc(), LLVM::ICmpPredicate::eq, magic,
            createLLVMConstU64(cb, resumeHelper->getLoc(), info->magic));
        LLVM::CondBrOp::create(cb, resumeHelper->getLoc(), magicOk, runBlock,
                               ValueRange(), trapBlock, ValueRange());

        OpBuilder runb = OpBuilder::atBlockBegin(runBlock);
        Value doneNow = loadRuntimeField(runb, resumeHelper->getLoc(), rtPtr,
                                         info->runtimeType, runb.getI1Type(),
                                         info->doneField);
        Block *doneFastBlock = new Block();
        r.push_back(doneFastBlock);
        LLVM::CondBrOp::create(runb, resumeHelper->getLoc(), doneNow,
                               doneFastBlock, ValueRange(), startBlock,
                               ValueRange());

        // done fast path: return current payload, done=true
        OpBuilder doneb = OpBuilder::atBlockBegin(doneFastBlock);
        SmallVector<Value> donePayloads;
        for (auto [idx, ty] : llvm::enumerate(info->payloadTypes)) {
          donePayloads.push_back(loadRuntimeField(doneb, resumeHelper->getLoc(),
                                                  rtPtr, info->runtimeType, ty,
                                                  info->payloadBase + idx));
        }
        Value doneTuple = buildResumeTupleValue(doneb, resumeHelper->getLoc(),
                                                resumeHelperTy.getReturnType(),
                                                handle, doneNow, donePayloads);
        LLVM::ReturnOp::create(doneb, resumeHelper->getLoc(), doneTuple);

        // start block: store new resume args, dispatch first-start vs resume.
        OpBuilder startb = OpBuilder::atBlockBegin(startBlock);
        for (unsigned i = 0; i < info->resumeArgTypes.size(); ++i) {
          Value arg = entryBlock->getArgument(i + 1);
          storeRuntimeField(startb, resumeHelper->getLoc(), rtPtr,
                            info->runtimeType, info->resumeBase + i, arg);
        }
        Value frame =
            loadRuntimeField(startb, resumeHelper->getLoc(), rtPtr,
                             info->runtimeType, ptrTy, info->frameField);
        Value frameNull =
            LLVM::ICmpOp::create(startb, resumeHelper->getLoc(),
                                 LLVM::ICmpPredicate::eq, frame, nullPtr);
        LLVM::CondBrOp::create(startb, resumeHelper->getLoc(), frameNull,
                               firstStartBlock, ValueRange(),
                               resumeExistingBlock, ValueRange());

        // first start path
        OpBuilder firstb = OpBuilder::atBlockBegin(firstStartBlock);
        SmallVector<Value> callArgs;
        callArgs.reserve(info->spawnArgTypes.size() +
                         info->resumeArgTypes.size() + 1);
        for (auto [idx, ty] : llvm::enumerate(info->spawnArgTypes)) {
          callArgs.push_back(loadRuntimeField(firstb, resumeHelper->getLoc(),
                                              rtPtr, info->runtimeType, ty,
                                              info->spawnBase + idx));
        }
        for (unsigned i = 0; i < info->resumeArgTypes.size(); ++i)
          callArgs.push_back(entryBlock->getArgument(i + 1));
        callArgs.push_back(rtPtr);
        LLVM::CallOp::create(firstb, resumeHelper->getLoc(),
                             TypeRange{info->implPayloadPackedType},
                             SymbolRefAttr::get(info->implFunc), callArgs);
        LLVM::BrOp::create(firstb, resumeHelper->getLoc(), ValueRange(),
                           collectBlock);

        // resume-existing path (frame != null)
        OpBuilder rib = OpBuilder::atBlockBegin(resumeExistingBlock);
        Value frameForResume =
            loadRuntimeField(rib, resumeHelper->getLoc(), rtPtr,
                             info->runtimeType, ptrTy, info->frameField);
        LLVM::CallOp::create(rib, resumeHelper->getLoc(), TypeRange(),
                             SymbolRefAttr::get(runtimeDecls->coroResumeFn),
                             frameForResume);
        LLVM::BrOp::create(rib, resumeHelper->getLoc(), ValueRange(),
                           collectBlock);

        OpBuilder collb = OpBuilder::atBlockBegin(collectBlock);
        Value doneFinal = loadRuntimeField(collb, resumeHelper->getLoc(), rtPtr,
                                           info->runtimeType, collb.getI1Type(),
                                           info->doneField);
        SmallVector<Value> payloadVals;
        for (auto [idx, ty] : llvm::enumerate(info->payloadTypes)) {
          payloadVals.push_back(loadRuntimeField(collb, resumeHelper->getLoc(),
                                                 rtPtr, info->runtimeType, ty,
                                                 info->payloadBase + idx));
        }
        Value tuple = buildResumeTupleValue(collb, resumeHelper->getLoc(),
                                            resumeHelperTy.getReturnType(),
                                            handle, doneFinal, payloadVals);
        LLVM::ReturnOp::create(collb, resumeHelper->getLoc(), tuple);

        appendTrapBlock(*resumeHelper, trapBlock, *runtimeDecls,
                        resumeHelper->getLoc());
      }

      // Build is_done helper body.
      if (doneHelper && doneHelper->empty()) {
        OpBuilder db(ctx);
        Block *entryBlock = doneHelper->addEntryBlock(db);
        Region &r = doneHelper->getBody();
        auto *trapBlock = new Block();
        auto *okBlock = new Block();
        r.push_back(trapBlock);
        r.push_back(okBlock);

        db.setInsertionPointToStart(entryBlock);
        Value handle = entryBlock->getArgument(0);
        Value rtPtr =
            LLVM::IntToPtrOp::create(db, doneHelper->getLoc(), ptrTy, handle);
        Value nullPtr = createLLVMNullPtr(db, doneHelper->getLoc());
        Value isNull = LLVM::ICmpOp::create(
            db, doneHelper->getLoc(), LLVM::ICmpPredicate::eq, rtPtr, nullPtr);
        LLVM::CondBrOp::create(db, doneHelper->getLoc(), isNull, trapBlock,
                               ValueRange(), okBlock, ValueRange());

        OpBuilder okb = OpBuilder::atBlockBegin(okBlock);
        Value magic = loadRuntimeField(okb, doneHelper->getLoc(), rtPtr,
                                       info->runtimeType, okb.getI64Type(),
                                       info->magicField);
        Value magicOk = LLVM::ICmpOp::create(
            okb, doneHelper->getLoc(), LLVM::ICmpPredicate::eq, magic,
            createLLVMConstU64(okb, doneHelper->getLoc(), info->magic));
        Block *retBlock = new Block();
        r.push_back(retBlock);
        LLVM::CondBrOp::create(okb, doneHelper->getLoc(), magicOk, retBlock,
                               ValueRange(), trapBlock, ValueRange());

        OpBuilder retb = OpBuilder::atBlockBegin(retBlock);
        Value done = loadRuntimeField(retb, doneHelper->getLoc(), rtPtr,
                                      info->runtimeType, retb.getI1Type(),
                                      info->doneField);
        LLVM::ReturnOp::create(retb, doneHelper->getLoc(), done);

        appendTrapBlock(*doneHelper, trapBlock, *runtimeDecls,
                        doneHelper->getLoc());
      }

      // Build cancel helper body.
      if (cancelHelper && cancelHelper->empty()) {
        OpBuilder cb(ctx);
        Block *entryBlock = cancelHelper->addEntryBlock(cb);
        Region &r = cancelHelper->getBody();
        auto *trapBlock = new Block();
        auto *okBlock = new Block();
        auto *freeBlock = new Block();
        auto *retBlock = new Block();
        r.push_back(trapBlock);
        r.push_back(okBlock);
        r.push_back(freeBlock);
        r.push_back(retBlock);

        cb.setInsertionPointToStart(entryBlock);
        Value handle = entryBlock->getArgument(0);
        Value rtPtr =
            LLVM::IntToPtrOp::create(cb, cancelHelper->getLoc(), ptrTy, handle);
        Value nullPtr = createLLVMNullPtr(cb, cancelHelper->getLoc());
        Value isNull =
            LLVM::ICmpOp::create(cb, cancelHelper->getLoc(),
                                 LLVM::ICmpPredicate::eq, rtPtr, nullPtr);
        LLVM::CondBrOp::create(cb, cancelHelper->getLoc(), isNull, trapBlock,
                               ValueRange(), okBlock, ValueRange());

        OpBuilder okb = OpBuilder::atBlockBegin(okBlock);
        Value magic = loadRuntimeField(okb, cancelHelper->getLoc(), rtPtr,
                                       info->runtimeType, okb.getI64Type(),
                                       info->magicField);
        Value magicOk = LLVM::ICmpOp::create(
            okb, cancelHelper->getLoc(), LLVM::ICmpPredicate::eq, magic,
            createLLVMConstU64(okb, cancelHelper->getLoc(), info->magic));
        LLVM::CondBrOp::create(okb, cancelHelper->getLoc(), magicOk, freeBlock,
                               ValueRange(), trapBlock, ValueRange());

        OpBuilder freeb = OpBuilder::atBlockBegin(freeBlock);
        Value frame =
            loadRuntimeField(freeb, cancelHelper->getLoc(), rtPtr,
                             info->runtimeType, ptrTy, info->frameField);
        Value frameNull =
            LLVM::ICmpOp::create(freeb, cancelHelper->getLoc(),
                                 LLVM::ICmpPredicate::eq, frame, nullPtr);
        Block *destroyBlock = new Block();
        r.push_back(destroyBlock);
        LLVM::CondBrOp::create(freeb, cancelHelper->getLoc(), frameNull,
                               retBlock, ValueRange(), destroyBlock,
                               ValueRange());

        OpBuilder destrb = OpBuilder::atBlockBegin(destroyBlock);
        LLVM::CallOp::create(destrb, cancelHelper->getLoc(), TypeRange(),
                             SymbolRefAttr::get(runtimeDecls->coroDestroyFn),
                             frame);
        LLVM::BrOp::create(destrb, cancelHelper->getLoc(), ValueRange(),
                           retBlock);

        OpBuilder retb = OpBuilder::atBlockBegin(retBlock);
        LLVM::CallOp::create(retb, cancelHelper->getLoc(), TypeRange(),
                             SymbolRefAttr::get(runtimeDecls->freeFn), rtPtr);
        LLVM::ReturnOp::create(retb, cancelHelper->getLoc(), ValueRange());

        appendTrapBlock(*cancelHelper, trapBlock, *runtimeDecls,
                        cancelHelper->getLoc());
      }
    }

    if (passFailed) {
      signalPassFailure();
      return;
    }

    // 2) Rewrite intrinsic callsites to helper functions.
    SmallVector<LLVM::CallOp> calls;
    module.walk([&](LLVM::CallOp callOp) { calls.push_back(callOp); });
    for (LLVM::CallOp callOp : calls) {
      if (!callOp || !callOp->getBlock())
        continue;
      auto intrinsic = getCalledCoroIntrinsic(callOp);
      if (!intrinsic)
        continue;
      auto it = infosByKind.find(intrinsic->kind);
      if (it == infosByKind.end())
        continue;
      CoroLLVMKindInfo &info = it->second;

      StringRef helperSym;
      switch (intrinsic->op) {
      case CoroIntrinsicOp::Spawn:
        helperSym = info.spawnHelperSym;
        break;
      case CoroIntrinsicOp::Resume:
        helperSym = info.resumeHelperSym;
        break;
      case CoroIntrinsicOp::IsDone:
        if (!info.isDoneDecl)
          continue;
        helperSym = info.isDoneHelperSym;
        break;
      case CoroIntrinsicOp::Cancel:
        if (!info.cancelDecl)
          continue;
        helperSym = info.cancelHelperSym;
        break;
      case CoroIntrinsicOp::Yield:
        continue;
      }

      OpBuilder b(callOp);
      auto repl = LLVM::CallOp::create(
          b, callOp.getLoc(), callOp.getResultTypes(),
          SymbolRefAttr::get(ctx, helperSym), callOp.getOperands());
      if (callOp.getNumResults() == 1)
        callOp.getResult().replaceAllUsesWith(repl.getResult());
      callOp.erase();
    }

    // 3) Drop now-unused coro intrinsic declarations.
    SmallVector<LLVM::LLVMFuncOp> eraseDecls;
    for (LLVM::LLVMFuncOp fn : module.getOps<LLVM::LLVMFuncOp>()) {
      if (!isCoroIntrinsicSymbol(fn.getSymName()))
        continue;
      if (fn.use_empty())
        eraseDecls.push_back(fn);
    }
    for (LLVM::LLVMFuncOp fn : eraseDecls)
      fn.erase();
  }
};

} // namespace mlir::coro
