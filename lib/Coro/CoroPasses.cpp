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

/// Field indices of a coroutine's runtime object:
/// {magic: i64, done: i1, frame: ptr, spawn args..., resume args...,
/// payloads...}.
enum RuntimeField : unsigned {
  MagicField,
  DoneField,
  FrameField,
  SpawnArgsBase
};

struct CoroLLVMKindInfo {
  StringRef kind;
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
  unsigned resumeArgsBase = SpawnArgsBase;
  unsigned payloadsBase = SpawnArgsBase;
  uint64_t magic = 0;

  /// Returns the symbol of the helper implementing `coro.<intrinsicName>.*`.
  std::string getHelperSymbol(StringRef intrinsicName) const {
    return ("coro.rt.llvm." + intrinsicName + "." + sanitizeSymbolPiece(kind))
        .str();
  }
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

/// Accesses the fields of the runtime object of `info`'s kind behind `ptr`.
struct RuntimeObjectRef {
  Value ptr;
  const CoroLLVMKindInfo &info;

  Value createFieldPtr(OpBuilder &b, Location loc, unsigned field) const {
    return LLVM::GEPOp::create(
        b, loc, LLVM::LLVMPointerType::get(b.getContext()), info.runtimeType,
        ptr, ArrayRef<LLVM::GEPArg>{0, static_cast<int32_t>(field)});
  }

  Value load(OpBuilder &b, Location loc, unsigned field, Type type) const {
    return LLVM::LoadOp::create(b, loc, type, createFieldPtr(b, loc, field));
  }

  void store(OpBuilder &b, Location loc, unsigned field, Value value) const {
    LLVM::StoreOp::create(b, loc, value, createFieldPtr(b, loc, field));
  }

  SmallVector<Value> loadFields(OpBuilder &b, Location loc, unsigned base,
                                ArrayRef<Type> types) const {
    SmallVector<Value> values;
    for (auto [idx, type] : llvm::enumerate(types))
      values.push_back(load(b, loc, base + idx, type));
    return values;
  }

  void storeFields(OpBuilder &b, Location loc, unsigned base,
                   ValueRange values) const {
    for (auto [idx, value] : llvm::enumerate(values))
      store(b, loc, base + idx, value);
  }

  void storeDone(OpBuilder &b, Location loc, bool done) const {
    store(b, loc, DoneField, createLLVMConstI1(b, loc, done));
  }

  void clearFrame(OpBuilder &b, Location loc) const {
    store(b, loc, FrameField, createLLVMNullPtr(b, loc));
  }
};

/// Returns the single LLVM type that carries `values` across a call: void, the
/// value type itself, or a literal struct.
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
  if (unpackedTypes.empty())
    return {};
  if (unpackedTypes.size() == 1)
    return {packed};
  SmallVector<Value> unpacked;
  for (auto [idx, ty] : llvm::enumerate(unpackedTypes))
    unpacked.push_back(LLVM::ExtractValueOp::create(b, loc, ty, packed, idx));
  return unpacked;
}

enum class LLVMDeclKind { External, PrivateHelper };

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

static FailureOr<CoroLLVMRuntimeDecls>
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

static void appendTrapBlock(Block *trapBlock, const CoroLLVMRuntimeDecls &decls,
                            Location loc) {
  OpBuilder b = OpBuilder::atBlockBegin(trapBlock);
  LLVM::CallOp::create(b, loc, decls.trapFn, ValueRange());
  LLVM::UnreachableOp::create(b, loc);
}

struct ValidatedHandle {
  RuntimeObjectRef rt;
  Value nullPtr;
};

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

/// Ensures the `coro.rt.llvm.<intrinsic>.<kind>` helper of every intrinsic
/// declared for the kind and builds the bodies of those not yet defined.
static LogicalResult buildKindHelpers(ModuleOp module,
                                      const CoroLLVMKindInfo &info,
                                      const CoroLLVMRuntimeDecls &decls,
                                      OpBuilder &moduleBuilder) {
  auto ensureHelper = [&](LLVM::LLVMFuncOp decl, StringRef intrinsicName) {
    return ensureLLVMFunctionDecl(
        module, decl, info.getHelperSymbol(intrinsicName),
        decl.getFunctionType(), moduleBuilder, LLVMDeclKind::PrivateHelper);
  };
  auto spawnHelper = ensureHelper(info.spawnDecl, "spawn");
  auto resumeHelper = ensureHelper(info.resumeDecl, "resume");
  if (failed(spawnHelper) || failed(resumeHelper))
    return failure();
  LLVM::LLVMFuncOp isDoneHelper;
  if (info.isDoneDecl) {
    auto helper = ensureHelper(info.isDoneDecl, "is_done");
    if (failed(helper))
      return failure();
    isDoneHelper = *helper;
  }
  LLVM::LLVMFuncOp cancelHelper;
  if (info.cancelDecl) {
    auto helper = ensureHelper(info.cancelDecl, "cancel");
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

} // namespace mlir::coro
