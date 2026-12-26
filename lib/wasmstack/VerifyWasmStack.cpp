//===- VerifyWasmStack.cpp - WasmStack stack verification -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a WebAssembly-spec compliant stack verification pass
// for the WasmStack dialect. It validates stack balance, type checking,
// control flow, and function signatures.
//
//===----------------------------------------------------------------------===//

#include "wasmstack/WasmStackAttrs.h"
#include "wasmstack/WasmStackOps.h"
#include "wasmstack/WasmStackPasses.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir::wasmstack {

#define GEN_PASS_DEF_VERIFYWASMSTACK
#include "wasmstack/WasmStackPasses.h.inc"

namespace {

/// A function body, the body of a block or loop, or an arm of an if or try.
struct ControlFrame {
  Operation *op;
  /// Empty when the frame cannot be named by a branch.
  StringRef label;
  /// Types a branch to this frame must provide: the parameters of a loop,
  /// the results of every other frame.
  SmallVector<Type> branchTypes;
  SmallVector<Type> resultTypes;
  size_t stackHeightAtEntry;
  /// Whether control cannot reach the current point of this frame, which makes
  /// the stack polymorphic below the values pushed since.
  bool unreachable = false;
};

/// Checks one function against the WebAssembly validation algorithm.
class StackVerifier {
public:
  LogicalResult verifyFunction(FuncOp funcOp);

private:
  /// Value types, bottom to top.
  SmallVector<Type, 16> valueStack;
  SmallVector<ControlFrame, 8> controlStack;
  Operation *currentOp = nullptr;

  size_t heightInFrame() const {
    return valueStack.size() - controlStack.back().stackHeightAtEntry;
  }
  LogicalResult popValue(Type expected);
  /// Sets `actual` to null when the value comes from a polymorphic stack.
  LogicalResult popAnyValue(Type &actual);
  LogicalResult popValues(ArrayRef<Type> expected);
  void markUnreachable();

  LogicalResult verifyFrame(Operation *op, StringRef label,
                            ArrayRef<Type> params, ArrayRef<Type> branchTypes,
                            ArrayRef<Type> results, Region &body);
  LogicalResult popControlFrame();
  ControlFrame *findLabelFrame(StringRef label);

  LogicalResult verifyStackOp(Operation *op);
  template <typename BlockLikeOp>
  LogicalResult verifyBlockLike(BlockLikeOp op, bool isLoop);
  LogicalResult verifyIf(IfOp op);
  LogicalResult verifyTry(TryOp op);
  LogicalResult verifyBr(BrOp op);
  LogicalResult verifyBrIf(BrIfOp op);
  LogicalResult verifyBrTable(BrTableOp op);
  LogicalResult verifyReturn();
  LogicalResult verifyContNew(ContNewOp op);
  LogicalResult verifyContBind(ContBindOp op);
  LogicalResult verifyResume(ResumeOp op);
  LogicalResult verifyLabelHandler(Operation *op, FlatSymbolRefAttr label,
                                   FunctionType tagSig, FunctionType contSig);
  LogicalResult verifySuspend(SuspendOp op);
  LogicalResult verifySwitch(SwitchOp op);
};

} // namespace

static Type i32Type(Operation *op) {
  return IntegerType::get(op->getContext(), 32);
}

static SmallVector<Type> typesOf(ArrayAttr typeAttrs) {
  return llvm::to_vector(typeAttrs.getAsValueRange<TypeAttr>());
}

static Type nonNullContRef(FlatSymbolRefAttr contType) {
  return ContRefNonNullType::get(contType.getContext(), contType);
}

static bool isSubtype(Type actual, Type expected) {
  if (actual == expected)
    return true;
  auto actualNonNull = dyn_cast<ContRefNonNullType>(actual);
  auto expectedNullable = dyn_cast<ContRefType>(expected);
  return actualNonNull && expectedNullable &&
         actualNonNull.getTypeName() == expectedNullable.getTypeName();
}

static FailureOr<FunctionType>
resolveTypeFunc(Operation *op, FlatSymbolRefAttr ref, const Twine &context) {
  auto typeFunc = SymbolTable::lookupNearestSymbolFrom<TypeFuncOp>(op, ref);
  if (!typeFunc) {
    op->emitError(context) << ": unknown wasmstack.type.func symbol " << ref;
    return failure();
  }
  return typeFunc.getType();
}

static FailureOr<FunctionType>
resolveContSig(Operation *op, FlatSymbolRefAttr ref, const Twine &context) {
  auto contType = SymbolTable::lookupNearestSymbolFrom<TypeContOp>(op, ref);
  if (!contType) {
    op->emitError(context) << ": unknown wasmstack.type.cont symbol " << ref;
    return failure();
  }
  return resolveTypeFunc(op, contType.getFuncTypeAttr(), context);
}

static FailureOr<FunctionType>
resolveTagSig(Operation *op, FlatSymbolRefAttr ref, const Twine &context) {
  Operation *tag = SymbolTable::lookupNearestSymbolFrom(op, ref);
  if (auto definition = dyn_cast_if_present<TagOp>(tag))
    return definition.getType();
  if (auto import = dyn_cast_if_present<TagImportOp>(tag))
    return import.getType();
  op->emitError(context) << ": unknown wasmstack.tag symbol " << ref;
  return failure();
}

LogicalResult StackVerifier::popValue(Type expected) {
  if (heightInFrame() == 0) {
    if (controlStack.back().unreachable)
      return success();
    return currentOp->emitError("stack underflow: expected ")
           << expected << " but stack is empty at this frame level";
  }

  Type actual = valueStack.pop_back_val();
  if (!isSubtype(actual, expected))
    return currentOp->emitError("type mismatch: expected ")
           << expected << " but got " << actual;
  return success();
}

LogicalResult StackVerifier::popAnyValue(Type &actual) {
  if (heightInFrame() > 0) {
    actual = valueStack.pop_back_val();
    return success();
  }
  actual = Type();
  if (controlStack.back().unreachable)
    return success();
  return currentOp->emitError(
      "stack underflow: expected a value but stack is empty");
}

/// `expected` is ordered bottom to top.
LogicalResult StackVerifier::popValues(ArrayRef<Type> expected) {
  for (Type type : llvm::reverse(expected))
    if (failed(popValue(type)))
      return failure();
  return success();
}

void StackVerifier::markUnreachable() {
  ControlFrame &frame = controlStack.back();
  frame.unreachable = true;
  valueStack.truncate(frame.stackHeightAtEntry);
}

/// Verifies `body` in a new control frame whose stack starts with `params`,
/// leaving `results` on the stack.
LogicalResult StackVerifier::verifyFrame(Operation *op, StringRef label,
                                         ArrayRef<Type> params,
                                         ArrayRef<Type> branchTypes,
                                         ArrayRef<Type> results, Region &body) {
  controlStack.push_back({op, label, llvm::to_vector(branchTypes),
                          llvm::to_vector(results), valueStack.size()});
  llvm::append_range(valueStack, params);

  if (!body.empty())
    for (Operation &nested : body.front())
      if (failed(verifyStackOp(&nested)))
        return failure();
  return popControlFrame();
}

LogicalResult StackVerifier::popControlFrame() {
  ControlFrame &frame = controlStack.back();
  ArrayRef<Type> results = frame.resultTypes;

  size_t height = heightInFrame();
  if (height > results.size() ||
      (height < results.size() && !frame.unreachable))
    return frame.op->emitError("stack height mismatch at frame exit: expected ")
           << results.size() << " values but got " << height;

  ArrayRef<Type> actual = ArrayRef<Type>(valueStack).take_back(height);
  size_t numPolymorphic = results.size() - height;
  for (size_t i = numPolymorphic; i < results.size(); ++i)
    if (!isSubtype(actual[i - numPolymorphic], results[i]))
      return frame.op->emitError("frame result type mismatch at index ")
             << i << ": expected " << results[i] << " but got "
             << actual[i - numPolymorphic];

  valueStack.resize(frame.stackHeightAtEntry);
  llvm::append_range(valueStack, results);

  controlStack.pop_back();
  return success();
}

ControlFrame *StackVerifier::findLabelFrame(StringRef label) {
  auto innermostFirst = llvm::reverse(controlStack);
  auto it = llvm::find_if(innermostFirst, [&](const ControlFrame &frame) {
    return !frame.label.empty() && frame.label == label;
  });
  return it == innermostFirst.end() ? nullptr : &*it;
}

LogicalResult StackVerifier::verifyStackOp(Operation *op) {
  currentOp = op;
  return llvm::TypeSwitch<Operation *, LogicalResult>(op)
      .Case([&](BlockOp block) {
        return verifyBlockLike(block, /*isLoop=*/false);
      })
      .Case([&](LoopOp loop) { return verifyBlockLike(loop, /*isLoop=*/true); })
      .Case([&](IfOp ifOp) { return verifyIf(ifOp); })
      .Case([&](TryOp tryOp) { return verifyTry(tryOp); })
      .Case([&](BrOp br) { return verifyBr(br); })
      .Case([&](BrIfOp brIf) { return verifyBrIf(brIf); })
      .Case([&](BrTableOp brTable) { return verifyBrTable(brTable); })
      .Case([&](ReturnOp) { return verifyReturn(); })
      .Case([&](UnreachableOp) {
        markUnreachable();
        return success();
      })
      .Case([&](ContNewOp contNew) { return verifyContNew(contNew); })
      .Case([&](ContBindOp contBind) { return verifyContBind(contBind); })
      .Case([&](ResumeOp resume) { return verifyResume(resume); })
      .Case([&](SuspendOp suspend) { return verifySuspend(suspend); })
      .Case([&](SwitchOp switchOp) { return verifySwitch(switchOp); })
      .Case([&](StackEffectOpInterface fixedEffect) {
        if (failed(popValues(fixedEffect.getStackInputTypes())))
          return failure();
        llvm::append_range(valueStack, fixedEffect.getStackOutputTypes());
        return success();
      })
      .Default([](Operation *) { return success(); });
}

template <typename BlockLikeOp>
LogicalResult StackVerifier::verifyBlockLike(BlockLikeOp op, bool isLoop) {
  SmallVector<Type> params = typesOf(op.getParamTypes());
  SmallVector<Type> results = typesOf(op.getResultTypes());
  if (failed(popValues(params)))
    return failure();
  return verifyFrame(op, op.getLabel(), params, isLoop ? params : results,
                     results, op.getBody());
}

LogicalResult StackVerifier::verifyIf(IfOp op) {
  SmallVector<Type> params = typesOf(op.getParamTypes());
  SmallVector<Type> results = typesOf(op.getResultTypes());
  if (failed(popValue(i32Type(op))) || failed(popValues(params)))
    return failure();

  StringRef label = op.getLabel().value_or(StringRef());
  size_t heightBeforeArms = valueStack.size();
  if (failed(
          verifyFrame(op, label, params, results, results, op.getThenBody())))
    return failure();

  if (op.getElseBody().empty()) {
    // The implicit else passes the parameters through as results.
    if (!llvm::equal(params, results, isSubtype))
      return op.emitError(
          "if without else requires matching parameter and result types");
    return success();
  }

  valueStack.resize(heightBeforeArms);
  return verifyFrame(op, label, params, results, results, op.getElseBody());
}

/// The handler starts with the payload of the caught exception on the stack.
LogicalResult StackVerifier::verifyTry(TryOp op) {
  FailureOr<FunctionType> tagSig = resolveTagSig(op, op.getTagAttr(), "catch");
  if (failed(tagSig))
    return failure();
  if (tagSig->getNumResults() != 0)
    return op.emitError("catch: the tag of an exception must not have results");

  SmallVector<Type> results = typesOf(op.getResultTypes());
  size_t heightBeforeRegions = valueStack.size();
  if (failed(verifyFrame(op, op.getLabel(), /*params=*/{}, results, results,
                         op.getBody())))
    return failure();
  valueStack.resize(heightBeforeRegions);
  return verifyFrame(op, op.getLabel(), tagSig->getInputs(), results, results,
                     op.getHandler());
}

LogicalResult StackVerifier::verifyBr(BrOp op) {
  ControlFrame *frame = findLabelFrame(op.getTarget());
  if (!frame)
    return op.emitError("branch target '") << op.getTarget() << "' not found";
  if (failed(popValues(frame->branchTypes)))
    return failure();
  markUnreachable();
  return success();
}

/// The branch operands stay on the stack for the fall-through path.
LogicalResult StackVerifier::verifyBrIf(BrIfOp op) {
  if (failed(popValue(i32Type(op))))
    return failure();

  ControlFrame *frame = findLabelFrame(op.getTarget());
  if (!frame)
    return op.emitError("branch target '") << op.getTarget() << "' not found";

  if (failed(popValues(frame->branchTypes)))
    return failure();
  llvm::append_range(valueStack, frame->branchTypes);
  return success();
}

LogicalResult StackVerifier::verifyBrTable(BrTableOp op) {
  if (failed(popValue(i32Type(op))))
    return failure();

  ControlFrame *defaultFrame = findLabelFrame(op.getDefaultTarget());
  if (!defaultFrame)
    return op.emitError("default branch target '")
           << op.getDefaultTarget() << "' not found";
  ArrayRef<Type> expectedTypes = defaultFrame->branchTypes;

  for (auto target : op.getTargets().getAsRange<FlatSymbolRefAttr>()) {
    ControlFrame *frame = findLabelFrame(target.getValue());
    if (!frame)
      return op.emitError("branch target '")
             << target.getValue() << "' not found";

    ArrayRef<Type> targetTypes = frame->branchTypes;
    if (targetTypes.size() != expectedTypes.size())
      return op.emitError("branch table targets have inconsistent arities");

    // Each target checks the same operands: on a polymorphic stack, targets
    // may differ in their types.
    SmallVector<Type, 16> operands = valueStack;
    if (failed(popValues(targetTypes)))
      return failure();
    valueStack = std::move(operands);
  }

  if (failed(popValues(expectedTypes)))
    return failure();
  markUnreachable();
  return success();
}

LogicalResult StackVerifier::verifyReturn() {
  if (failed(popValues(controlStack.front().resultTypes)))
    return failure();
  markUnreachable();
  return success();
}

static LogicalResult verifyFuncRefSignature(ContNewOp op, Type actual,
                                            FunctionType contSig) {
  auto funcRefType = dyn_cast<FuncRefType>(actual);
  if (!funcRefType || !funcRefType.getTypeName())
    return op.emitError("cont.new expects typed funcref on stack, got ")
           << actual;

  Operation *funcSym =
      SymbolTable::lookupNearestSymbolFrom(op, funcRefType.getTypeName());
  if (auto func = dyn_cast_if_present<FuncOp>(funcSym)) {
    if (func.getFuncType() != contSig)
      return op.emitError("funcref signature does not match continuation type");
  } else if (auto import = dyn_cast_if_present<FuncImportOp>(funcSym)) {
    if (import.getFuncType() != contSig)
      return op.emitError(
          "imported funcref signature does not match continuation type");
  }
  return success();
}

LogicalResult StackVerifier::verifyContNew(ContNewOp op) {
  FailureOr<FunctionType> contSig =
      resolveContSig(op, op.getContTypeAttr(), "cont.new");
  if (failed(contSig))
    return failure();

  Type actual;
  if (failed(popAnyValue(actual)))
    return failure();

  bool isPolymorphic = !actual;
  if (!isPolymorphic && failed(verifyFuncRefSignature(op, actual, *contSig)))
    return failure();

  valueStack.push_back(nonNullContRef(op.getContTypeAttr()));
  return success();
}

LogicalResult StackVerifier::verifyContBind(ContBindOp op) {
  FailureOr<FunctionType> srcSig =
      resolveContSig(op, op.getSrcContTypeAttr(), "cont.bind source");
  FailureOr<FunctionType> dstSig =
      resolveContSig(op, op.getDstContTypeAttr(), "cont.bind destination");
  if (failed(srcSig) || failed(dstSig))
    return failure();

  if (srcSig->getNumInputs() < dstSig->getNumInputs())
    return op.emitError(
        "destination continuation input arity exceeds source arity");
  if (!llvm::equal(srcSig->getResults(), dstSig->getResults(), isSubtype))
    return op.emitError(
        "source and destination continuation result types must match");

  unsigned boundCount = srcSig->getNumInputs() - dstSig->getNumInputs();
  if (!llvm::equal(dstSig->getInputs(),
                   srcSig->getInputs().drop_front(boundCount), isSubtype))
    return op.emitError("unbound source continuation inputs must match "
                        "destination continuation inputs");

  SmallVector<Type> expected =
      llvm::to_vector(srcSig->getInputs().take_front(boundCount));
  expected.push_back(
      ContRefType::get(op.getContext(), op.getSrcContTypeAttr()));
  if (failed(popValues(expected)))
    return failure();

  valueStack.push_back(nonNullContRef(op.getDstContTypeAttr()));
  return success();
}

LogicalResult StackVerifier::verifyResume(ResumeOp op) {
  FlatSymbolRefAttr contType = op.getContTypeAttr();
  StringRef name = "resume";
  FailureOr<FunctionType> contSig = resolveContSig(op, contType, name);
  if (failed(contSig))
    return failure();

  SmallVector<Type> expected = llvm::to_vector(contSig->getInputs());
  expected.push_back(ContRefType::get(op->getContext(), contType));
  if (failed(popValues(expected)))
    return failure();

  for (Attribute handler : op.getHandlers()) {
    auto onLabel = dyn_cast<OnLabelHandlerAttr>(handler);
    FlatSymbolRefAttr tag = onLabel
                                ? onLabel.getTag()
                                : cast<OnSwitchHandlerAttr>(handler).getTag();
    FailureOr<FunctionType> tagSig = resolveTagSig(op, tag, name + " handler");
    if (failed(tagSig))
      return failure();

    if (!onLabel) {
      if (!tagSig->getInputs().empty())
        return op->emitError("switch handler tag must have empty inputs");
      if (tagSig->getResults() != contSig->getResults())
        return op->emitError("switch handler tag and continuation result types "
                             "must match");
      continue;
    }
    if (failed(verifyLabelHandler(op, onLabel.getLabel(), *tagSig, *contSig)))
      return failure();
  }

  llvm::append_range(valueStack, contSig->getResults());
  return success();
}

/// The continuation type named by a continuation reference, or null for other
/// types.
static FlatSymbolRefAttr getContTypeName(Type type) {
  if (auto nonNull = dyn_cast<ContRefNonNullType>(type))
    return nonNull.getTypeName();
  if (auto nullable = dyn_cast<ContRefType>(type))
    return nullable.getTypeName();
  return {};
}

/// A suspension with tag signature `tagSig` branches to `label` carrying the
/// tag's inputs and a continuation that takes the tag's results.
LogicalResult StackVerifier::verifyLabelHandler(Operation *op,
                                                FlatSymbolRefAttr label,
                                                FunctionType tagSig,
                                                FunctionType contSig) {
  ControlFrame *target = findLabelFrame(label.getValue());
  if (!target)
    return op->emitError("unknown handler label ") << label;

  ArrayRef<Type> targetTypes = target->branchTypes;
  size_t payloadCount = tagSig.getNumInputs();
  if (targetTypes.size() != payloadCount + 1)
    return op->emitError("handler label ")
           << label << " expects " << targetTypes.size()
           << " values but handler passes " << (payloadCount + 1);

  for (size_t idx = 0; idx < payloadCount; ++idx)
    if (!isSubtype(tagSig.getInput(idx), targetTypes[idx]))
      return op->emitError("handler label type mismatch at index ")
             << idx << " for " << label << ": expected " << targetTypes[idx]
             << " but handler provides " << tagSig.getInput(idx);

  FlatSymbolRefAttr targetContRef = getContTypeName(targetTypes.back());
  if (!targetContRef)
    return op->emitError("handler label ")
           << label << " must end with continuation reference type";

  FailureOr<FunctionType> targetContSig =
      resolveContSig(op, targetContRef,
                     op->getName().stripDialect() + " handler continuation");
  if (failed(targetContSig))
    return failure();

  if (targetContSig->getInputs() != tagSig.getResults() ||
      targetContSig->getResults() != contSig.getResults())
    return op->emitError("handler continuation type mismatch for ")
           << label << ": expected (" << tagSig.getResults() << ") -> ("
           << contSig.getResults() << ") but got " << *targetContSig;
  return success();
}

LogicalResult StackVerifier::verifySuspend(SuspendOp op) {
  FailureOr<FunctionType> tagSig =
      resolveTagSig(op, op.getTagAttr(), "suspend");
  if (failed(tagSig) || failed(popValues(tagSig->getInputs())))
    return failure();
  llvm::append_range(valueStack, tagSig->getResults());
  return success();
}

LogicalResult StackVerifier::verifySwitch(SwitchOp op) {
  FailureOr<FunctionType> contSig =
      resolveContSig(op, op.getContTypeAttr(), "switch");
  FailureOr<FunctionType> tagSig = resolveTagSig(op, op.getTagAttr(), "switch");
  if (failed(contSig) || failed(tagSig))
    return failure();
  if (!tagSig->getInputs().empty())
    return op.emitError("switch tag must have empty inputs");

  // The engine passes the suspended current continuation as the last argument
  // of the target, so only the arguments before it are on the stack.
  ArrayRef<Type> targetInputs = contSig->getInputs();
  FlatSymbolRefAttr currentCont =
      targetInputs.empty() ? nullptr : getContTypeName(targetInputs.back());
  if (!currentCont)
    return op.emitError("switch target must take a continuation reference as "
                        "its last argument");
  FailureOr<FunctionType> currentContSig =
      resolveContSig(op, currentCont, "switch current continuation");
  if (failed(currentContSig))
    return failure();
  if (contSig->getResults() != tagSig->getResults() ||
      currentContSig->getResults() != tagSig->getResults())
    return op.emitError("switch continuation and tag result types must match");

  SmallVector<Type> expected = llvm::to_vector(targetInputs.drop_back());
  expected.push_back(ContRefType::get(op.getContext(), op.getContTypeAttr()));
  if (failed(popValues(expected)))
    return failure();
  llvm::append_range(valueStack, currentContSig->getInputs());
  return success();
}

/// Parameters live in locals, so the function frame starts with an empty
/// stack.
LogicalResult StackVerifier::verifyFunction(FuncOp funcOp) {
  ArrayRef<Type> results = funcOp.getFuncType().getResults();
  return verifyFrame(funcOp, /*label=*/"", /*params=*/{}, results, results,
                     funcOp.getBody());
}

namespace {

struct VerifyWasmStack final : impl::VerifyWasmStackBase<VerifyWasmStack> {
  using VerifyWasmStackBase::VerifyWasmStackBase;

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    auto verifyFunctionsIn = [](auto container) {
      return llvm::all_of(container.template getOps<FuncOp>(), [](FuncOp func) {
        return succeeded(StackVerifier().verifyFunction(func));
      });
    };

    if (!verifyFunctionsIn(moduleOp) ||
        !llvm::all_of(moduleOp.getOps<wasmstack::ModuleOp>(),
                      verifyFunctionsIn))
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::wasmstack
