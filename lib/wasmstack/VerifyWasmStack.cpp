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
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir::wasmstack {

#define GEN_PASS_DEF_VERIFYWASMSTACK
#include "wasmstack/WasmStackPasses.h.inc"

namespace {

/// A function body or the body of a block, loop or if arm.
struct ControlFrame {
  Operation *op;
  /// Empty when the frame cannot be named by a branch.
  StringRef label;
  /// Types a branch to this frame must provide: the parameters of a loop,
  /// the results of every other frame.
  SmallVector<Type> branchTypes;
  SmallVector<Type> resultTypes;
  size_t stackHeightAtEntry;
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
  llvm::StringMap<size_t> labelToFrameIndex;
  /// Whether the stack is polymorphic because control cannot reach here.
  bool unreachable = false;
  Operation *currentOp = nullptr;

  size_t heightInFrame() const {
    return valueStack.size() - controlStack.back().stackHeightAtEntry;
  }
  LogicalResult popValue(Type expected);
  LogicalResult popAnyValue(Type &actual);
  LogicalResult popValues(ArrayRef<Type> expected);
  void markUnreachable();

  LogicalResult verifyFrame(Operation *op, StringRef label,
                            ArrayRef<Type> params, ArrayRef<Type> branchTypes,
                            ArrayRef<Type> results, Region &body);
  LogicalResult popControlFrame();
  ControlFrame *findLabelFrame(StringRef label);

  LogicalResult verifyStackOp(Operation *op);
  LogicalResult verifyBlockLike(Operation *op, StringRef label,
                                ArrayAttr paramTypes, ArrayAttr resultTypes,
                                Region &body, bool isLoop);
  LogicalResult verifyIf(IfOp op);
  LogicalResult verifyBr(BrOp op);
  LogicalResult verifyBrIf(BrIfOp op);
  LogicalResult verifyBrTable(BrTableOp op);
  LogicalResult verifyReturn();
  LogicalResult verifyContNew(ContNewOp op);
  LogicalResult verifyContBind(ContBindOp op);
  LogicalResult verifyResumeLike(Operation *op, FlatSymbolRefAttr contType,
                                 ArrayAttr handlers);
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
  auto tag = SymbolTable::lookupNearestSymbolFrom<TagOp>(op, ref);
  if (!tag) {
    op->emitError(context) << ": unknown wasmstack.tag symbol " << ref;
    return failure();
  }
  return tag.getType();
}

//===----------------------------------------------------------------------===//
// Value and control stacks
//===----------------------------------------------------------------------===//

LogicalResult StackVerifier::popValue(Type expected) {
  if (unreachable) {
    if (heightInFrame() > 0)
      valueStack.pop_back();
    return success();
  }

  if (heightInFrame() == 0)
    return currentOp->emitError("stack underflow: expected ")
           << expected << " but stack is empty at this frame level";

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
  if (unreachable)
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
  unreachable = true;
  controlStack.back().unreachable = true;
}

/// Verifies `body` in a new control frame whose stack starts with `params`,
/// leaving `results` on the stack.
LogicalResult StackVerifier::verifyFrame(Operation *op, StringRef label,
                                         ArrayRef<Type> params,
                                         ArrayRef<Type> branchTypes,
                                         ArrayRef<Type> results, Region &body) {
  if (!label.empty())
    labelToFrameIndex[label] = controlStack.size();
  controlStack.push_back({op, label, llvm::to_vector(branchTypes),
                          llvm::to_vector(results), valueStack.size()});
  valueStack.append(params.begin(), params.end());

  if (!body.empty())
    for (Operation &nested : body.front())
      if (failed(verifyStackOp(&nested)))
        return failure();
  return popControlFrame();
}

LogicalResult StackVerifier::popControlFrame() {
  ControlFrame &frame = controlStack.back();
  ArrayRef<Type> results = frame.resultTypes;

  if (!frame.unreachable && !unreachable) {
    if (heightInFrame() != results.size())
      return frame.op->emitError(
                 "stack height mismatch at frame exit: expected ")
             << results.size() << " values but got " << heightInFrame();

    ArrayRef<Type> actual =
        ArrayRef<Type>(valueStack).take_back(results.size());
    for (size_t i = 0; i < results.size(); ++i)
      if (!isSubtype(actual[i], results[i]))
        return frame.op->emitError("frame result type mismatch at index ")
               << i << ": expected " << results[i] << " but got " << actual[i];
  }

  if (!frame.label.empty())
    labelToFrameIndex.erase(frame.label);

  valueStack.resize(frame.stackHeightAtEntry);
  valueStack.append(results.begin(), results.end());

  controlStack.pop_back();
  unreachable = !controlStack.empty() && controlStack.back().unreachable;
  return success();
}

ControlFrame *StackVerifier::findLabelFrame(StringRef label) {
  auto it = labelToFrameIndex.find(label);
  return it == labelToFrameIndex.end() ? nullptr : &controlStack[it->second];
}

//===----------------------------------------------------------------------===//
// Operation verification
//===----------------------------------------------------------------------===//

LogicalResult StackVerifier::verifyStackOp(Operation *op) {
  currentOp = op;
  return llvm::TypeSwitch<Operation *, LogicalResult>(op)
      .Case([&](BlockOp block) {
        return verifyBlockLike(block, block.getLabel(), block.getParamTypes(),
                               block.getResultTypes(), block.getBody(),
                               /*isLoop=*/false);
      })
      .Case([&](LoopOp loop) {
        return verifyBlockLike(loop, loop.getLabel(), loop.getParamTypes(),
                               loop.getResultTypes(), loop.getBody(),
                               /*isLoop=*/true);
      })
      .Case([&](IfOp ifOp) { return verifyIf(ifOp); })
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
      .Case<ResumeOp, ResumeThrowOp>([&](auto resume) {
        return verifyResumeLike(resume, resume.getContTypeAttr(),
                                resume.getHandlers());
      })
      .Case([&](SuspendOp suspend) { return verifySuspend(suspend); })
      .Case([&](SwitchOp switchOp) { return verifySwitch(switchOp); })
      .Case([&](StackEffectOpInterface fixedEffect) {
        if (failed(popValues(fixedEffect.getStackInputTypes())))
          return failure();
        valueStack.append(fixedEffect.getStackOutputTypes());
        return success();
      })
      .Default([](Operation *) { return success(); });
}

LogicalResult StackVerifier::verifyBlockLike(Operation *op, StringRef label,
                                             ArrayAttr paramTypes,
                                             ArrayAttr resultTypes,
                                             Region &body, bool isLoop) {
  SmallVector<Type> params = typesOf(paramTypes);
  SmallVector<Type> results = typesOf(resultTypes);
  if (failed(popValues(params)))
    return failure();
  return verifyFrame(op, label, params, isLoop ? params : results, results,
                     body);
}

LogicalResult StackVerifier::verifyIf(IfOp op) {
  SmallVector<Type> params = typesOf(op.getParamTypes());
  SmallVector<Type> results = typesOf(op.getResultTypes());
  if (failed(popValue(i32Type(op))) || failed(popValues(params)))
    return failure();

  StringRef label = op.getLabel().value_or(StringRef());
  size_t heightBeforeArms = valueStack.size();
  bool wasUnreachable = unreachable;
  if (failed(
          verifyFrame(op, label, params, results, results, op.getThenBody())))
    return failure();

  if (op.getElseBody().empty()) {
    if (!results.empty() && !wasUnreachable)
      return op.emitError(
          "if without else cannot produce results unless unreachable");
    return success();
  }

  valueStack.resize(heightBeforeArms);
  unreachable = wasUnreachable;
  return verifyFrame(op, label, params, results, results, op.getElseBody());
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

  ArrayRef<Type> branchTypes = frame->branchTypes;
  if (heightInFrame() < branchTypes.size())
    return op.emitError("insufficient values for conditional branch: need ")
           << branchTypes.size() << " but only have " << heightInFrame();

  ArrayRef<Type> actual =
      ArrayRef<Type>(valueStack).take_back(branchTypes.size());
  for (size_t i = 0; i < branchTypes.size(); ++i)
    if (!isSubtype(actual[i], branchTypes[i]))
      return op.emitError("conditional branch type mismatch at index ")
             << i << ": expected " << branchTypes[i] << " but got "
             << actual[i];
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
    for (auto [targetType, expectedType] :
         llvm::zip_equal(targetTypes, expectedTypes))
      if (!isSubtype(targetType, expectedType) ||
          !isSubtype(expectedType, targetType))
        return op.emitError("branch table targets have inconsistent types");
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

LogicalResult StackVerifier::verifyContNew(ContNewOp op) {
  FailureOr<FunctionType> contSig =
      resolveContSig(op, op.getContTypeAttr(), "cont.new");
  if (failed(contSig))
    return failure();

  Type actual;
  if (failed(popAnyValue(actual)))
    return failure();

  auto funcRefType = dyn_cast<FuncRefType>(actual);
  if (!funcRefType)
    return op.emitError("cont.new expects funcref on stack, got ") << actual;

  Operation *funcSym =
      SymbolTable::lookupNearestSymbolFrom(op, funcRefType.getTypeName());
  if (auto func = dyn_cast_or_null<FuncOp>(funcSym)) {
    if (func.getFuncType() != *contSig)
      return op.emitError("funcref signature does not match continuation type");
  } else if (auto import = dyn_cast_or_null<FuncImportOp>(funcSym)) {
    if (import.getFuncType() != *contSig)
      return op.emitError(
          "imported funcref signature does not match continuation type");
  }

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
  if (srcSig->getResults() != dstSig->getResults())
    return op.emitError(
        "source and destination continuation result types must match");

  unsigned boundCount = srcSig->getNumInputs() - dstSig->getNumInputs();
  SmallVector<Type> expected = {nonNullContRef(op.getSrcContTypeAttr())};
  llvm::append_range(expected, srcSig->getInputs().take_front(boundCount));
  if (failed(popValues(expected)))
    return failure();

  valueStack.push_back(nonNullContRef(op.getDstContTypeAttr()));
  return success();
}

/// Verifies resume and resume_throw; only resume pushes the continuation's
/// results.
LogicalResult StackVerifier::verifyResumeLike(Operation *op,
                                              FlatSymbolRefAttr contType,
                                              ArrayAttr handlers) {
  StringRef name = op->getName().stripDialect();
  FailureOr<FunctionType> contSig = resolveContSig(op, contType, name);
  if (failed(contSig))
    return failure();

  SmallVector<Type> expected = llvm::to_vector(contSig->getInputs());
  expected.push_back(ContRefType::get(op->getContext(), contType));
  if (failed(popValues(expected)))
    return failure();

  for (Attribute handler : handlers) {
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
      continue;
    }
    if (failed(verifyLabelHandler(op, onLabel.getLabel(), *tagSig, *contSig)))
      return failure();
  }

  if (isa<ResumeOp>(op))
    valueStack.append(contSig->getResults().begin(),
                      contSig->getResults().end());
  return success();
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

  FlatSymbolRefAttr targetContRef;
  if (auto nonNull = dyn_cast<ContRefNonNullType>(targetTypes.back()))
    targetContRef = nonNull.getTypeName();
  else if (auto nullable = dyn_cast<ContRefType>(targetTypes.back()))
    targetContRef = nullable.getTypeName();
  else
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
  valueStack.append(tagSig->getResults().begin(), tagSig->getResults().end());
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

  SmallVector<Type> expected = llvm::to_vector(contSig->getInputs());
  expected.push_back(nonNullContRef(op.getContTypeAttr()));
  return popValues(expected);
}

/// Parameters live in locals, so the function frame starts with an empty
/// stack.
LogicalResult StackVerifier::verifyFunction(FuncOp funcOp) {
  ArrayRef<Type> results = funcOp.getFuncType().getResults();
  return verifyFrame(funcOp, /*label=*/"", /*params=*/{}, results, results,
                     funcOp.getBody());
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

namespace {

struct VerifyWasmStackPass
    : public impl::VerifyWasmStackBase<VerifyWasmStackPass> {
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
