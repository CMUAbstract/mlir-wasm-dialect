//===- WAMIOps.cpp - WAMI dialect operations --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements operations for the WAMI dialect.
//
//===----------------------------------------------------------------------===//

#include "WAMI/WAMIOps.h"
#include "WAMI/WAMIAttrs.h"
#include "WAMI/WAMIDialect.h"
#include "WAMI/WAMITypes.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSet.h"

#define GET_OP_CLASSES
#include "WAMI/WAMIOps.cpp.inc"

using namespace mlir;
using namespace mlir::wami;

static LogicalResult verifyTypeSequence(StringRef what, TypeRange actual,
                                        TypeRange expected, Operation *op) {
  if (actual.size() != expected.size()) {
    return op->emitError(what)
           << " arity mismatch: expected " << expected.size() << " but got "
           << actual.size();
  }

  for (auto [idx, actualType, expectedType] :
       llvm::enumerate(actual, expected)) {
    if (actualType != expectedType) {
      return op->emitError(what)
             << " type mismatch at index " << idx << ": expected "
             << expectedType << " but got " << actualType;
    }
  }

  return success();
}

/// Resolves \p ref to a SymbolOpT and returns the function type it declares.
/// The symbol op may not have been verified yet when its user is, so its
/// attributes are checked here rather than read through generated accessors.
template <typename SymbolOpT>
static FailureOr<FunctionType>
resolveFunctionTypeSymbol(Operation *op, FlatSymbolRefAttr ref,
                          StringRef context, StringRef symbolKind) {
  StringRef symbolOpName = SymbolOpT::getOperationName();
  auto symbolOp = SymbolTable::lookupNearestSymbolFrom<SymbolOpT>(op, ref);
  if (!symbolOp) {
    op->emitError(context) << ": unknown " << symbolOpName << " symbol " << ref;
    return failure();
  }

  auto typeAttr = symbolOp->template getAttrOfType<TypeAttr>("type");
  if (!typeAttr) {
    op->emitError(context) << ": " << symbolOpName << " " << ref
                           << " missing 'type' attribute";
    return failure();
  }

  auto fnType = dyn_cast<FunctionType>(typeAttr.getValue());
  if (!fnType) {
    op->emitError(context) << ": expected function type for " << symbolKind
                           << ref;
    return failure();
  }
  return fnType;
}

static FailureOr<FunctionType>
resolveTypeFuncSymbol(Operation *op, FlatSymbolRefAttr ref, StringRef context) {
  return resolveFunctionTypeSymbol<TypeFuncOp>(op, ref, context, "");
}

static FailureOr<FunctionType>
resolveTagSignature(Operation *op, FlatSymbolRefAttr ref, StringRef context) {
  return resolveFunctionTypeSymbol<TagOp>(op, ref, context, "tag ");
}

static FailureOr<FunctionType>
resolveContSignature(Operation *op, FlatSymbolRefAttr ref, StringRef context) {
  auto contType = SymbolTable::lookupNearestSymbolFrom<TypeContOp>(op, ref);
  if (!contType) {
    op->emitError(context) << ": unknown wami.type.cont symbol " << ref;
    return failure();
  }

  // Not getFuncTypeAttr(): the wami.type.cont may not have been verified yet.
  auto funcTypeRef = contType->getAttrOfType<FlatSymbolRefAttr>("func_type");
  if (!funcTypeRef) {
    op->emitError(context) << ": wami.type.cont " << ref
                           << " missing 'func_type' attribute";
    return failure();
  }

  return resolveTypeFuncSymbol(op, funcTypeRef, context);
}

static FailureOr<FunctionType>
resolveFuncRefSignature(Operation *op, FuncRefType funcRef, StringRef context) {
  FlatSymbolRefAttr funcRefSym = funcRef.getFuncName();
  Operation *funcSym = SymbolTable::lookupNearestSymbolFrom(op, funcRefSym);
  if (!funcSym) {
    op->emitError(context) << ": unknown function symbol " << funcRefSym;
    return failure();
  }

  if (auto funcOp = dyn_cast<wasmssa::FuncOp>(funcSym))
    return funcOp.getFunctionType();
  if (auto importOp = dyn_cast<wasmssa::FuncImportOp>(funcSym))
    return importOp.getType();

  op->emitError(context) << ": symbol " << funcRefSym
                         << " is not a wasmssa.func or wasmssa.import_func";
  return failure();
}

static LogicalResult verifyContValueType(Operation *op, ContType contValueType,
                                         FlatSymbolRefAttr expectedSym,
                                         StringRef context,
                                         bool requireNonNull) {
  if (requireNonNull && contValueType.getNullable())
    return op->emitError(context) << " requires non-null continuation";

  if (contValueType.getTypeName() != expectedSym) {
    return op->emitError(context)
           << ": continuation value type " << contValueType
           << " does not match symbol " << expectedSym;
  }
  return success();
}

static unsigned countEnclosingStructuredLabels(Operation *op) {
  unsigned depth = 0;
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (isa<wasmssa::BlockOp, wasmssa::LoopOp, wasmssa::IfOp>(parent))
      ++depth;
  }
  return depth;
}

static LogicalResult verifyResumeHandlers(Operation *op, ArrayAttr handlers,
                                          StringRef context) {
  llvm::StringSet<> seenTags;
  unsigned labelDepth = countEnclosingStructuredLabels(op);

  for (Attribute handlerAttr : handlers) {
    auto onLabel = dyn_cast<OnLabelHandlerAttr>(handlerAttr);
    auto onSwitch = dyn_cast<OnSwitchHandlerAttr>(handlerAttr);
    if (!onLabel && !onSwitch) {
      return op->emitError(
          "handlers must contain #wami.on_label or #wami.on_switch attributes");
    }

    FlatSymbolRefAttr tagRef = onLabel ? onLabel.getTag() : onSwitch.getTag();
    if (!seenTags.insert(tagRef.getValue()).second)
      return op->emitError("duplicate handler tag ") << tagRef;

    if (onLabel) {
      int64_t level = onLabel.getLevel();
      if (level < 0)
        return op->emitError("on_label level must be non-negative");
      if (static_cast<uint64_t>(level) >= labelDepth) {
        return op->emitError("on_label level ")
               << level << " exceeds enclosing structured label depth "
               << labelDepth;
      }
    }

    FailureOr<FunctionType> tagSig = resolveTagSignature(op, tagRef, context);
    if (failed(tagSig))
      return failure();
    if (onSwitch && !tagSig->getInputs().empty())
      return op->emitError("on_switch handler tag must have empty inputs");
  }

  return success();
}

/// Verifies the part shared by wami.resume and wami.resume_throw and returns
/// the signature of the resumed continuation.
template <typename ResumeOpT>
static FailureOr<FunctionType> verifyResumedContAndArgs(ResumeOpT op,
                                                        StringRef opLabel) {
  FailureOr<FunctionType> contSig =
      resolveContSignature(op, op.getContTypeAttr(), opLabel);
  if (failed(contSig))
    return failure();

  if (failed(verifyContValueType(op, op.getCont().getType(),
                                 op.getContTypeAttr(), opLabel,
                                 /*requireNonNull=*/false)))
    return failure();

  if (failed(verifyTypeSequence((opLabel + " argument types").str(),
                                op.getArgs().getTypes(), contSig->getInputs(),
                                op)))
    return failure();
  return contSig;
}

LogicalResult TypeContOp::verify() {
  if (failed(resolveTypeFuncSymbol(*this, getFuncTypeAttr(), "type.cont")))
    return failure();
  return success();
}

LogicalResult RefNullOp::verify() {
  if (auto contTy = dyn_cast<ContType>(getResult().getType());
      contTy && !contTy.getNullable()) {
    return emitOpError(
        "ref.null for continuation requires nullable continuation type");
  }

  return success();
}

LogicalResult ContNewOp::verify() {
  FlatSymbolRefAttr contTypeRef = getContTypeAttr();
  FailureOr<FunctionType> contSig =
      resolveContSignature(*this, contTypeRef, "cont.new");
  if (failed(contSig))
    return failure();

  FailureOr<FunctionType> funcSig =
      resolveFuncRefSignature(*this, getFunc().getType(), "cont.new");
  if (failed(funcSig))
    return failure();

  if (*funcSig != *contSig)
    return emitOpError("funcref signature does not match continuation type");

  ContType resultContTy = getResult().getType();
  if (resultContTy.getNullable())
    return emitOpError("cont.new result must be non-null continuation");

  if (resultContTy.getTypeName() != contTypeRef) {
    return emitOpError("result continuation type symbol ")
           << resultContTy.getTypeName()
           << " does not match cont_type attribute " << contTypeRef;
  }

  return success();
}

LogicalResult ContBindOp::verify() {
  FlatSymbolRefAttr srcRef = getSrcContTypeAttr();
  FlatSymbolRefAttr dstRef = getDstContTypeAttr();
  FailureOr<FunctionType> srcSig =
      resolveContSignature(*this, srcRef, "cont.bind source");
  FailureOr<FunctionType> dstSig =
      resolveContSignature(*this, dstRef, "cont.bind destination");
  if (failed(srcSig) || failed(dstSig))
    return failure();

  if (failed(verifyContValueType(*this, getCont().getType(), srcRef,
                                 "cont.bind", /*requireNonNull=*/true)))
    return failure();

  ContType resultContTy = getResult().getType();
  if (resultContTy.getNullable())
    return emitOpError("cont.bind result must be non-null continuation");
  if (resultContTy.getTypeName() != dstRef) {
    return emitOpError("result continuation symbol ")
           << resultContTy.getTypeName() << " does not match dst_cont_type "
           << dstRef;
  }

  TypeRange boundArgTypes = getBoundArgs().getTypes();
  ArrayRef<Type> srcInputs = srcSig->getInputs();
  ArrayRef<Type> dstInputs = dstSig->getInputs();

  if (srcInputs.size() != boundArgTypes.size() + dstInputs.size()) {
    return emitOpError("source continuation input arity must equal "
                       "bound_args + destination input arity");
  }
  ArrayRef<Type> boundInputTypes = srcInputs.take_front(boundArgTypes.size());
  ArrayRef<Type> remainingInputTypes =
      srcInputs.drop_front(boundArgTypes.size());

  for (auto [idx, argType, expectedType] :
       llvm::enumerate(boundArgTypes, boundInputTypes)) {
    if (argType != expectedType) {
      return emitOpError("bound argument type mismatch at index ")
             << idx << ": expected " << expectedType << " but got " << argType;
    }
  }

  for (auto [idx, dstTy, expectedType] :
       llvm::enumerate(dstInputs, remainingInputTypes)) {
    if (dstTy != expectedType) {
      return emitOpError("destination continuation input type mismatch at "
                         "index ")
             << idx << ": expected " << expectedType << " but got " << dstTy;
    }
  }

  return verifyTypeSequence("continuation result types", dstSig->getResults(),
                            srcSig->getResults(), *this);
}

LogicalResult SuspendOp::verify() {
  FailureOr<FunctionType> tagType =
      resolveTagSignature(*this, getTagAttr(), "suspend");
  if (failed(tagType))
    return failure();

  if (failed(verifyTypeSequence("suspend payload types",
                                getPayload().getTypes(), tagType->getInputs(),
                                *this)))
    return failure();

  return verifyTypeSequence("suspend result types", getResultTypes(),
                            tagType->getResults(), *this);
}

LogicalResult ResumeOp::verify() {
  FailureOr<FunctionType> contSig = verifyResumedContAndArgs(*this, "resume");
  if (failed(contSig))
    return failure();

  if (failed(verifyTypeSequence("resume result types", getResultTypes(),
                                contSig->getResults(), *this)))
    return failure();

  return verifyResumeHandlers(*this, getHandlers(), "resume handler");
}

LogicalResult ResumeThrowOp::verify() {
  if (failed(verifyResumedContAndArgs(*this, "resume_throw")))
    return failure();
  return verifyResumeHandlers(*this, getHandlers(), "resume_throw handler");
}

LogicalResult BarrierOp::verify() {
  auto yieldOp = dyn_cast<BarrierYieldOp>(getBody().front().getTerminator());
  if (!yieldOp)
    return emitOpError("barrier body must terminate with wami.barrier.yield");

  return verifyTypeSequence("barrier yield types",
                            yieldOp.getValues().getTypes(), getResultTypes(),
                            *this);
}
