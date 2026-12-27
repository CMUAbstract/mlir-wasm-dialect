//===- CIRConvertCalls.cpp - ClangIR call patterns --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../ConversionSupport/MemoryAccess.h"
#include "../ConversionSupport/PassedValues.h"
#include "../Diagnostics.h"
#include "CIRConversionPatterns.h"
#include "CIRConvertVarArgs.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/UB/IR/UBOps.h"

namespace mlir::cirtocore {

static Value createZero(OpBuilder &builder, Location loc, Type type) {
  return arith::ConstantOp::create(builder, loc, type,
                                   builder.getZeroAttr(type));
}

static ArrayRef<Type> getArgumentTypes(const LoweredSignature &signature) {
  return signature.coreType.getInputs().drop_front(
      signature.firstParameterIndex());
}

/// The type a direct call has in the source. ClangIR does not check a call of
/// an unprototyped function against the callee, so only a variadic callee can
/// tell which arguments are the variadic ones.
static cir::FuncType getDirectCalleeType(cir::CallOp op,
                                         const FunctionSymbol &callee) {
  if (callee.type.isVarArg())
    return callee.type;
  Type resultType = op.getNumResults() == 0
                        ? cir::VoidType::get(op.getContext())
                        : op.getResult().getType();
  return cir::FuncType::get(llvm::to_vector(op.getArgOperands().getTypes()),
                            resultType);
}

namespace {

/// A call lowered according to what the call site knows about its callee.
struct LoweredCall {
  LoweredSignature signature;
  /// Memory for a result returned through a pointer; null otherwise.
  Value resultSlot;
  /// The wasm-level arguments that follow the result pointer.
  SmallVector<Value> arguments;
  /// The wasm-level result; null if there is none.
  Value result;

  SmallVector<Value> getOperands(Value slot) const {
    SmallVector<Value> operands;
    if (slot)
      operands.push_back(slot);
    llvm::append_range(operands, arguments);
    return operands;
  }
};

struct CallOpLowering : CIRToCorePattern<cir::CallOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> operands = llvm::to_vector(adaptor.getOperands());
    FailureOr<LoweredCall> call =
        op.isIndirect() ? convertIndirectCall(op, operands, rewriter)
                        : convertDirectCall(op, operands, rewriter);
    if (failed(call))
      return failure();
    if (op.getNumResults() == 0) {
      rewriter.eraseOp(op);
      return success();
    }
    FailureOr<Value> result = receiveResult(op.getLoc(), *call, rewriter);
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, *result);
    return success();
  }

private:
  FailureOr<LoweredCall> convertDirectCall(cir::CallOp op,
                                           ArrayRef<Value> arguments,
                                           OpBuilder &builder) const;
  FailureOr<LoweredCall> convertIndirectCall(cir::CallOp op,
                                             ArrayRef<Value> operands,
                                             OpBuilder &builder) const;
  FailureOr<LoweredCall> lowerArguments(cir::CallOp op,
                                        cir::FuncType calledType,
                                        ArrayRef<Value> arguments,
                                        OpBuilder &builder) const;
  LogicalResult callKnownFunction(cir::CallOp op, const FunctionSymbol &callee,
                                  LoweredCall &call, OpBuilder &builder) const;
  bool isResultAdaptable(const ValuePassing &expected,
                         const ValuePassing &actual) const;
  bool isAdaptable(const LoweredSignature &call,
                   const LoweredSignature &callee) const;
  FailureOr<Value> receiveResult(Location loc, const LoweredCall &call,
                                 OpBuilder &builder) const;
};

} // namespace

FailureOr<LoweredCall>
CallOpLowering::lowerArguments(cir::CallOp op, cir::FuncType calledType,
                               ArrayRef<Value> arguments,
                               OpBuilder &builder) const {
  Location loc = op.getLoc();
  FailureOr<LoweredSignature> signature = context.getABI().lowerSignature(
      calledType, {op.getArgAttrsAttr(), op.getResAttrsAttr()}, loc);
  if (failed(signature))
    return failure();
  size_t fixedCount = signature->parameters.size();
  if (arguments.size() < fixedCount)
    return unsupported(loc, "call with fewer arguments than parameters");
  if (arguments.size() > fixedCount && !signature->isVariadic)
    return unsupported(loc, "call with more arguments than parameters");

  LoweredCall call;
  call.signature = *signature;
  if (call.signature.returnsThroughPointer())
    call.resultSlot = createTemporary(context, builder, loc,
                                      call.signature.result.sourceType);
  for (auto [passing, argument] : llvm::zip_equal(
           call.signature.parameters, arguments.take_front(fixedCount))) {
    FailureOr<SmallVector<Value>> passed =
        createPassedValues(context, builder, loc, passing, argument);
    if (failed(passed))
      return failure();
    llvm::append_range(call.arguments, *passed);
  }
  if (call.signature.isVariadic) {
    FailureOr<Value> buffer = createVariadicBuffer(
        context, builder, loc,
        TypeRange(op.getArgOperands().getTypes()).drop_front(fixedCount),
        arguments.drop_front(fixedCount));
    if (failed(buffer))
      return failure();
    call.arguments.push_back(*buffer);
  }
  return call;
}

/// Whether a caller that wants an `expected` result can live with an `actual`
/// one. A result only one side knows about is dropped or made up.
bool CallOpLowering::isResultAdaptable(const ValuePassing &expected,
                                       const ValuePassing &actual) const {
  if (expected.kind == PassingKind::Ignore ||
      actual.kind == PassingKind::Ignore)
    return true;
  if (expected.kind != PassingKind::SRet || actual.kind != PassingKind::SRet)
    return expected.abiType == actual.abiType;
  return context.getLayout().sizeOf(expected.sourceType) ==
         context.getLayout().sizeOf(actual.sourceType);
}

/// Whether a call site written for the signature `call` can run a function
/// with the signature `callee` once surplus arguments are dropped and missing
/// ones are made up, as C implementations traditionally allow for unprototyped
/// calls.
bool CallOpLowering::isAdaptable(const LoweredSignature &call,
                                 const LoweredSignature &callee) const {
  ArrayRef<Type> passed = getArgumentTypes(call);
  ArrayRef<Type> wanted = getArgumentTypes(callee);
  size_t commonCount = std::min(passed.size(), wanted.size());
  return passed.take_front(commonCount) == wanted.take_front(commonCount) &&
         isResultAdaptable(call.result, callee.result);
}

/// Calls a function of this module on behalf of a call site that may have
/// been written against a different, unprototyped view of it. A mismatch that
/// cannot be bridged traps at run time, as a wasm signature check would.
LogicalResult CallOpLowering::callKnownFunction(cir::CallOp op,
                                                const FunctionSymbol &callee,
                                                LoweredCall &call,
                                                OpBuilder &builder) const {
  Location loc = op.getLoc();
  // lower-setjmp gives its second return to the C library's setjmp and to no
  // other function.
  bool isLibrarySetjmp = !callee.isDefinition && callee.coreName == "setjmp";
  if (op->hasAttr(cir::CIRDialect::getReturnsTwiceAttrName()) &&
      !isLibrarySetjmp)
    return unsupported(loc, "nonlocal jump through @" + callee.coreName);
  FailureOr<LoweredSignature> signature = context.lowerSignature(callee, loc);
  if (failed(signature))
    return failure();

  if (!isAdaptable(call.signature, *signature)) {
    wami::TrapOp::create(builder, loc);
  } else {
    ArrayRef<Type> wanted = getArgumentTypes(*signature);
    if (call.arguments.size() > wanted.size())
      call.arguments.truncate(wanted.size());
    for (Type missing : wanted.drop_front(call.arguments.size()))
      call.arguments.push_back(createZero(builder, loc, missing));
    Value slot;
    if (signature->returnsThroughPointer())
      slot = call.resultSlot ? call.resultSlot
                             : createTemporary(context, builder, loc,
                                               signature->result.sourceType);
    auto coreCall = func::CallOp::create(builder, loc, callee.coreName,
                                         signature->coreType.getResults(),
                                         call.getOperands(slot));
    if (call.signature.result.abiType && signature->result.abiType)
      call.result = coreCall.getResult(0);
  }
  if (call.signature.result.abiType && !call.result)
    call.result =
        ub::PoisonOp::create(builder, loc, call.signature.result.abiType);
  return success();
}

FailureOr<LoweredCall>
CallOpLowering::convertDirectCall(cir::CallOp op, ArrayRef<Value> arguments,
                                  OpBuilder &builder) const {
  StringRef calleeName = *op.getCallee();
  const FunctionSymbol *callee = context.lookupFunction(calleeName);
  if (!callee)
    return unsupported(op.getLoc(),
                       "call of undeclared function @" + calleeName);
  FailureOr<LoweredCall> call =
      lowerArguments(op, getDirectCalleeType(op, *callee), arguments, builder);
  if (failed(call) || failed(callKnownFunction(op, *callee, *call, builder)))
    return failure();
  return call;
}

FailureOr<LoweredCall>
CallOpLowering::convertIndirectCall(cir::CallOp op, ArrayRef<Value> operands,
                                    OpBuilder &builder) const {
  auto calleeType = cast<cir::PointerType>(op.getIndirectCall().getType());
  auto functionType = dyn_cast<cir::FuncType>(calleeType.getPointee());
  if (!functionType)
    return unsupported(op.getLoc(),
                       "indirect call through " + describe(calleeType));
  Value calleeAddress = operands.front();
  FailureOr<LoweredCall> call =
      lowerArguments(op, functionType, operands.drop_front(), builder);
  if (failed(call))
    return failure();

  const FunctionSymbol *knownCallee = nullptr;
  if (auto address = calleeAddress.getDefiningOp<wami::FuncAddressOp>())
    knownCallee = context.lookupFunctionByCoreName(address.getFunction());
  if (knownCallee) {
    if (failed(callKnownFunction(op, *knownCallee, *call, builder)))
      return failure();
    return call;
  }
  auto coreCall = wami::CallIndirectOp::create(
      builder, op.getLoc(), call->signature.coreType.getResults(),
      calleeAddress, call->getOperands(call->resultSlot));
  if (call->signature.result.abiType)
    call->result = coreCall.getResult(0);
  return call;
}

/// The slot of an aggregate result is private to this call site, so its address
/// can stand for the value without another copy.
FailureOr<Value> CallOpLowering::receiveResult(Location loc,
                                               const LoweredCall &call,
                                               OpBuilder &builder) const {
  const ValuePassing &result = call.signature.result;
  if (result.kind != PassingKind::SRet)
    return createReceivedValue(context, builder, loc, result,
                               call.result ? ValueRange(call.result)
                                           : ValueRange());
  if (isAggregateType(result.sourceType))
    return call.resultSlot;
  return loadValue(context, builder, loc, result.sourceType, call.resultSlot);
}

void populateCIRConvertCallsPatterns(ConversionContext &context,
                                     RewritePatternSet &patterns) {
  patterns.add<CallOpLowering>(context, patterns.getContext());
}

} // namespace mlir::cirtocore
