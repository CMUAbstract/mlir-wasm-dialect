//===- CIRConvertInlineAsm.cpp - Inline assembly patterns -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Only statements whose template has no code but perhaps comments are
// supported. Such a statement emits no instruction; its only effect is that an
// output shares its location with the input tied to it.
//
//===----------------------------------------------------------------------===//

#include "../../ConversionSupport/ConversionUtils.h"
#include "../../ConversionSupport/MemoryAccess.h"
#include "../../Diagnostics.h"
#include "../CIRConversionPatterns.h"

#include "mlir/Dialect/UB/IR/UBOps.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

#include "llvm/ADT/StringExtras.h"

namespace mlir::cirtocore {

static bool isClobber(StringRef constraint) {
  return constraint.starts_with("~");
}
static bool isOutput(StringRef constraint) {
  return constraint.starts_with("=");
}
static bool isMemoryAddress(StringRef constraint) {
  return constraint.contains('*');
}

/// Finds the output that an input constraint such as `0` or `*0` names. Of
/// several alternatives, which `|` separates, the compiler may choose any, so
/// they have to agree. Returns nullopt if the input is not tied.
static FailureOr<std::optional<unsigned>> getTiedOutput(StringRef constraint,
                                                        Location loc) {
  if (!llvm::any_of(constraint, llvm::isDigit))
    return std::optional<unsigned>();
  SmallVector<StringRef> alternatives;
  constraint.ltrim('*').split(alternatives, '|');
  unsigned outputIndex = 0;
  if (!llvm::all_equal(alternatives) ||
      alternatives.front().getAsInteger(10, outputIndex))
    return unsupported(loc, "inline assembly constraint '" + constraint + "'");
  return std::optional(outputIndex);
}

namespace {

struct AsmOperand {
  Value value;
  Type sourceType;
  /// Whether the operand is the object `value` points to.
  bool isInMemory;

  Type getObjectType() const {
    return isInMemory ? cast<cir::PointerType>(sourceType).getPointee()
                      : sourceType;
  }
};

struct AsmOutput {
  /// Where the output lives; null when it is a result of the operation.
  std::optional<AsmOperand> address;
  std::optional<AsmOperand> tiedInput;
};

} // namespace

/// Pairs the constraints of `op` with its operands and results. As in LLVM,
/// constraints list the outputs first, and only memory outputs and inputs
/// consume an operand.
static FailureOr<SmallVector<AsmOutput>> collectOutputs(cir::InlineAsmOp op,
                                                        ValueRange operands) {
  Location loc = op.getLoc();
  SmallVector<AsmOutput> outputs;
  SmallVector<StringRef> constraints;
  op.getConstraints().split(constraints, ',', /*MaxSplit=*/-1,
                            /*KeepEmpty=*/false);
  unsigned nextOperand = 0;
  for (StringRef constraint : constraints) {
    if (isClobber(constraint))
      continue;
    std::optional<AsmOperand> operand;
    if (!isOutput(constraint) || isMemoryAddress(constraint)) {
      if (nextOperand == operands.size())
        return unsupported(loc, "inline assembly constraints '" +
                                    op.getConstraints() + "'");
      operand = AsmOperand{operands[nextOperand],
                           op->getOperand(nextOperand).getType(),
                           isMemoryAddress(constraint)};
      ++nextOperand;
    }
    if (isOutput(constraint)) {
      outputs.push_back({operand, std::nullopt});
      continue;
    }
    FailureOr<std::optional<unsigned>> tiedOutput =
        getTiedOutput(constraint, loc);
    if (failed(tiedOutput))
      return failure();
    if (!*tiedOutput)
      continue;
    if (**tiedOutput >= outputs.size())
      return unsupported(loc,
                         "inline assembly constraint '" + constraint + "'");
    outputs[**tiedOutput].tiedInput = operand;
  }
  if (nextOperand != operands.size())
    return unsupported(loc, "inline assembly constraints '" +
                                op.getConstraints() + "'");
  return outputs;
}

/// The statement takes its inputs before it produces any output, which may
/// overwrite them.
static LogicalResult loadTiedInputs(ConversionContext &context,
                                    OpBuilder &builder, Location loc,
                                    MutableArrayRef<AsmOutput> outputs) {
  for (AsmOutput &output : outputs) {
    if (!output.tiedInput || !output.tiedInput->isInMemory)
      continue;
    Type type = output.tiedInput->getObjectType();
    FailureOr<Value> value =
        loadValue(context, builder, loc, type, output.tiedInput->value,
                  {/*alignment=*/1});
    if (failed(value))
      return failure();
    output.tiedInput = AsmOperand{*value, type, /*isInMemory=*/false};
  }
  return success();
}

/// Reinterprets the location that holds `input` as a value of the ClangIR type
/// `outputType`.
static FailureOr<Value> passThroughLocation(ConversionContext &context,
                                            OpBuilder &builder, Location loc,
                                            const AsmOperand &input,
                                            Type outputType) {
  if (input.sourceType == outputType)
    return input.value;
  if (!isAggregateType(input.sourceType) && !isAggregateType(outputType)) {
    FailureOr<Type> coreType = context.convertType(outputType, loc);
    if (failed(coreType))
      return failure();
    if (input.value.getType() == *coreType)
      return input.value;
    auto integer = dyn_cast<IntegerType>(*coreType);
    if (integer && isa<IntegerType>(input.value.getType()))
      return resizeInteger(builder, loc, input.value, integer.getWidth(),
                           isSignedInteger(input.sourceType));
  }
  return unsupported(loc, "inline assembly output of " + describe(outputType) +
                              " tied to an input of " +
                              describe(input.sourceType));
}

namespace {

struct InlineAsmOpLowering : CIRToCorePattern<cir::InlineAsmOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::InlineAsmOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!containsNoCode(op.getAsmString()))
      return unsupported(op.getLoc(), "inline assembly with template '" +
                                          op.getAsmString() + "'");
    FailureOr<SmallVector<AsmOutput>> outputs =
        collectOutputs(op, adaptor.getOperands());
    if (failed(outputs) ||
        failed(loadTiedInputs(context, rewriter, op.getLoc(), *outputs)) ||
        failed(storeMemoryOutputs(op, *outputs, rewriter)))
      return failure();
    if (op.getNumResults() == 0) {
      rewriter.eraseOp(op);
      return success();
    }
    FailureOr<Value> result = createResult(op, *outputs, rewriter);
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, *result);
    return success();
  }

private:
  /// A memory output without a tied input keeps its contents.
  LogicalResult storeMemoryOutputs(cir::InlineAsmOp op,
                                   ArrayRef<AsmOutput> outputs,
                                   OpBuilder &builder) const {
    Location loc = op.getLoc();
    for (const AsmOutput &output : outputs) {
      if (!output.address || !output.tiedInput)
        continue;
      Type type = output.address->getObjectType();
      FailureOr<Value> value =
          passThroughLocation(context, builder, loc, *output.tiedInput, type);
      if (failed(value) ||
          failed(storeValue(context, builder, loc, type, *value,
                            output.address->value, {/*alignment=*/1})))
        return failure();
    }
    return success();
  }

  FailureOr<Value> createResult(cir::InlineAsmOp op,
                                ArrayRef<AsmOutput> outputs,
                                OpBuilder &builder) const {
    Location loc = op.getLoc();
    SmallVector<AsmOutput> registers = llvm::filter_to_vector(
        outputs, [](const AsmOutput &output) { return !output.address; });
    Type resultType = op->getResult(0).getType();
    if (registers.size() == 1)
      return createRegisterOutput(registers.front(), resultType, loc, builder);
    auto record = dyn_cast<cir::RecordType>(resultType);
    if (!record || record.getNumElements() != registers.size())
      return unsupported(loc, "inline assembly result " + describe(resultType));

    Value object = createTemporary(context, builder, loc, record);
    for (auto [index, output] : llvm::enumerate(registers)) {
      if (!output.tiedInput)
        continue;
      Type type = record.getElementType(index);
      FailureOr<Value> value = createRegisterOutput(output, type, loc, builder);
      Value address =
          offsetAddress(builder, loc, object,
                        context.getLayout().memberOffset(record, index));
      if (failed(value) ||
          failed(storeValue(context, builder, loc, type, *value, address)))
        return failure();
    }
    return object;
  }

  FailureOr<Value> createRegisterOutput(const AsmOutput &output, Type type,
                                        Location loc,
                                        OpBuilder &builder) const {
    if (output.tiedInput)
      return passThroughLocation(context, builder, loc, *output.tiedInput,
                                 type);
    if (isAggregateType(type))
      return createTemporary(context, builder, loc, type);
    FailureOr<Type> coreType = context.convertType(type, loc);
    if (failed(coreType))
      return failure();
    return Value(ub::PoisonOp::create(builder, loc, *coreType));
  }
};

} // namespace

void populateCIRConvertInlineAsmPatterns(ConversionContext &context,
                                         RewritePatternSet &patterns) {
  patterns.add<InlineAsmOpLowering>(context, patterns.getContext());
}

} // namespace mlir::cirtocore
