//===- WAMIConvertScf.cpp - SCF to WasmSSA conversion ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../WasmNumericTypes.h"
#include "WAMIConversionPatterns.h"
#include "WAMIConversionUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"

namespace mlir::wami {

/// Check if lb < ub can be proven for constant bounds, meaning the loop body
/// always executes at least once (no guard needed, tail-controlled is safe).
static bool hasPositiveTripCount(scf::ForOp forOp) {
  IntegerAttr lb = getArithConstantIntegerAttr(forOp.getLowerBound());
  IntegerAttr ub = getArithConstantIntegerAttr(forOp.getUpperBound());
  if (!lb || !ub)
    return false;
  return forOp.getUnsignedCmp() ? lb.getValue().ult(ub.getValue())
                                : lb.getValue().slt(ub.getValue());
}

/// Returns true if the lowered loop keeps the induction variable, which is
/// narrower than its WebAssembly type, sign-extended to compare it.
static bool hasSignExtendedInductionVar(scf::ForOp forOp) {
  auto type = dyn_cast<IntegerType>(forOp.getInductionVar().getType());
  return type && !forOp.getUnsignedCmp() && type.getWidth() != 32 &&
         type.getWidth() != 64;
}

/// Returns the i32 result of comparing the induction variable `lhs` of `forOp`
/// with its upper bound.
static Value createIsBelowBound(scf::ForOp forOp, Value lhs, Value upperBound,
                                ConversionPatternRewriter &rewriter) {
  Location loc = forOp.getLoc();
  if (forOp.getUnsignedCmp())
    return wasmssa::LtUIOp::create(rewriter, loc, lhs, upperBound);
  return wasmssa::LtSIOp::create(rewriter, loc, lhs, upperBound);
}

/// Splits the insertion block at the insertion point and returns the
/// continuation block, which takes `resultTypes` as arguments. The insertion
/// point is left at the end of the original block.
static Block *splitBlockForResults(ConversionPatternRewriter &rewriter,
                                   ArrayRef<Type> resultTypes, Location loc) {
  Block *currentBlock = rewriter.getInsertionBlock();
  Block *continuation =
      rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
  for (Type type : resultTypes)
    continuation->addArgument(type, loc);
  rewriter.setInsertionPointToEnd(currentBlock);
  return continuation;
}

/// Moves the ops of `source` except its terminator to the end of the insertion
/// block, with `argReplacements` in place of the block arguments.
static void moveBody(Block *source, ValueRange argReplacements,
                     ConversionPatternRewriter &rewriter) {
  for (auto [arg, replacement] :
       llvm::zip_equal(source->getArguments(), argReplacements))
    rewriter.replaceAllUsesWith(arg, replacement);
  Block *dest = rewriter.getInsertionBlock();
  for (Operation &bodyOp :
       llvm::make_early_inc_range(source->without_terminator()))
    rewriter.moveOpBefore(&bodyOp, dest, dest->end());
}

/// Moves the body of `source`, which ends in scf.yield, to the end of the
/// insertion block and returns the yielded values normalized to `types`.
static SmallVector<Value>
moveBodyAndNormalizeYielded(Block *source, ValueRange argReplacements,
                            ArrayRef<Type> types, Location loc,
                            ConversionPatternRewriter &rewriter) {
  moveBody(source, argReplacements, rewriter);
  auto yieldOp = cast<scf::YieldOp>(source->getTerminator());
  SmallVector<Value> yielded(yieldOp.getOperands());
  rewriter.eraseOp(yieldOp);
  return normalizeOperandsToTypes(yielded, types, loc, rewriter);
}

/// Creates `block(inits) { loop { ... } }` at the insertion point, with the
/// block's results going to `successor`, and leaves the insertion point in the
/// loop body. The loop is only ever left through a branch, so the block it
/// would fall through to is unreachable. To be well typed, that block returns
/// the block arguments after the first `numNonResultArgs`, or zeros if these do
/// not have the result types.
static wasmssa::LoopOp createLoopInBlock(ConversionPatternRewriter &rewriter,
                                         Location loc, ValueRange inits,
                                         Block *successor,
                                         unsigned numNonResultArgs) {
  auto blockOp = wasmssa::BlockOp::create(rewriter, loc, inits, successor);
  Block *blockEntry = blockOp.createBlock();

  Block *unreachableExit = rewriter.createBlock(&blockOp.getBody());
  SmallVector<Value> neverReturned(
      blockEntry->getArguments().drop_front(numNonResultArgs));
  if (TypeRange(neverReturned) != successor->getArgumentTypes()) {
    neverReturned.clear();
    for (Type type : successor->getArgumentTypes())
      neverReturned.push_back(createZeroConstant(type, loc, rewriter));
  }
  wasmssa::BlockReturnOp::create(rewriter, loc, neverReturned);

  rewriter.setInsertionPointToEnd(blockEntry);
  auto loopOp = wasmssa::LoopOp::create(
      rewriter, loc, blockEntry->getArguments(), unreachableExit);
  rewriter.setInsertionPointToEnd(loopOp.createBlock());
  return loopOp;
}

namespace {

struct IfOpLowering : public OpConversionPattern<scf::IfOp> {
  using OpConversionPattern<scf::IfOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::IfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    SmallVector<Type> resultTypes;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), resultTypes)))
      return rewriter.notifyMatchFailure(op, "unsupported result type");

    Value condition = ensureI32Condition(adaptor.getCondition(), loc, rewriter);

    Block *afterBlock = splitBlockForResults(rewriter, resultTypes, loc);
    auto ifOp = wasmssa::IfOp::create(rewriter, loc, condition,
                                      /*inputs=*/ValueRange{}, afterBlock);

    rewriter.setInsertionPointToEnd(ifOp.createIfBlock());
    wasmssa::BlockReturnOp::create(
        rewriter, loc,
        moveBodyAndNormalizeYielded(&op.getThenRegion().front(),
                                    /*argReplacements=*/{}, resultTypes, loc,
                                    rewriter));

    rewriter.setInsertionPointToEnd(ifOp.createElseBlock());
    SmallVector<Value> elseYielded;
    if (!op.getElseRegion().empty())
      elseYielded = moveBodyAndNormalizeYielded(&op.getElseRegion().front(),
                                                /*argReplacements=*/{},
                                                resultTypes, loc, rewriter);
    wasmssa::BlockReturnOp::create(rewriter, loc, elseYielded);

    rewriter.replaceOp(op, afterBlock->getArguments());
    return success();
  }
};

/// ForOp lowering with two strategies:
///
/// **Tail-controlled** (constant bounds with lb < ub):
///   block @exit
///     loop @loop
///       <body>
///       nextI = add i, step
///       continueCond = lt_si nextI, ub
///       br_if @loop                         // conditional back-edge (hot)
///       br @exit                            // unconditional exit (cold)
///     end
///   end
///   Binaryen folds br_if + br into a single br_if, eliminating 1 branch/iter.
///
/// **Guarded tail-controlled** (dynamic bounds):
///   if (lt_si lb, ub)                       // guard: skip if zero trips
///     block @exit
///       loop @loop
///         <body>
///         nextI = add i, step
///         continueCond = lt_si nextI, ub
///         br_if @loop                       // conditional back-edge (hot)
///         br @exit                          // unconditional exit (cold)
///       end
///     end
///   else
///     <init values>                         // zero-trip: return init values
///   end
///   IfOp guard wraps a tail-controlled body; avoids per-iteration exit check.
struct ForOpLowering : public OpConversionPattern<scf::ForOp> {
  using OpConversionPattern<scf::ForOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    LoopOperands loop;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(),
                                                loop.resultTypes)))
      return rewriter.notifyMatchFailure(op, "unsupported result type");

    Type inductionType =
        getTypeConverter()->convertType(op.getInductionVar().getType());
    if (!inductionType)
      return rewriter.notifyMatchFailure(op,
                                         "unsupported induction variable type");

    if (hasSignExtendedInductionVar(op)) {
      loop.lowerBound = arith::ExtSIOp::create(rewriter, loc, inductionType,
                                               op.getLowerBound());
      loop.upperBound = arith::ExtSIOp::create(rewriter, loc, inductionType,
                                               op.getUpperBound());
    } else {
      loop.lowerBound = normalizeToType(adaptor.getLowerBound(), inductionType,
                                        loc, rewriter);
      loop.upperBound = normalizeToType(adaptor.getUpperBound(), inductionType,
                                        loc, rewriter);
    }
    loop.step =
        normalizeToType(adaptor.getStep(), inductionType, loc, rewriter);
    loop.initArgs = normalizeOperandsToTypes(adaptor.getInitArgs(),
                                             loop.resultTypes, loc, rewriter);

    if (hasPositiveTripCount(op)) {
      Block *afterBlock = splitBlockForResults(rewriter, loop.resultTypes, loc);
      buildTailControlledLoop(op, loop, afterBlock, rewriter);
      rewriter.replaceOp(op, afterBlock->getArguments());
      return success();
    }

    Value loopExecutes =
        createIsBelowBound(op, loop.lowerBound, loop.upperBound, rewriter);
    Block *afterIfBlock = splitBlockForResults(rewriter, loop.resultTypes, loc);
    auto ifOp = wasmssa::IfOp::create(rewriter, loc, loopExecutes,
                                      /*inputs=*/ValueRange{}, afterIfBlock);

    rewriter.setInsertionPointToEnd(ifOp.createElseBlock());
    wasmssa::BlockReturnOp::create(rewriter, loc, loop.initArgs);

    Block *thenBlock = ifOp.createIfBlock();
    rewriter.setInsertionPointToEnd(thenBlock);
    Block *afterLoopBlock =
        splitBlockForResults(rewriter, loop.resultTypes, loc);
    rewriter.setInsertionPointToEnd(afterLoopBlock);
    wasmssa::BlockReturnOp::create(rewriter, loc,
                                   afterLoopBlock->getArguments());
    rewriter.setInsertionPointToEnd(thenBlock);
    buildTailControlledLoop(op, loop, afterLoopBlock, rewriter);

    rewriter.replaceOp(op, afterIfBlock->getArguments());
    return success();
  }

private:
  /// The operands of an scf.for, normalized to their WebAssembly types.
  struct LoopOperands {
    Value lowerBound, upperBound, step;
    SmallVector<Value> initArgs;
    SmallVector<Type> resultTypes;
  };

  /// Builds `block @exit { loop @loop { <body>; br_if @loop; br @exit } }` at
  /// the insertion point. The loop results go to `successor`.
  void buildTailControlledLoop(scf::ForOp op, const LoopOperands &loop,
                               Block *successor,
                               ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    SmallVector<Value> loopInits{loop.lowerBound};
    llvm::append_range(loopInits, loop.initArgs);
    wasmssa::LoopOp loopOp = createLoopInBlock(
        rewriter, loc, loopInits, successor, /*numNonResultArgs=*/1);
    Block *loopBody = rewriter.getInsertionBlock();

    Value inductionVar = loopBody->getArgument(0);
    SmallVector<Value> bodyArgs(loopBody->getArguments());
    if (hasSignExtendedInductionVar(op))
      bodyArgs[0] = arith::TruncIOp::create(
          rewriter, loc, op.getInductionVar().getType(), inductionVar);
    SmallVector<Value> yielded = moveBodyAndNormalizeYielded(
        op.getBody(), bodyArgs, loop.resultTypes, loc, rewriter);

    Value nextInduction =
        wasmssa::AddOp::create(rewriter, loc, inductionVar, loop.step);
    Value continueCond =
        createIsBelowBound(op, nextInduction, loop.upperBound, rewriter);
    SmallVector<Value> continueValues{nextInduction};
    llvm::append_range(continueValues, yielded);

    Block *exitBlock = rewriter.createBlock(&loopOp.getBody());
    rewriter.setInsertionPointToEnd(loopBody);
    wasmssa::BranchIfOp::create(rewriter, loc, continueCond,
                                /*exitLevel=*/0, continueValues, exitBlock);

    // Unconditional exit via always-true BranchIfOp to level 1 (@exit block).
    // Binaryen folds br_if(const 1) into br, then merges br_if @loop + br @exit
    // into a single br_if @loop.
    rewriter.setInsertionPointToEnd(exitBlock);
    Value constTrue =
        wasmssa::ConstOp::create(rewriter, loc, rewriter.getI32IntegerAttr(1));
    Block *unreachableBlock = rewriter.createBlock(&loopOp.getBody());
    rewriter.setInsertionPointToEnd(exitBlock);
    wasmssa::BranchIfOp::create(rewriter, loc, constTrue,
                                /*exitLevel=*/1, yielded, unreachableBlock);

    rewriter.setInsertionPointToEnd(unreachableBlock);
    wasmssa::BlockReturnOp::create(
        rewriter, loc, SmallVector<Value>(loopBody->getArguments()));
  }
};

struct WhileOpLowering : public OpConversionPattern<scf::WhileOp> {
  using OpConversionPattern<scf::WhileOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::WhileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    SmallVector<Type> beforeTypes, resultTypes;
    if (failed(getTypeConverter()->convertTypes(
            op.getBefore().getArgumentTypes(), beforeTypes)) ||
        failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), resultTypes)))
      return rewriter.notifyMatchFailure(op, "unsupported loop value type");
    if (beforeTypes != resultTypes &&
        !llvm::all_of(resultTypes, isWasmNumericType))
      return rewriter.notifyMatchFailure(
          op, "loop results that differ from the loop-carried values must be "
              "of a WebAssembly numeric type");

    SmallVector<Value> inits = normalizeOperandsToTypes(
        adaptor.getInits(), beforeTypes, loc, rewriter);

    Block *afterBlock = splitBlockForResults(rewriter, resultTypes, loc);
    wasmssa::LoopOp loopOp = createLoopInBlock(rewriter, loc, inits, afterBlock,
                                               /*numNonResultArgs=*/0);
    Block *loopBody = rewriter.getInsertionBlock();

    Block *beforeBody = op.getBeforeBody();
    moveBody(beforeBody, loopBody->getArguments(), rewriter);
    auto conditionOp = cast<scf::ConditionOp>(beforeBody->getTerminator());
    Value cond = ensureI32Condition(conditionOp.getCondition(), loc, rewriter);
    SmallVector<Value> condArgs = normalizeOperandsToTypes(
        conditionOp.getArgs(), resultTypes, loc, rewriter);
    rewriter.eraseOp(conditionOp);

    Block *bodyBlock = rewriter.createBlock(&loopOp.getBody());
    rewriter.setInsertionPointToEnd(loopBody);
    Value notCond = wasmssa::EqzOp::create(rewriter, loc, cond);
    wasmssa::BranchIfOp::create(rewriter, loc, notCond,
                                /*exitLevel=*/1, condArgs, bodyBlock);

    rewriter.setInsertionPointToEnd(bodyBlock);
    wasmssa::BlockReturnOp::create(
        rewriter, loc,
        moveBodyAndNormalizeYielded(op.getAfterBody(), condArgs, beforeTypes,
                                    loc, rewriter));

    rewriter.replaceOp(op, afterBlock->getArguments());
    return success();
  }
};

struct ExecuteRegionOpLowering
    : public OpConversionPattern<scf::ExecuteRegionOp> {
  using OpConversionPattern<scf::ExecuteRegionOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::ExecuteRegionOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (!op.getRegion().hasOneBlock() ||
        !isa<scf::YieldOp>(op.getRegion().front().getTerminator()))
      return rewriter.notifyMatchFailure(
          op, "execute_region with unstructured control flow; run "
              "lift-cf-to-scf first");
    SmallVector<Type> resultTypes;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), resultTypes)))
      return rewriter.notifyMatchFailure(op, "unsupported result type");

    Block *afterBlock = splitBlockForResults(rewriter, resultTypes, loc);
    auto blockOp =
        wasmssa::BlockOp::create(rewriter, loc,
                                 /*inputs=*/ValueRange{}, afterBlock);
    rewriter.setInsertionPointToEnd(blockOp.createBlock());
    SmallVector<Value> yielded = moveBodyAndNormalizeYielded(
        &op.getRegion().front(), /*argReplacements=*/{}, resultTypes, loc,
        rewriter);
    wasmssa::BlockReturnOp::create(rewriter, loc, yielded);

    rewriter.replaceOp(op, afterBlock->getArguments());
    return success();
  }
};

} // namespace

void populateWAMIConvertScfPatterns(TypeConverter &typeConverter,
                                    RewritePatternSet &patterns) {
  patterns.add<IfOpLowering, ForOpLowering, WhileOpLowering,
               ExecuteRegionOpLowering>(typeConverter, patterns.getContext());
}

} // namespace mlir::wami
