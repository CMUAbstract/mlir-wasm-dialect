//===- WAMIConvertScf.cpp - SCF to WasmSSA conversion ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements conversion patterns from SCF dialect to the upstream
// WasmSSA dialect.
//
//===----------------------------------------------------------------------===//

#include "WAMIConvertScf.h"
#include "WAMIConversionUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "llvm/ADT/SmallVectorExtras.h"

namespace mlir::wami {

/// Check if lb < ub can be proven for constant bounds, meaning the loop body
/// always executes at least once (no guard needed, tail-controlled is safe).
static bool hasPositiveTripCount(scf::ForOp forOp) {
  auto lbConst = forOp.getLowerBound().getDefiningOp<arith::ConstantOp>();
  auto ubConst = forOp.getUpperBound().getDefiningOp<arith::ConstantOp>();
  if (!lbConst || !ubConst)
    return false;

  auto lbAttr = dyn_cast<IntegerAttr>(lbConst.getValue());
  auto ubAttr = dyn_cast<IntegerAttr>(ubConst.getValue());
  if (!lbAttr || !ubAttr)
    return false;

  return lbAttr.getValue().slt(ubAttr.getValue());
}

/// Splits the insertion block at the insertion point and returns the
/// continuation block, which takes \p resultTypes as arguments. The insertion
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

/// Moves the body of \p source, which ends in scf.yield, to the end of the
/// insertion block and returns the yielded values normalized to \p types.
static SmallVector<Value>
moveBodyAndNormalizeYielded(Block *source, ArrayRef<Type> types, Location loc,
                            ConversionPatternRewriter &rewriter) {
  Block *dest = rewriter.getInsertionBlock();
  auto yieldOp = cast<scf::YieldOp>(source->getTerminator());
  SmallVector<Value> yielded(yieldOp.getOperands());
  for (Operation &bodyOp :
       llvm::make_early_inc_range(source->without_terminator()))
    rewriter.moveOpBefore(&bodyOp, dest, dest->end());
  rewriter.eraseOp(yieldOp);
  return normalizeOperandsToTypes(yielded, types, loc, rewriter);
}

/// Creates `block(inits) { loop { ... } }` at the insertion point, with the
/// block's results going to \p successor, and leaves the insertion point in the
/// loop body. The loop is only ever left through a branch, so the block it
/// would fall through to is unreachable; that block returns the block arguments
/// after the first \p numNonResultArgs.
static wasmssa::LoopOp createLoopInBlock(ConversionPatternRewriter &rewriter,
                                         Location loc, ValueRange inits,
                                         Block *successor,
                                         unsigned numNonResultArgs) {
  auto blockOp = wasmssa::BlockOp::create(rewriter, loc, inits, successor);
  Block *blockEntry = blockOp.createBlock();

  Block *unreachableExit = rewriter.createBlock(&blockOp.getBody());
  wasmssa::BlockReturnOp::create(
      rewriter, loc,
      SmallVector<Value>(
          blockEntry->getArguments().drop_front(numNonResultArgs)));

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
    Value condition = ensureI32Condition(adaptor.getCondition(), loc, rewriter);
    SmallVector<Type> resultTypes =
        convertEachType(*getTypeConverter(), op.getResultTypes());

    Block *afterBlock = splitBlockForResults(rewriter, resultTypes, loc);
    auto ifOp = wasmssa::IfOp::create(rewriter, loc, condition,
                                      /*inputs=*/ValueRange{}, afterBlock);

    rewriter.setInsertionPointToEnd(ifOp.createIfBlock());
    wasmssa::BlockReturnOp::create(
        rewriter, loc,
        moveBodyAndNormalizeYielded(&op.getThenRegion().front(), resultTypes,
                                    loc, rewriter));

    rewriter.setInsertionPointToEnd(ifOp.createElseBlock());
    SmallVector<Value> elseYielded;
    if (!op.getElseRegion().empty())
      elseYielded = moveBodyAndNormalizeYielded(&op.getElseRegion().front(),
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
    Type i32Type = rewriter.getI32Type();
    LoopOperands loop;
    loop.lowerBound =
        normalizeToType(adaptor.getLowerBound(), i32Type, loc, rewriter);
    loop.upperBound =
        normalizeToType(adaptor.getUpperBound(), i32Type, loc, rewriter);
    loop.step = normalizeToType(adaptor.getStep(), i32Type, loc, rewriter);
    loop.resultTypes =
        convertEachType(*getTypeConverter(), op.getResultTypes());
    loop.initArgs = normalizeOperandsToTypes(adaptor.getInitArgs(),
                                             loop.resultTypes, loc, rewriter);

    if (hasPositiveTripCount(op)) {
      Block *afterBlock = splitBlockForResults(rewriter, loop.resultTypes, loc);
      buildTailControlledLoop(op, loop, afterBlock, rewriter);
      rewriter.replaceOp(op, afterBlock->getArguments());
      return success();
    }

    Value loopExecutes = wasmssa::LtSIOp::create(rewriter, loc, loop.lowerBound,
                                                 loop.upperBound);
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
  /// the insertion point. The loop results go to \p successor.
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
    rewriter.replaceAllUsesWith(op.getInductionVar(), inductionVar);
    for (auto [oldArg, newArg] : llvm::zip(
             op.getRegionIterArgs(), loopBody->getArguments().drop_front()))
      rewriter.replaceAllUsesWith(oldArg, newArg);
    SmallVector<Value> yielded = moveBodyAndNormalizeYielded(
        op.getBody(), loop.resultTypes, loc, rewriter);

    Value nextInduction =
        wasmssa::AddOp::create(rewriter, loc, inductionVar, loop.step);
    Value continueCond =
        wasmssa::LtSIOp::create(rewriter, loc, nextInduction, loop.upperBound);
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
    SmallVector<Type> beforeTypes =
        convertEachType(*getTypeConverter(), op.getBefore().getArgumentTypes());
    SmallVector<Type> resultTypes =
        convertEachType(*getTypeConverter(), op.getResultTypes());
    SmallVector<Value> inits = normalizeOperandsToTypes(
        adaptor.getInits(), beforeTypes, loc, rewriter);

    Block *afterBlock = splitBlockForResults(rewriter, resultTypes, loc);
    wasmssa::LoopOp loopOp = createLoopInBlock(rewriter, loc, inits, afterBlock,
                                               /*numNonResultArgs=*/0);
    Block *loopBody = rewriter.getInsertionBlock();

    IRMapping beforeMapping;
    beforeMapping.map(op.getBefore().getArguments(), loopBody->getArguments());
    Block &conditionBlock = op.getBefore().front();
    for (Operation &beforeOp : conditionBlock.without_terminator())
      rewriter.clone(beforeOp, beforeMapping);

    auto conditionOp = cast<scf::ConditionOp>(conditionBlock.getTerminator());
    Value cond = ensureI32Condition(
        beforeMapping.lookupOrDefault(conditionOp.getCondition()), loc,
        rewriter);
    SmallVector<Value> condArgs = normalizeOperandsToTypes(
        llvm::map_to_vector(
            conditionOp.getArgs(),
            [&](Value v) { return beforeMapping.lookupOrDefault(v); }),
        resultTypes, loc, rewriter);

    Block *bodyBlock = rewriter.createBlock(&loopOp.getBody());
    rewriter.setInsertionPointToEnd(loopBody);
    Value notCond = wasmssa::EqzOp::create(rewriter, loc, cond);
    wasmssa::BranchIfOp::create(rewriter, loc, notCond,
                                /*exitLevel=*/1, condArgs, bodyBlock);

    rewriter.setInsertionPointToEnd(bodyBlock);
    IRMapping afterMapping;
    afterMapping.map(op.getAfter().getArguments(), condArgs);
    Block &whileBody = op.getAfter().front();
    for (Operation &afterOp : whileBody.without_terminator())
      rewriter.clone(afterOp, afterMapping);

    auto yieldOp = cast<scf::YieldOp>(whileBody.getTerminator());
    wasmssa::BlockReturnOp::create(
        rewriter, loc,
        normalizeOperandsToTypes(
            llvm::map_to_vector(
                yieldOp.getOperands(),
                [&](Value v) { return afterMapping.lookupOrDefault(v); }),
            beforeTypes, loc, rewriter));

    rewriter.replaceOp(op, afterBlock->getArguments());
    return success();
  }
};

} // namespace

void populateWAMIConvertScfPatterns(TypeConverter &typeConverter,
                                    RewritePatternSet &patterns) {
  patterns.add<IfOpLowering, ForOpLowering, WhileOpLowering>(
      typeConverter, patterns.getContext());
}

} // namespace mlir::wami
