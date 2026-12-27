//===- FlattenEarlyReturns.cpp - Early returns without nesting --*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// An early return is a path that branches off at a block, the fork, and never
// comes back. Structured control flow with a single exit has to nest everything
// behind the fork in the other arm of a conditional, once per early return.
//
// wami.return leaves the function from anywhere, so the path may just as well
// end in a branch to the code behind the fork, which is never taken:
//
//   ^fork:                                   ^fork:
//     cf.cond_br %c, ^early, ^rest             cf.cond_br %c, ^early, ^rest
//   ^early:                            ->    ^early:
//     return %x                                wami.return %x
//   ^rest:                                     cf.br ^rest
//                                            ^rest:
//
// Now the paths meet in ^rest, which stays at the nesting depth of the fork.
//
// The fork dominates the early return and already branches to ^rest. Every path
// over the new edge therefore passes the dominators of ^rest, and all values
// used from there on are still defined.
//
// An early return of a single block, by far the most common kind, becomes an
// scf.if right here. lift-cf-to-scf would build the same operation, but it
// traverses all blocks that follow for each one it builds.
//
//===----------------------------------------------------------------------===//

#include "Transforms/TransformsPasses.h"

#include "WAMI/WAMIOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/RegionGraphTraits.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "llvm/ADT/SCCIterator.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_FLATTENEARLYRETURNS
#include "Transforms/TransformsPasses.h.inc"

static bool isReturnBlock(Block *block) {
  return isa<func::ReturnOp>(block->getTerminator());
}

static void replaceArguments(Block *block, ValueRange replacements) {
  for (auto [argument, replacement] :
       llvm::zip_equal(block->getArguments(), replacements))
    argument.replaceAllUsesWith(replacement);
  block->eraseArguments(0, block->getNumArguments());
}

/// Merges each block that ends in a branch to a block without any other
/// predecessor with that block.
static void mergeStraightLineBlocks(Region &body) {
  for (Block &block : body) {
    while (auto branch = dyn_cast<cf::BranchOp>(block.getTerminator())) {
      Block *next = branch.getDest();
      if (next == &block || next->getSinglePredecessor() != &block)
        break;
      replaceArguments(next, branch.getDestOperands());
      branch.erase();
      block.getOperations().splice(block.end(), next->getOperations());
      next->erase();
    }
  }
}

namespace {

/// Counts the edges that leave each cycle. A loop that is only left by a return
/// keeps it as its regular exit: without one it would become an endless loop.
class CycleExits {
public:
  explicit CycleExits(Region &body) {
    unsigned numCycles = 0;
    for (auto component = llvm::scc_begin(&body); !component.isAtEnd();
         ++component) {
      if (!component.hasCycle())
        continue;
      for (Block *block : *component)
        cycleOf[block] = numCycles;
      ++numCycles;
    }

    numExits.resize(numCycles);
    for (Block &block : body)
      if (auto cycle = cycleOf.find(&block); cycle != cycleOf.end())
        for (Block *successor : block.getSuccessors())
          if (!isInCycle(successor, cycle->second))
            ++numExits[cycle->second];
  }

  /// Gives up the exit that starts at `fork` unless it is the last one of its
  /// cycle.
  bool tryRemoveExit(Block *fork) {
    auto cycle = cycleOf.find(fork);
    if (cycle == cycleOf.end())
      return true;
    unsigned &remaining = numExits[cycle->second];
    if (remaining <= 1)
      return false;
    --remaining;
    return true;
  }

private:
  bool isInCycle(Block *block, unsigned cycle) const {
    auto it = cycleOf.find(block);
    return it != cycleOf.end() && it->second == cycle;
  }

  DenseMap<Block *, unsigned> cycleOf;
  SmallVector<unsigned> numExits;
};

/// A path from the block `fork` that starts in its successor `entry` and always
/// ends at `returnBlock`.
struct EarlyReturn {
  Block *fork;
  Block *entry;
  Block *returnBlock;
};

class EarlyReturnFlattening {
public:
  explicit EarlyReturnFlattening(func::FuncOp function)
      : body(function.getBody()), dominance(function), postDominance(function),
        cycleExits(body) {}

  void run() {
    SmallVector<Block *> returnBlocks = llvm::to_vector(
        llvm::make_filter_range(llvm::make_pointer_range(body), isReturnBlock));
    for (Block *block : returnBlocks)
      if (std::optional<EarlyReturn> path = findEarlyReturn(block))
        flatten(*path);
  }

private:
  std::optional<EarlyReturn> findEarlyReturn(Block *returnBlock) {
    Block *entry = returnBlock;
    DominanceInfoNode *node = dominance.getNode(returnBlock);
    bool isUnreachable = !node;
    if (isUnreachable)
      return std::nullopt;
    node = node->getIDom();
    while (node && postDominance.postDominates(returnBlock, node->getBlock())) {
      entry = node->getBlock();
      node = node->getIDom();
    }
    if (!node || entry->getSinglePredecessor() != node->getBlock())
      return std::nullopt;
    return EarlyReturn{node->getBlock(), entry, returnBlock};
  }

  void flatten(const EarlyReturn &path) {
    Block *rest = findRest(path);
    if (!rest || rest == path.entry || !cycleExits.tryRemoveExit(path.fork))
      return;

    auto forkBranch = cast<BranchOpInterface>(path.fork->getTerminator());
    unsigned restIndex =
        llvm::find(path.fork->getSuccessors(), rest).getIndex();
    SuccessorOperands passed = forkBranch.getSuccessorOperands(restIndex);
    assert(passed.getProducedOperandCount() == 0 &&
           "the branches of the core contract only forward operands");
    SmallVector<Value> restArguments(passed.getForwardedOperands());

    auto returnOp = cast<func::ReturnOp>(path.returnBlock->getTerminator());
    OpBuilder builder(returnOp);
    wami::ReturnOp::create(builder, returnOp.getLoc(), returnOp.getOperands());
    auto conditional = dyn_cast<cf::CondBranchOp>(*forkBranch);
    if (conditional && path.entry == path.returnBlock) {
      scf::YieldOp::create(builder, returnOp.getLoc());
      moveIntoIf(path.entry, conditional);
      builder.setInsertionPoint(conditional);
      cf::BranchOp::create(builder, conditional.getLoc(), rest, restArguments);
      conditional.erase();
    } else {
      cf::BranchOp::create(builder, returnOp.getLoc(), rest, restArguments);
    }
    returnOp.erase();
  }

  /// Returns the successor of the fork where execution seems to continue, or
  /// null if all others return right away. Two returns that end a fork are
  /// better merged into one, which often turns the fork into a select.
  ///
  /// All early returns of a fork share the result, and a path that starts there
  /// is none itself: branches in both directions would form a cycle.
  Block *findRest(const EarlyReturn &path) {
    auto [cached, isNew] = restOfFork.try_emplace(path.fork, nullptr);
    if (isNew && isa<BranchOpInterface>(path.fork->getTerminator())) {
      SuccessorRange successors = path.fork->getSuccessors();
      auto rest = llvm::find_if(successors, [&](Block *successor) {
        return successor != path.entry && !isReturnBlock(successor);
      });
      if (rest != successors.end())
        cached->second = *rest;
    }
    return cached->second;
  }

  /// Moves the successor `block` of `branch` into an scf.if before it.
  static void moveIntoIf(Block *block, cf::CondBranchOp branch) {
    Location loc = branch.getLoc();
    OpBuilder builder(branch);
    Value condition = branch.getCondition();
    if (block == branch.getTrueDest()) {
      replaceArguments(block, branch.getTrueDestOperands());
    } else {
      replaceArguments(block, branch.getFalseDestOperands());
      Value allOnes =
          arith::ConstantOp::create(builder, loc, builder.getBoolAttr(true));
      condition = arith::XOrIOp::create(builder, loc, condition, allOnes);
    }
    auto ifOp = scf::IfOp::create(builder, loc, TypeRange(), condition,
                                  /*addThenBlock=*/false,
                                  /*addElseBlock=*/false);
    Region &thenRegion = ifOp.getThenRegion();
    thenRegion.getBlocks().splice(thenRegion.end(),
                                  block->getParent()->getBlocks(), block);
  }

  Region &body;
  /// Computed once: the new edges leave dominance intact, and post-dominance
  /// only guides which returns are worth flattening.
  DominanceInfo dominance;
  PostDominanceInfo postDominance;
  CycleExits cycleExits;
  DenseMap<Block *, Block *> restOfFork;
};

struct FlattenEarlyReturns final
    : impl::FlattenEarlyReturnsBase<FlattenEarlyReturns> {
  using FlattenEarlyReturnsBase::FlattenEarlyReturnsBase;

  void runOnOperation() override {
    func::FuncOp function = getOperation();
    if (function.isExternal())
      return;
    Region &body = function.getBody();
    mergeStraightLineBlocks(body);
    if (body.hasOneBlock())
      return;
    EarlyReturnFlattening(function).run();
    mergeStraightLineBlocks(body);
  }
};

} // namespace

} // namespace mlir::transforms
