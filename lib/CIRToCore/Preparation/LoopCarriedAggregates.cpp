//===- LoopCarriedAggregates.cpp - Aggregates carried by loops --*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LoopCarriedAggregates.h"
#include "../CIRToCoreTypeConverter.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

static bool isLoopHeader(Block &block, DominanceInfo &dominance) {
  return llvm::any_of(block.getPredecessors(), [&](Block *predecessor) {
    return dominance.dominates(&block, predecessor);
  });
}

/// Arguments may exchange their values from one iteration to the next, so all
/// of them are saved before the first copy that the loop body uses is written.
static void copyAggregateArguments(Block &header, CIRLayout &layout) {
  SmallVector<BlockArgument> aggregates =
      llvm::filter_to_vector(header.getArguments(), [](BlockArgument argument) {
        return isAggregateType(argument.getType());
      });
  if (aggregates.empty())
    return;

  Block &entry = header.getParent()->front();
  OpBuilder slotBuilder = OpBuilder::atBlockBegin(&entry);
  OpBuilder builder = OpBuilder::atBlockBegin(&header);
  SmallVector<Value> slots;
  SmallVector<Operation *> saves;
  for (BlockArgument argument : aggregates) {
    Type type = argument.getType();
    IntegerAttr alignment = slotBuilder.getI64IntegerAttr(layout.alignOf(type));
    Value slot = cir::AllocaOp::create(slotBuilder, argument.getLoc(),
                                       cir::PointerType::get(type),
                                       "loop_carried", alignment);
    saves.push_back(
        cir::StoreOp::create(builder, argument.getLoc(), argument, slot));
    slots.push_back(slot);
  }
  for (auto [argument, slot, save] :
       llvm::zip_equal(aggregates, slots, saves)) {
    Value copy = cir::LoadOp::create(builder, argument.getLoc(), slot);
    argument.replaceAllUsesExcept(copy, save);
  }
}

void copyLoopCarriedAggregates(ModuleOp module, CIRLayout &layout) {
  DominanceInfo dominance(module);
  for (auto function : module.getOps<cir::FuncOp>())
    for (Block &block : function.getBody())
      if (isLoopHeader(block, dominance))
        copyAggregateArguments(block, layout);
}

} // namespace mlir::cirtocore
