//===- EraseUnreachableBlocks.cpp - Erase unreachable blocks ----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Transforms/TransformsPasses.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/RegionUtils.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_ERASEUNREACHABLEBLOCKS
#include "Transforms/TransformsPasses.h.inc"

namespace {

struct EraseUnreachableBlocks final
    : impl::EraseUnreachableBlocksBase<EraseUnreachableBlocks> {
  using EraseUnreachableBlocksBase::EraseUnreachableBlocksBase;

  void runOnOperation() override {
    IRRewriter rewriter(getOperation()->getContext());
    bool erasedAny = succeeded(
        eraseUnreachableBlocks(rewriter, getOperation()->getRegions()));
    if (!erasedAny)
      markAllAnalysesPreserved();
  }
};

} // namespace

} // namespace mlir::transforms
