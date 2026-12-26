//===- DeepRecursion.h - Run a tool with large stacks -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// MLIR parses, prints, verifies and rewrites nested regions recursively. A C
// function with thousands of sequential early returns is lifted to equally
// many nested regions, which overflow a stack of the usual 8 MiB.
//
//===----------------------------------------------------------------------===//

#ifndef SUPPORT_DEEPRECURSION_H
#define SUPPORT_DEEPRECURSION_H

#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir {

/// Runs `toolMain` and every thread it starts on large stacks.
int runWithDeepRecursion(llvm::function_ref<int()> toolMain);

} // namespace mlir

#endif // SUPPORT_DEEPRECURSION_H
