//===- ProgramEntry.h - Entry point expected by wasi-libc -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_FINALIZATION_PROGRAMENTRY_H
#define LIB_CIRTOCORE_FINALIZATION_PROGRAMENTRY_H

#include "mlir/IR/BuiltinOps.h"

namespace mlir::cirtocore {

/// wasi-libc enters a program through `__main_void() -> i32` or
/// `__main_argc_argv(i32, i32) -> i32`. `int main(void)` and
/// `int main(int, char **)` are defined under these names; any other
/// definition of `main` in the converted module is called by an adapter.
LogicalResult createProgramEntry(ModuleOp module);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_FINALIZATION_PROGRAMENTRY_H
