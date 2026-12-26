//===- LabelAddresses.h - Addresses of C labels -----------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_PREPARATION_LABELADDRESSES_H
#define LIB_CIRTOCORE_PREPARATION_LABELADDRESSES_H

#include "mlir/IR/BuiltinOps.h"

namespace mlir::cirtocore {

/// Rewrites the computed gotos of a flat ClangIR module whose indirect gotos
/// have been resolved by cir-goto-solver. WebAssembly code has no address, so
/// each address-taken label is numbered: the numbers are non-zero, unique in
/// the module and consecutive within a function. `cir.block_address`,
/// `#cir.block_addr_info` and `#cir.block_addr_diff` become constants computed
/// from these numbers and `cir.indirect_br` becomes a `cir.switch.flat` over
/// them that traps on any other address.
void lowerLabelAddresses(ModuleOp module);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_PREPARATION_LABELADDRESSES_H
