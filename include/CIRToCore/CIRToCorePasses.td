//===- CIRToCorePasses.td - ClangIR frontend passes --------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_PASSES
#define CIRTOCORE_PASSES

include "mlir/Pass/PassBase.td"

def ConvertCIRToCore : Pass<"convert-cir-to-core", "ModuleOp"> {
  let summary = "Convert flat ClangIR to core dialects and wami memory ops";
  let description = [{
    Converts a module of flat ClangIR (the output of cir-flatten-cfg and
    cir-goto-solver) to the core contract consumed by the WAMI backend:
    func.func functions with wasm32 C ABI signatures, arith/cf/ub operations,
    linear-memory operations of the wami dialect and wami.global definitions
    with serialized initializers.

    Constructs that are not supported yet are rejected with a diagnostic that
    names the operation, type or attribute; nothing is converted approximately.
  }];
  let dependentDialects = [
    "arith::ArithDialect", "cf::ControlFlowDialect", "func::FuncDialect",
    "math::MathDialect", "ub::UBDialect", "wami::WAMIDialect"
  ];
}

#endif // CIRTOCORE_PASSES
