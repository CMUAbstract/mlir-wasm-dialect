//===- WasmStackInterfaces.td - WasmStack interfaces -----*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_INTERFACES
#define WASMSTACK_INTERFACES

include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// StackEffectOpInterface
//===----------------------------------------------------------------------===//

def StackEffectOpInterface : OpInterface<"StackEffectOpInterface"> {
  let description = [{
    Interface for operations with stack effects in the wasmstack dialect.

    All wasmstack operations manipulate an implicit value stack. This interface
    reports the types an operation pops and pushes, enabling stack balance
    verification. Operations whose effect depends on context (control flow,
    calls through a table, continuations) report no effect here and are
    handled directly by the verify-wasmstack pass.
  }];

  let cppNamespace = "::mlir::wasmstack";

  let methods = [
    InterfaceMethod<
      /*desc=*/"Get input value types consumed from the stack",
      /*retTy=*/"::llvm::SmallVector<::mlir::Type>",
      /*methodName=*/"getStackInputTypes",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/"return {};"
    >,
    InterfaceMethod<
      /*desc=*/"Get output value types produced to the stack",
      /*retTy=*/"::llvm::SmallVector<::mlir::Type>",
      /*methodName=*/"getStackOutputTypes",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/"return {};"
    >,
  ];
}

#endif // WASMSTACK_INTERFACES
