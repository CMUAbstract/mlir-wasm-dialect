//===- WasmStackOps.td - WasmStack dialect ops -------------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_OPS
#define WASMSTACK_OPS

include "wasmstack/WasmStackModuleOps.td"
include "wasmstack/WasmStackVariableOps.td"
include "wasmstack/WasmStackNumericOps.td"
include "wasmstack/WasmStackControlOps.td"
include "wasmstack/WasmStackMemoryOps.td"
include "wasmstack/WasmStackParametricOps.td"
include "wasmstack/WasmStackConversionOps.td"
include "wasmstack/WasmStackContinuationOps.td"
include "wasmstack/WasmStackLinkingOps.td"

#endif // WASMSTACK_OPS
