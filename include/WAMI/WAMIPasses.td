//===- WAMIPasses.td - WAMI dialect passes -------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines passes for the WAMI dialect and conversion passes
// to the upstream WasmSSA dialect.
//
//===----------------------------------------------------------------------===//

#ifndef WAMI_PASSES
#define WAMI_PASSES

include "mlir/Pass/PassBase.td"

def WAMIConvertArith : Pass<"wami-convert-arith", "ModuleOp"> {
  let summary = "Convert Arith dialect to WasmSSA dialect";
  let description = [{
    This pass converts operations from the MLIR Arith dialect to the
    upstream WasmSSA dialect. This is the first step in the WAMI
    compilation pipeline for targeting WebAssembly.

    `i1` values are held as 0 or 1 in an `i32`. `arith.remf` becomes a call to
    the C library function `fmod`/`fmodf`, and `ub.poison` becomes a zero
    constant.
  }];
  let dependentDialects = [
    "wasmssa::WasmSSADialect",
    "arith::ArithDialect",
    "func::FuncDialect",
    "wami::WAMIDialect"
  ];
}

def WAMIConvertMath : Pass<"wami-convert-math", "ModuleOp"> {
  let summary = "Convert Math dialect to WasmSSA dialect";
  let description = [{
    This pass converts operations from the MLIR Math dialect on `f32`/`f64`
    and `i32`/`i64` to the upstream WasmSSA dialect:
    - `sqrt`, `absf`, `ceil`, `floor`, `trunc`, `roundeven`, `copysign`,
      `ctlz`, `cttz`, `ctpop` map to the WebAssembly instruction of the same
      meaning.
    - `absi`, `isnan`, `isinf`, `isfinite` expand to a few instructions.

    Any other math operation is rejected. wami-lower-libm-math replaces those
    that the C library implements.
  }];
  let dependentDialects = [
    "wasmssa::WasmSSADialect",
    "wami::WAMIDialect",
    "math::MathDialect"
  ];
}

def WAMIConvertFunc : Pass<"wami-convert-func", "ModuleOp"> {
  let summary = "Convert Func dialect to WasmSSA dialect";
  let description = [{
    This pass converts operations from the MLIR Func dialect to the
    upstream WasmSSA dialect. It handles function definitions, calls,
    and returns. A function without a body becomes a function import that a
    linker resolves in a relocatable object. A function-terminating
    `ub.unreachable` becomes `wami.trap` followed by a return that is never
    executed.
  }];
  let dependentDialects = [
    "wasmssa::WasmSSADialect",
    "wami::WAMIDialect",
    "func::FuncDialect"
  ];
}

def WAMIConvertScf : Pass<"wami-convert-scf", "ModuleOp"> {
  let summary = "Convert SCF dialect to WasmSSA dialect";
  let description = [{
    This pass converts operations from the MLIR SCF (Structured Control Flow)
    dialect to the upstream WasmSSA dialect. It handles if, for, and while
    loops using direct structured control flow mapping without a relooper
    algorithm.
  }];
  let dependentDialects = [
    "wasmssa::WasmSSADialect",
    "scf::SCFDialect"
  ];
}

def WAMIConvertMemref : Pass<"wami-convert-memref", "ModuleOp"> {
  let summary = "Convert MemRef dialect to WasmSSA/WAMI dialects";
  let description = [{
    This pass converts operations from the MLIR MemRef dialect to the
    upstream WasmSSA dialect and WAMI dialect. It handles:
    - Global memory declarations (memref.global -> wami.data + wasmssa.global)
    - Memory loads (memref.load -> wami.load)
    - Memory stores (memref.store -> wami.store)
    - Dynamic allocation (memref.alloc -> malloc call)
    - Deallocation (memref.dealloc -> free call)

    Memory addressing is computed explicitly using WebAssembly's linear
    memory model with 32-bit addresses starting at offset 1024.
  }];
  let dependentDialects = [
    "wasmssa::WasmSSADialect",
    "wami::WAMIDialect",
    "memref::MemRefDialect"
  ];
}

def WAMIConvertAll : Pass<"wami-convert-all", "ModuleOp"> {
  let summary = "Convert all supported dialects to WasmSSA/WAMI";
  let description = [{
    Unified pass that converts arith, math, func, scf, and memref dialects to
    WasmSSA and WAMI dialects in a single conversion. This handles cases
    where operations from different dialects are interleaved (e.g., scf.for
    with memref.load inside the loop body).

    Using separate passes can cause issues when operations depend on each
    other across dialect boundaries. This unified pass ensures all patterns
    are available during a single conversion, allowing MLIR's inside-out
    region traversal to convert operations in the correct order.
  }];
  let dependentDialects = [
    "wasmssa::WasmSSADialect",
    "wami::WAMIDialect",
    "arith::ArithDialect",
    "math::MathDialect",
    "func::FuncDialect",
    "scf::SCFDialect",
    "memref::MemRefDialect"
  ];
}

def WAMILowerLibmMath : Pass<"wami-lower-libm-math", "ModuleOp"> {
  let summary = "Lower math operations without an instruction to libm calls";
  let description = [{
    Replaces `fma`, `round`, `powf`, `atan2` and the exponential, logarithmic,
    trigonometric and hyperbolic functions of the math dialect on `f32` and
    `f64` by calls to the C library function of the same name (`fmaf`/`fma`,
    ...), which is declared when the module does not declare it yet. The
    result needs a C library at link time. The pass runs before
    `wami-convert-*`, which reject these operations.
  }];
  let dependentDialects = [
    "func::FuncDialect"
  ];
}

#endif // WAMI_PASSES
