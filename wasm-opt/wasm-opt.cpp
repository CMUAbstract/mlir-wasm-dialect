//===- wasm-opt.cpp ---------------------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifdef WAMI_ENABLE_CIR
#include "CIRToCore/CIRToCorePasses.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/InitAllDialects.h"
#endif
#include "Coro/CoroPasses.h"
#include "Support/DeepRecursion.h"
#include "Transforms/TransformsPasses.h"
#include "WAMI/WAMIDialect.h"
#include "WAMI/WAMIPasses.h"
#include "wasmstack/WasmStackDialect.h"
#include "wasmstack/WasmStackPasses.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::registerAllPasses();
  mlir::coro::registerCoroPasses();
  mlir::transforms::registerTransformsPasses();
  mlir::wami::registerWAMIPasses();
  mlir::wasmstack::registerWasmStackPasses();

  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect,
                  mlir::cf::ControlFlowDialect, mlir::ub::UBDialect,
                  mlir::scf::SCFDialect, mlir::memref::MemRefDialect,
                  mlir::affine::AffineDialect, mlir::math::MathDialect,
                  mlir::wasmssa::WasmSSADialect, mlir::wami::WAMIDialect,
                  mlir::wasmstack::WasmStackDialect, mlir::LLVM::LLVMDialect>();
  mlir::func::registerInlinerExtension(registry);
#ifdef WAMI_ENABLE_CIR
  mlir::registerCIRPasses();
  mlir::cirtocore::registerCIRToCorePasses();
  cir::registerAllDialects(registry);
#endif

  return mlir::runWithDeepRecursion([&] {
    return mlir::asMainReturnCode(
        mlir::MlirOptMain(argc, argv, "Wasm optimizer driver\n", registry));
  });
}
