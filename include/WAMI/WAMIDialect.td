//===- WAMIDialect.td - WAMI dialect definition --------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WAMI_DIALECT
#define WAMI_DIALECT

include "mlir/IR/OpBase.td"

def WAMI_Dialect : Dialect {
    let name = "wami";
    let summary = "WAMI dialect for WebAssembly extensions";
    let description = [{
        The WAMI dialect extends the upstream WasmSSA dialect with additional
        operations for WebAssembly proposals (e.g., stack switching) and
        WAMI-specific features. It operates at the same SSA abstraction level
        as WasmSSA and both dialects lower together to stack-based WebAssembly.
    }];
    let cppNamespace = "::mlir::wami";

    let useDefaultTypePrinterParser = 1;
    let useDefaultAttributePrinterParser = 1;
    let extraClassDeclaration = [{
        void registerTypes();

        /// Discardable attributes that carry the linkage of a function from
        /// its producer through the conversions to wasmstack.
        static constexpr StringLiteral getBindingAttrName() {
            return "wasm.binding";
        }
        static constexpr StringLiteral getAliasAttrName() {
            return "wasm.alias_of";
        }
        static constexpr StringLiteral getRetainAttrName() {
            return "wasm.retain";
        }
        static constexpr StringLiteral getInitPriorityAttrName() {
            return "wasm.init_priority";
        }
        /// Where the host finds an undefined function, instead of `env` and
        /// the name of its symbol. A function with an import name is always one
        /// of the host. One with only an import module is of another object, as
        /// in LLVM.
        static constexpr StringLiteral getImportModuleAttrName() {
            return "wasm.import_module";
        }
        static constexpr StringLiteral getImportNameAttrName() {
            return "wasm.import_name";
        }
        /// The name under which the linked module exports a function.
        static constexpr StringLiteral getExportNameAttrName() {
            return "wasm.export_name";
        }
    }];

    let dependentDialects = [
        "mlir::wasmssa::WasmSSADialect",
    ];
}

#endif // WAMI_DIALECT
