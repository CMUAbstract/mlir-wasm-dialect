//===- WasmStackLinkingOps.td - Object-file level ops ------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_LINKING_OPS
#define WASMSTACK_LINKING_OPS

include "wasmstack/WasmStackOpBase.td"

def WasmStack_DataObjectOp : WasmStack_Op<"data_object", [SymbolName, Symbol]> {
  let summary = "Linker-placed data object with its own symbol and segment";
  let description = [{
    Defines a data symbol in a data segment. The linker chooses
    the address; code and other data objects refer to it only through
    relocations (`wasmstack.data_address`, `#wasmstack.address_reloc`).

    Without a payload the object is zero-initialized. The binding is global
    unless `local` (C `static`) or `weak` is given. `retain` keeps the segment
    alive when the linker garbage-collects unreferenced data.

    Objects with the same `section` share one segment of that name, which the
    linker keeps or drops as a whole.

    ```mlir
    wasmstack.data_object @counter size = 4 align = 4
    wasmstack.data_object @greeting local constant size = 6 align = 1 "hello\00"
    wasmstack.data_object @entry local retain size = 4 align = 4
        section = "registry" "\01\00\00\00"
    wasmstack.data_object @table size = 8 align = 4 "\00\00\00\00\00\00\00\00"
        relocations [#wasmstack.function_reloc<offset = 0, symbol = @callback>,
                     #wasmstack.address_reloc<offset = 4, symbol = @greeting, addend = 2>]
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    UnitAttr:$local,
    UnitAttr:$weak,
    UnitAttr:$constant,
    UnitAttr:$retain,
    I64Attr:$size,
    I64Attr:$alignment,
    OptionalAttr<StrAttr>:$section,
    OptionalAttr<StrAttr>:$data,
    OptionalAttr<ArrayAttr>:$relocations
  );

  let assemblyFormat = [{
    $sym_name (`local` $local^)? (`weak` $weak^)? (`constant` $constant^)?
    (`retain` $retain^)? `size` `=` $size `align` `=` $alignment
    (`section` `=` $section^)? ($data^)? (`relocations` $relocations^)? attr-dict
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = PublicSymbolDecls # [{
    bool isZeroInitialized();
    ::llvm::ArrayRef<::mlir::Attribute> getRelocationList() {
      ::mlir::ArrayAttr relocations = getRelocationsAttr();
      return relocations ? relocations.getValue()
                         : ::llvm::ArrayRef<::mlir::Attribute>();
    }
    bool hasRelocations() { return !getRelocationList().empty(); }
  }];
}

def WasmStack_DataImportOp : WasmStack_Op<"data_import", [SymbolName, Symbol]> {
  let summary = "Data symbol defined by another object";
  let description = [{
    Declares an undefined data symbol (C `extern` object such as `stdout`).
    A `weak` import resolves to address 0 when no object defines it.

    ```mlir
    wasmstack.data_import @stdout
    ```
  }];

  let arguments = (ins SymbolNameAttr:$sym_name, UnitAttr:$weak);

  let assemblyFormat = "$sym_name (`weak` $weak^)? attr-dict";

  let extraClassDeclaration = PublicSymbolDecls;
}

def WasmStack_DataAddressOp
    : WasmStack_FixedEffectOp<"data_address", [], [StackI32]> {
  let summary = "Push the linked address of a data symbol";
  let description = [{
    Encoded as `i32.const` whose immediate is patched by the linker
    (`R_WASM_MEMORY_ADDR_SLEB`) to the symbol's address plus `addend`.

    ```mlir
    wasmstack.data_address @greeting
    wasmstack.data_address @array addend = -4
    ```
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$symbol,
    DefaultValuedAttr<I32Attr, "0">:$addend
  );

  let assemblyFormat = "$symbol (`addend` `=` $addend^)? attr-dict";

  let append extraClassDeclaration = [{
    int32_t getSignedAddend() { return static_cast<int32_t>(getAddend()); }
  }];
}

def WasmStack_TableIndexOp
    : WasmStack_FixedEffectOp<"table_index", [], [StackI32]> {
  let summary = "Push the indirect-function-table index of a function";
  let description = [{
    A C function pointer. Encoded as `i32.const` whose immediate is patched by
    the linker (`R_WASM_TABLE_INDEX_SLEB`).

    ```mlir
    wasmstack.table_index @callback
    ```
  }];

  let arguments = (ins FlatSymbolRefAttr:$function);

  let assemblyFormat = "$function attr-dict";
}

#endif // WASMSTACK_LINKING_OPS
