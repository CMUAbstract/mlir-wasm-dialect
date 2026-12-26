//===- WasmStackModuleOps.td - Module structure ops --------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_MODULE_OPS
#define WASMSTACK_MODULE_OPS

include "wasmstack/WasmStackOpBase.td"

def WasmStack_ModuleOp : WasmStack_Op<"module", [
    IsolatedFromAbove,
    SymbolTable,
    SingleBlock,
    NoTerminator
]> {
  let summary = "WebAssembly module";
  let description = [{
    Container for all WebAssembly definitions (functions, memories, globals, etc.)
  }];

  let arguments = (ins OptionalAttr<SymbolNameAttr>:$sym_name);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = "($sym_name^)? attr-dict-with-keyword $body";
}

def WasmStack_FuncOp : WasmStack_Op<"func", [
    IsolatedFromAbove,
    SymbolName, Symbol,
    SingleBlock,
    NoTerminator
]> {
  let summary = "WebAssembly function";
  let description = [{
    Defines a WebAssembly function with explicit parameter and result types.
    The function body uses implicit stack operations.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$func_type,
    OptionalAttr<StrAttr>:$export_name
  );
  let regions = (region SizedRegion<1>:$body);

  let hasCustomAssemblyFormat = 1;

  let extraClassDeclaration = PublicSymbolDecls;
}

def WasmStack_FuncImportOp : WasmStack_Op<"import_func", [SymbolName, Symbol]> {
  let summary = "WebAssembly function import declaration";
  let description = [{
    Declares an imported function provided by another module. Imported
    functions participate in the function index space before defined
    functions, following the WebAssembly binary format.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    StrAttr:$module_name,
    StrAttr:$import_name,
    TypeAttrOf<FunctionType>:$func_type
  );

  let assemblyFormat = "$import_name `from` $module_name `as` $sym_name `:` $func_type attr-dict";

  let extraClassDeclaration = PublicSymbolDecls;
}

def WasmStack_MemoryOp : WasmStack_Op<"memory", [SymbolName, Symbol]> {
  let summary = "WebAssembly linear memory declaration";
  let description = [{
    Declares a WebAssembly linear memory with minimum and optional maximum size
    in pages (64KiB each).
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    I32Attr:$min_pages,
    OptionalAttr<I32Attr>:$max_pages,
    OptionalAttr<StrAttr>:$export_name
  );

  let assemblyFormat = "$sym_name `min` `=` $min_pages (`max` `=` $max_pages^)? (`export` $export_name^)? attr-dict";

  let extraClassDeclaration = PublicSymbolDecls;
}

def WasmStack_TableOp : WasmStack_Op<"table", [SymbolName, Symbol]> {
  let summary = "WebAssembly function table";
  let description = [{
    Declares a table that holds references to the given functions, in order.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    FlatSymbolRefArrayAttr:$functions
  );

  let assemblyFormat = "$sym_name $functions attr-dict";

  let extraClassDeclaration = PublicSymbolDecls;
}

def WasmStack_GlobalOp : WasmStack_Op<"global", [
    SymbolName, Symbol,
    SingleBlock,
    NoTerminator
]> {
  let summary = "WebAssembly global variable";
  let description = [{
    Declares a WebAssembly global variable with type, mutability, and
    optional initializer. Type must be a valid WebAssembly type
    (i32, i64, f32, f64, or reference type).
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttr:$type,
    UnitAttr:$is_mutable,
    OptionalAttr<StrAttr>:$export_name
  );
  let regions = (region SizedRegion<1>:$init);

  let assemblyFormat = "$sym_name `:` $type (`mutable` $is_mutable^)? (`export` $export_name^)? attr-dict-with-keyword $init";

  let hasVerifier = 1;

  let extraClassDeclaration = PublicSymbolDecls;
}

def WasmStack_DataOp : WasmStack_Op<"data"> {
  let summary = "WebAssembly data segment";
  let description = [{
    Declares a data segment to be placed in linear memory at a specified offset.

    The optional base global holds the address of the segment. In relocatable
    output the linker places the segment, so code must take the address from
    the base global.

    A segment with a size reserves that many bytes. Those that the data does
    not cover are zero.
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$memory,
    I32Attr:$offset,
    StrAttr:$data,
    OptionalAttr<I32Attr>:$size,
    OptionalAttr<FlatSymbolRefAttr>:$base_global
  );

  let assemblyFormat = "$memory `offset` `=` $offset $data (`size` `=` $size^)? (`base` $base_global^)? attr-dict";

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    uint32_t getSizeInBytes() { return getSize().value_or(getData().size()); }
  }];
}

#endif // WASMSTACK_MODULE_OPS
