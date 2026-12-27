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

    In a relocatable object the function symbol has global binding unless
    `local` (C `static`) or `weak` is given. `retain` keeps the function alive
    when the linker garbage-collects unreferenced code, and `init_priority(N)`
    lists the function among the constructors the linker runs before the entry
    point.

    ```mlir
    wasmstack.func @helper : (i32) -> i32 local { ... }
    wasmstack.func @setup : () -> () init_priority(65535) { ... }
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$func_type,
    OptionalAttr<StrAttr>:$export_name,
    UnitAttr:$local,
    UnitAttr:$weak,
    UnitAttr:$retain,
    OptionalAttr<I32Attr>:$init_priority
  );
  let regions = (region SizedRegion<1>:$body);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = PublicSymbolDecls;
}

def WasmStack_FuncImportOp : WasmStack_Op<"import_func", [SymbolName, Symbol]> {
  let summary = "WebAssembly function import declaration";
  let description = [{
    Declares an imported function provided by another module. Imported
    functions participate in the function index space before defined
    functions, following the WebAssembly binary format.

    In a relocatable object, an import from "env" under its own name is a
    symbol that another object has to define: the linker reports it as
    undefined otherwise, unless it is told to allow undefined symbols. Any other
    import names a function of the host, which the linker keeps as an import. So
    does one marked `host`, whatever its names are.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    StrAttr:$module_name,
    StrAttr:$import_name,
    TypeAttrOf<FunctionType>:$func_type,
    UnitAttr:$weak,
    UnitAttr:$host
  );

  let assemblyFormat = "$import_name `from` $module_name `as` $sym_name `:` $func_type (`weak` $weak^)? (`host` $host^)? attr-dict";

  let extraClassDeclaration = PublicSymbolDecls;
}

def WasmStack_GlobalImportOp : WasmStack_Op<"import_global", [SymbolName, Symbol]> {
  let summary = "WebAssembly global import declaration";
  let description = [{
    Declares a global provided by another module. Imported globals precede
    defined globals in the global index space. In a relocatable object the
    import becomes an undefined global symbol.

    ```mlir
    wasmstack.import_global "__stack_pointer" from "env" as @__stack_pointer : i32 mutable
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    StrAttr:$module_name,
    StrAttr:$import_name,
    TypeAttr:$type,
    UnitAttr:$is_mutable
  );

  let assemblyFormat = "$import_name `from` $module_name `as` $sym_name `:` $type (`mutable` $is_mutable^)? attr-dict";

  let hasVerifier = 1;

  let extraClassDeclaration = PublicSymbolDecls;
}

def WasmStack_TableImportOp : WasmStack_Op<"import_table", [SymbolName, Symbol]> {
  let summary = "WebAssembly funcref table import declaration";
  let description = [{
    Declares a funcref table provided by another module. C objects import
    `env.__indirect_function_table`, which the linker populates from the
    table-index relocations of all linked objects.

    ```mlir
    wasmstack.import_table "__indirect_function_table" from "env" as @__indirect_function_table min = 0
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    StrAttr:$module_name,
    StrAttr:$import_name,
    I32Attr:$min_size
  );

  let assemblyFormat = "$import_name `from` $module_name `as` $sym_name `min` `=` $min_size attr-dict";

  let extraClassDeclaration = PublicSymbolDecls;
}

def WasmStack_TagImportOp : WasmStack_Op<"import_tag", [SymbolName, Symbol]> {
  let summary = "WebAssembly tag import declaration";
  let description = [{
    Declares a tag provided by another module. Imported tags precede defined
    tags in the tag index space. In a relocatable object the import becomes an
    undefined tag symbol.

    ```mlir
    wasmstack.import_tag "__c_longjmp" from "env" as @__c_longjmp : (i32) -> ()
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    StrAttr:$module_name,
    StrAttr:$import_name,
    TypeAttrOf<FunctionType>:$type
  );

  let assemblyFormat = "$import_name `from` $module_name `as` $sym_name `:` $type attr-dict";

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
