//===- WAMISymbolOps.td - Data and function symbols --------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WAMI_SYMBOL_OPS
#define WAMI_SYMBOL_OPS

include "WAMI/WAMIOpBase.td"

def WAMI_GlobalOp : WAMI_Op<"global", [
    SymbolName, SymbolVisibility, Symbol,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Data object in linear memory";
  let description = [{
    Defines or declares a data symbol: a block of linear memory that
    `wami.symbol_address` and relocations of other globals refer to by name.

    Syntax:
    ```
    wami.global [private] [weak] [constant] [retain] @name
        size N align A [section "<name>"] [initializer "<bytes>"]
        [relocations [...]]
    wami.global private [weak] [constant] @name external
    wami.global [private] [weak] [constant] @name alias @target
    ```

    Definition:
    * `size N` (bytes) and `align A` (attribute `alignment`, a power of two)
      are required.
    * `section "<name>"` places the object in the named linker section (C
      `__attribute__((section))`). The linker concatenates the objects of a
      section and, if its name is a C identifier, defines `__start_<name>` and
      `__stop_<name>` around them.
    * `initializer "<bytes>"` gives the initial contents and must hold exactly
      `size` bytes. Without it the object is zero-initialized.
    * `relocations [...]` lists the 4-byte slots of the initializer that hold
      symbol addresses (see `#wami.relocation`). Slots are listed by ascending
      offset, must not overlap and must lie inside the object; relocations
      require an initializer, whose bytes in a slot are ignored.
    * `private` visibility gives the symbol local binding (C `static`);
      otherwise it is a global (external linkage) symbol.
    * `weak`: weak symbol binding; not allowed on private definitions.
    * `constant`: the object is never written (read-only data).
    * `retain`: the object must survive linker garbage collection.

    Declaration: `external` declares a data symbol defined in another object.
    It has neither size, alignment, section, initializer, relocations nor
    `retain`, and like every MLIR symbol declaration it must have `private`
    visibility.

    Alias: `alias @target` defines an additional symbol for the object that
    `@target` defines. `@target` must be a definition, not a declaration or
    another alias. The alias has its own binding (`private`, `weak`) but no
    size, alignment, section, initializer, relocations or `retain` of its own.

    Example:
    ```mlir
    wami.global @counter size 4 align 4
    wami.global private constant @greeting size 6 align 1
        initializer "hello\00"
    wami.global weak @weak_default size 4 align 4
        initializer "\2A\00\00\00"
    wami.global constant retain @vtable size 8 align 4
        initializer "\00\00\00\00\00\00\00\00"
        relocations [
          #wami.relocation<offset = 0, kind = function, symbol = @callback>,
          #wami.relocation<offset = 4, kind = data, symbol = @greeting,
                           addend = 2>]
    wami.global private retain @entry size 4 align 4 section "registry"
        initializer "\01\00\00\00"
    wami.global private @stdout external
    wami.global weak @counter_alias alias @counter
    ```
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    UnitAttr:$weak,
    UnitAttr:$constant,
    UnitAttr:$retain,
    UnitAttr:$external,
    OptionalAttr<WAMI_ByteSizeAttr>:$size,
    OptionalAttr<WAMI_AlignmentAttr>:$alignment,
    OptionalAttr<StrAttr>:$section,
    OptionalAttr<StrAttr>:$initializer,
    OptionalAttr<WAMI_RelocationArrayAttr>:$relocations,
    OptionalAttr<FlatSymbolRefAttr>:$aliasee
  );
  let assemblyFormat = [{
    custom<GlobalHeader>($sym_visibility, $weak, $constant, $retain, $sym_name)
    (`external` $external^)? (`alias` $aliasee^)? (`size` $size^)? (`align` $alignment^)?
    (`section` $section^)?
    (`initializer` $initializer^)? (`relocations` $relocations^)? attr-dict
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    bool isDeclaration() { return getExternal(); }
    bool isAlias() { return getAliasee().has_value(); }
    ::llvm::SmallVector<::mlir::wami::RelocationAttr> getRelocationList();
  }];
}

def WAMI_DataOp : WAMI_Op<"data", [SymbolName, Symbol]> {
  let summary = "Declare initialized data section";
  let description = [{
    Declares a data section with initial values at a specific offset
    in linear memory. This corresponds to WebAssembly's data segment.
    The optional base global holds the address of the section.

    Example:
    ```mlir
    wami.data @arr_data = dense<[1, 2, 3, 4]> : tensor<4xi32> at 1024 base @arr_base
    ```
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    ElementsAttr:$value,
    I32Attr:$offset,
    OptionalAttr<FlatSymbolRefAttr>:$base_global
  );
  let assemblyFormat = "$sym_name `=` $value `at` $offset (`base` $base_global^)? attr-dict";
  let extraClassDeclaration = PublicSymbolDecls;
}

def WAMI_FuncAliasOp : WAMI_Op<"func_alias", [
    SymbolName, Symbol,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Additional symbol for a function definition";
  let description = [{
    Defines a second function symbol that names the same function as
    `aliasee`, which must be a definition of the same type. The alias has its
    own binding: global unless `local` (C `static`) or `weak` is given.

    `wami-convert-func` creates it from a bodiless `func.func` that carries
    `wasm.alias_of`.

    Example:
    ```mlir
    wami.func_alias @old_name alias @new_name : (i32) -> i32 weak
    ```
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    FlatSymbolRefAttr:$aliasee,
    TypeAttrOf<FunctionType>:$function_type,
    UnitAttr:$local,
    UnitAttr:$weak
  );
  let assemblyFormat = [{
    $sym_name `alias` $aliasee `:` $function_type (`local` $local^)?
    (`weak` $weak^)? attr-dict
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = PublicSymbolDecls;
}

def WAMI_SymbolAddressOp : WAMI_Op<"symbol_address", [
    Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Linear-memory address of a data symbol";
  let description = [{
    Yields the address of the `wami.global` named `symbol` plus the signed
    byte offset `addend` (default 0, must fit in 32 bits).

    Example:
    ```mlir
    %base = wami.symbol_address @table : i32
    %third = wami.symbol_address @table + 8 : i32
    %before = wami.symbol_address @table + -4 : i32
    ```
  }];
  let arguments = (ins
    FlatSymbolRefAttr:$symbol,
    DefaultValuedAttr<I64Attr, "0">:$addend
  );
  let results = (outs I32:$result);
  let assemblyFormat = [{
    $symbol (`+` $addend^)? attr-dict `:` type($result)
  }];
  let builders = [
    OpBuilder<(ins "::llvm::StringRef":$symbol,
      CArg<"int64_t", "0">:$addend), [{
      build($_builder, $_state, $_builder.getI32Type(),
            ::mlir::FlatSymbolRefAttr::get($_builder.getContext(), symbol),
            $_builder.getI64IntegerAttr(addend));
    }]>
  ];
  let extraClassDeclaration = [{
    int64_t getSignedAddend() { return getAddendAttr().getInt(); }
  }];
}

def WAMI_FuncAddressOp : WAMI_Op<"func_address", [
    Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Function pointer value of a function symbol";
  let description = [{
    Yields the function pointer (index into the indirect function table) of
    the function named `function`, suitable as the callee of
    `wami.call_indirect`. The symbol must name a `func.func`, a
    `wasmssa.func`, a `wasmssa.import_func` or a `wami.func_alias`.

    Example:
    ```mlir
    %callback = wami.func_address @compare : i32
    ```
  }];
  let arguments = (ins FlatSymbolRefAttr:$function);
  let results = (outs I32:$result);
  let assemblyFormat = "$function attr-dict `:` type($result)";
  let builders = [
    OpBuilder<(ins "::llvm::StringRef":$function), [{
      build($_builder, $_state, $_builder.getI32Type(),
            ::mlir::FlatSymbolRefAttr::get($_builder.getContext(), function));
    }]>
  ];
}

#endif // WAMI_SYMBOL_OPS
