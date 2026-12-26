//===- WAMIAttrs.td - WAMI dialect attributes --------------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WAMI_ATTRS
#define WAMI_ATTRS

include "WAMI/WAMIDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

class WAMI_Attr<string name, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<WAMI_Dialect, name, traits> {
  let mnemonic = attrMnemonic;
}

def WAMI_OnLabelHandlerAttr : WAMI_Attr<"OnLabelHandler", "on_label"> {
  let summary = "Resume handler that dispatches to an enclosing structured label";
  let parameters = (ins
    "::mlir::FlatSymbolRefAttr":$tag,
    "int64_t":$level
  );
  let assemblyFormat = "`<` `tag` `=` $tag `,` `level` `=` $level `>`";
}

def WAMI_OnSwitchHandlerAttr : WAMI_Attr<"OnSwitchHandler", "on_switch"> {
  let summary = "Resume handler that installs switch handling for a tag";
  let parameters = (ins
    "::mlir::FlatSymbolRefAttr":$tag
  );
  let assemblyFormat = "`<` `tag` `=` $tag `>`";
}

def WAMI_RelocationKind : I32EnumAttr<
    "RelocationKind",
    "kind of symbol address stored by a wami.global relocation", [
      I32EnumAttrCase<"Data", 0, "data">,
      I32EnumAttrCase<"Function", 1, "function">
    ]> {
  let cppNamespace = "::mlir::wami";
  let genSpecializedAttr = 0;
}

def WAMI_RelocationAttr : WAMI_Attr<"Relocation", "relocation"> {
  let summary = "Symbol address stored in a 4-byte slot of a wami.global";
  let description = [{
    Describes one 4-byte little-endian slot of a `wami.global` initializer
    whose value is only known at link time: the bytes at
    `[offset, offset + 4)` of the global hold the address of `symbol`.

    * `kind = data`: `symbol` names a `wami.global`; the slot holds the
      linear-memory address of that global plus `addend`.
    * `kind = function`: `symbol` names a function; the slot holds its
      function-pointer value (table index). `addend` must be 0.

    The symbol reference is a nested `FlatSymbolRefAttr`, so MLIR's symbol
    use machinery (symbol-dce, symbol renaming) sees it.

    Example:
    ```mlir
    #wami.relocation<offset = 0, kind = function, symbol = @callback>
    #wami.relocation<offset = 4, kind = data, symbol = @buffer, addend = 16>
    ```
  }];
  let parameters = (ins
    "int64_t":$offset,
    EnumParameter<WAMI_RelocationKind>:$kind,
    "::mlir::FlatSymbolRefAttr":$symbol,
    DefaultValuedParameter<"int64_t", "0">:$addend
  );
  let assemblyFormat = [{
    `<` `offset` `=` $offset `,` `kind` `=` $kind `,` `symbol` `=` $symbol
    (`,` `addend` `=` $addend^)? `>`
  }];
}

def WAMI_RelocationArrayAttr
    : TypedArrayAttrBase<WAMI_RelocationAttr,
                         "array of wami.global relocations">;

#endif // WAMI_ATTRS
