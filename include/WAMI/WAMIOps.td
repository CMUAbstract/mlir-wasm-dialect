//===- WAMIOps.td - WAMI dialect operations -------------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WAMI_OPS
#define WAMI_OPS

include "WAMI/WAMITypes.td"
include "WAMI/WAMIAttrs.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class WAMI_Op<string mnemonic, list<Trait> traits = []>
    : Op<WAMI_Dialect, mnemonic, traits>;

// Module-level symbol ops in this dialect carry no `sym_visibility` attribute:
// they are always public. Upstream's Symbol interface no longer provides
// default name/visibility accessors, so ops supply these alongside the
// SymbolName trait.
defvar PublicSymbolDecls = [{
    ::mlir::SymbolTable::Visibility getVisibility() {
      return ::mlir::SymbolTable::Visibility::Public;
    }
    void setVisibility(::mlir::SymbolTable::Visibility visibility) {
      if (visibility != ::mlir::SymbolTable::Visibility::Public)
        emitOpError("only supports public symbol visibility");
    }
}];

def WAMI_SelectOp : WAMI_Op<"select", [
    AllTypesMatch<["true_value", "false_value", "result"]>,
    Pure
]> {
  let summary = "Select between two values based on condition";
  let description = [{
    WebAssembly select instruction. Returns true_value if condition is non-zero,
    false_value otherwise.

    This corresponds to the WebAssembly `select` instruction which provides
    a ternary conditional without control flow.
  }];
  let arguments = (ins
    AnyType:$true_value,
    AnyType:$false_value,
    I32:$condition
  );
  let results = (outs AnyType:$result);
  let assemblyFormat = "$condition `,` $true_value `,` $false_value attr-dict `:` type($result)";
}

def WAMI_NumericType : AnyTypeOf<[I32, I64, F32, F64]>;

def WAMI_NarrowMemoryTypeAttr : TypeAttrOf<AnyTypeOf<[I8, I16]>>;

class NarrowAccessIsI32<string value>
    : PredOpTrait<"narrow memory accesses transfer an i32",
                  Or<[CPred<"!$_op.getAttr(\"memory_type\")">,
                      TypeIsPred<value, I32>]>>;

def WAMI_LoadOp : WAMI_Op<"load", [MemoryEffects<[MemRead]>,
                                   NarrowAccessIsI32<"result">]> {
  let summary = "Load value from linear memory";
  let description = [{
    Load a value from WebAssembly linear memory at the given address.
    The address is a 32-bit integer (i32) representing a byte offset
    into linear memory. With a `memory_type`, only an integer of that type is
    read and zero-extended.

    Example:
    ```mlir
    %value = wami.load %addr : i32
    %float = wami.load %addr : f32
    %byte = wami.load %addr from i8 : i32
    ```
  }];
  let arguments = (ins
    I32:$address,
    OptionalAttr<WAMI_NarrowMemoryTypeAttr>:$memory_type
  );
  let results = (outs WAMI_NumericType:$result);
  let assemblyFormat = "$address (`from` $memory_type^)? attr-dict `:` type($result)";
}

def WAMI_StoreOp : WAMI_Op<"store", [NarrowAccessIsI32<"value">]> {
  let summary = "Store value to linear memory";
  let description = [{
    Store a value to WebAssembly linear memory at the given address.
    The address is a 32-bit integer (i32) representing a byte offset
    into linear memory. With a `memory_type`, only the low bits of the value
    that fit that type are written.

    Example:
    ```mlir
    wami.store %addr, %value : i32
    wami.store %addr, %float : f32
    wami.store %addr, %value to i8 : i32
    ```
  }];
  let arguments = (ins
    I32:$address,
    WAMI_NumericType:$value,
    OptionalAttr<WAMI_NarrowMemoryTypeAttr>:$memory_type
  );
  let assemblyFormat = "$address `,` $value (`to` $memory_type^)? attr-dict `:` type($value)";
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

def WAMI_TruncSOp : WAMI_Op<"trunc_s", [Pure]> {
  let summary = "Truncate float to signed integer";
  let description = [{
    Truncate a floating-point value to a signed integer.
    This corresponds to WebAssembly instructions like `i32.trunc_f32_s`,
    `i32.trunc_f64_s`, `i64.trunc_f32_s`, `i64.trunc_f64_s`.

    The truncation is towards zero. If the value is NaN or out of range,
    the behavior is a trap in standard WebAssembly.

    Example:
    ```mlir
    %i32_val = wami.trunc_s %f32_val : f32 to i32
    %i64_val = wami.trunc_s %f64_val : f64 to i64
    ```
  }];
  let arguments = (ins AnyFloat:$input);
  let results = (outs AnyInteger:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($result)";
}

def WAMI_TruncUOp : WAMI_Op<"trunc_u", [Pure]> {
  let summary = "Truncate float to unsigned integer";
  let description = [{
    Truncate a floating-point value to an unsigned integer.
    This corresponds to WebAssembly instructions like `i32.trunc_f32_u`,
    `i32.trunc_f64_u`, `i64.trunc_f32_u`, `i64.trunc_f64_u`.

    The truncation is towards zero. If the value is negative, NaN, or out
    of range, the behavior is a trap in standard WebAssembly.

    Example:
    ```mlir
    %i32_val = wami.trunc_u %f32_val : f32 to i32
    %i64_val = wami.trunc_u %f64_val : f64 to i64
    ```
  }];
  let arguments = (ins AnyFloat:$input);
  let results = (outs AnyInteger:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($result)";
}

def WAMI_TypeFuncOp : WAMI_Op<"type.func", [SymbolName, Symbol]> {
  let summary = "Declare a function type";
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$type
  );
  let assemblyFormat = "$sym_name `=` $type attr-dict";
  let extraClassDeclaration = PublicSymbolDecls;
}

def WAMI_TypeContOp : WAMI_Op<"type.cont", [SymbolName, Symbol]> {
  let summary = "Declare a continuation type";
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    FlatSymbolRefAttr:$func_type
  );
  let assemblyFormat = "$sym_name `=` `cont` $func_type attr-dict";
  let hasVerifier = 1;
  let extraClassDeclaration = PublicSymbolDecls;
}

def WAMI_TagOp : WAMI_Op<"tag", [SymbolName, Symbol]> {
  let summary = "Declare a suspension tag";
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$type,
    OptionalAttr<StrAttr>:$export_name
  );
  let assemblyFormat = "$sym_name `:` $type (`export` $export_name^)? attr-dict";
  let extraClassDeclaration = PublicSymbolDecls;
}

def WAMI_RefFuncOp : WAMI_Op<"ref.func", [Pure]> {
  let summary = "Create function reference";
  let arguments = (ins FlatSymbolRefAttr:$func);
  let results = (outs WAMI_FuncRefType:$result);
  let assemblyFormat = "$func attr-dict `:` type($result)";
}

def WAMI_RefNullOp : WAMI_Op<"ref.null", [Pure]> {
  let summary = "Create null reference";
  let results = (outs WAMI_RefType:$result);
  let assemblyFormat = "`:` type($result) attr-dict";
  let hasVerifier = 1;
}

def WAMI_ContNewOp : WAMI_Op<"cont.new"> {
  let summary = "Create continuation from function reference";
  let arguments = (ins
    WAMI_FuncRefType:$func,
    FlatSymbolRefAttr:$cont_type
  );
  let results = (outs WAMI_ContType:$result);
  let assemblyFormat = "$func `:` type($func) `as` $cont_type attr-dict `->` type($result)";
  let hasVerifier = 1;
}

def WAMI_ContBindOp : WAMI_Op<"cont.bind"> {
  let summary = "Bind arguments to continuation";
  let arguments = (ins
    WAMI_ContType:$cont,
    Variadic<AnyType>:$bound_args,
    FlatSymbolRefAttr:$src_cont_type,
    FlatSymbolRefAttr:$dst_cont_type
  );
  let results = (outs WAMI_ContType:$result);
  let hasVerifier = 1;
}

def WAMI_SuspendOp : WAMI_Op<"suspend"> {
  let summary = "Suspend current continuation";
  let arguments = (ins
    FlatSymbolRefAttr:$tag,
    Variadic<AnyType>:$payload
  );
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = "$tag `(` $payload `)` attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def WAMI_ResumeOp : WAMI_Op<"resume"> {
  let summary = "Resume continuation with typed handlers";
  let arguments = (ins
    WAMI_ContType:$cont,
    Variadic<AnyType>:$args,
    FlatSymbolRefAttr:$cont_type,
    ArrayAttr:$handlers
  );
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = "$cont `(` $args `)` $cont_type $handlers attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def WAMI_ResumeThrowOp : WAMI_Op<"resume_throw"> {
  let summary = "Resume continuation and throw on suspension";
  let arguments = (ins
    WAMI_ContType:$cont,
    Variadic<AnyType>:$args,
    FlatSymbolRefAttr:$cont_type,
    ArrayAttr:$handlers
  );
  let hasVerifier = 1;
}

def WAMI_BarrierYieldOp : WAMI_Op<"barrier.yield", [Terminator]> {
  let summary = "Yield values from barrier";
  let arguments = (ins Variadic<AnyType>:$values);
  let assemblyFormat = "$values attr-dict `:` type($values)";
}

def WAMI_BarrierOp : WAMI_Op<"barrier", [SingleBlock]> {
  let summary = "Barrier for stack switching boundary";
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
  let hasRegionVerifier = 1;
}

#endif // WAMI_OPS
