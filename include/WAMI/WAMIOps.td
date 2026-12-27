//===- WAMIOps.td - WAMI dialect operations -------------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WAMI_OPS
#define WAMI_OPS

include "WAMI/WAMIOpBase.td"
include "WAMI/WAMIMemoryOps.td"
include "WAMI/WAMISymbolOps.td"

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

def WAMI_CallArgumentType
    : AnyTypeOf<[I32, I64, F32, F64, I128, F128], "call argument type">;

def WAMI_CallIndirectOp : WAMI_Op<"call_indirect"> {
  let summary = "Call through a function pointer";
  let description = [{
    Calls the function whose pointer (see `wami.func_address`) is `callee`.
    The function type written after the colon is the signature the call
    assumes; calling a function of a different signature traps.

    i128/f128 arguments are allowed until wide values are expanded to pairs of
    i64; results are always i32, i64, f32 or f64.

    The op has unknown side effects, like `func.call`.

    Example:
    ```mlir
    %sum = wami.call_indirect %callee(%a, %b) : (i32, i64) -> i32
    wami.call_indirect %callee() : () -> ()
    %lo, %hi = wami.call_indirect %callee(%x) : (f64) -> (i64, i64)
    ```
  }];
  let arguments = (ins
    I32:$callee,
    Variadic<WAMI_CallArgumentType>:$args
  );
  let results = (outs Variadic<WAMI_NumericType>:$results);
  let assemblyFormat = [{
    $callee `(` $args `)` attr-dict `:` functional-type($args, results)
  }];
  let extraClassDeclaration = [{
    ::mlir::FunctionType getCalleeType();
  }];
}

def WAMI_TrapOp : WAMI_Op<"trap"> {
  let summary = "Abort execution";
  let description = [{
    Unconditionally traps (WebAssembly `unreachable`). The op is not a
    terminator, so it can sit in the middle of a block; it is followed by
    `ub.unreachable` where a terminator is needed. It declares no side-effect
    traits on purpose: an op with unknown effects is never removed, hoisted or
    merged.

    Example:
    ```mlir
    wami.trap
    ```
  }];
  let assemblyFormat = "attr-dict";
}

def WAMI_ReturnOp : WAMI_Op<"return"> {
  let summary = "Return from the enclosing function";
  let description = [{
    Leaves the enclosing function with the given results (WebAssembly
    `return`). Like `wami.trap`, the op is not a terminator and declares no
    side-effect traits, so it can sit at any depth of structured control flow;
    the code behind it is never executed.

    Example:
    ```mlir
    scf.if %failed {
      wami.return %status : i32
    }
    ```
  }];
  let arguments = (ins Variadic<AnyType>:$results);
  let assemblyFormat = "($results^ `:` type($results))? attr-dict";
  let hasVerifier = 1;
}

def WAMI_TruncSOp : WAMI_Op<"trunc_s", [Pure]> {
  let summary = "Truncate float to signed integer";
  let description = [{
    Truncate a floating-point value to a signed integer.
    This corresponds to WebAssembly instructions like
    `i32.trunc_sat_f32_s` and `i64.trunc_sat_f64_s`.

    The truncation is towards zero. It saturates if the value is out of
    range and gives 0 for NaN, so it never traps and is safe to speculate.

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
    This corresponds to WebAssembly instructions like
    `i32.trunc_sat_f32_u` and `i64.trunc_sat_f64_u`.

    The truncation is towards zero. It saturates if the value is negative or
    out of range and gives 0 for NaN, so it never traps and is safe to speculate.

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
  let summary = "Declare an exception or suspension tag";
  let description = [{
    Declares a tag whose inputs are the payload of an exception or suspension.
    An `external` tag is defined by another object and imported from module
    `env` under its own name.

    ```mlir
    wami.tag @yield : (i32) -> (i32)
    wami.tag @__c_longjmp external : (i32) -> ()
    ```
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    UnitAttr:$external,
    TypeAttrOf<FunctionType>:$type,
    OptionalAttr<StrAttr>:$export_name
  );
  let assemblyFormat = [{
    $sym_name (`external` $external^)? `:` $type (`export` $export_name^)?
    attr-dict
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = PublicSymbolDecls;
}

def WAMI_TryOp : WAMI_Op<"try", [
    RecursiveMemoryEffects,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Run code and catch the exceptions of one tag";
  let description = [{
    Runs `body` and yields its results. If an exception with the given tag
    leaves `body`, runs `handler` instead: its arguments are the payload of
    the exception, and the operation yields the results of the handler.
    Exceptions with other tags propagate.

    Lowered to the legacy `try`/`catch` instructions. They are what clang
    emits for the libraries such a program is linked with, and engines reject
    a module that also contains their successor `try_table`.

    Example:
    ```mlir
    %result, %failed = wami.try -> i32, i32 {
      %value = func.call @work() : () -> i32
      wami.try.yield %value, %false : i32, i32
    } catch @failure {
    ^bb0(%code: i32):
      wami.try.yield %code, %true : i32, i32
    }
    ```
  }];
  let arguments = (ins FlatSymbolRefAttr:$tag);
  let results = (outs Variadic<WAMI_NumericType>:$results);
  let regions = (region MinSizedRegion<1>:$body, MinSizedRegion<1>:$handler);
  let assemblyFormat = [{
    (`->` type($results)^)? $body `catch` $tag $handler attr-dict
  }];
}

def WAMI_TryYieldOp : WAMI_Op<"try.yield", [
    Pure, Terminator, ParentOneOf<["TryOp"]>
]> {
  let summary = "Yield values from a region of wami.try";
  let arguments = (ins Variadic<WAMI_NumericType>:$values);
  let assemblyFormat = "($values^ `:` type($values))? attr-dict";
  let hasVerifier = 1;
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
