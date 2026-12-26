//===- WasmStackControlOps.td - Control flow ops -----------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_CONTROL_OPS
#define WASMSTACK_CONTROL_OPS

include "wasmstack/WasmStackOpBase.td"

class WasmStack_BlockLikeOp<string mnemonic>
    : WasmStack_Op<mnemonic, [SingleBlock, NoTerminator]> {
  let arguments = (ins
    SymbolNameAttr:$label,
    TypeArrayAttr:$param_types,
    TypeArrayAttr:$result_types
  );
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = "$label `:` `(` $param_types `)` `->` $result_types attr-dict-with-keyword $body";
}

def WasmStack_BlockOp : WasmStack_BlockLikeOp<"block"> {
  let summary = "Structured block";
  let description = [{
    A structured control flow block. Branch targets exit to the end of the block.
    Uses symbolic labels for readable IR; the emitter computes depth indices.

    Supports WebAssembly multi-value: blocks can have input parameters (consumed
    from stack when entering) and result types (left on stack when exiting).
  }];
}

def WasmStack_LoopOp : WasmStack_BlockLikeOp<"loop"> {
  let summary = "Structured loop";
  let description = [{
    A structured loop block. Branch targets jump to the start of the loop.
    Unlike block, branching to a loop re-enters from the beginning.

    Supports WebAssembly multi-value: loops can have input parameters (consumed
    from stack when entering) and result types (left on stack when exiting).
    Note: When branching to a loop, the branch provides values matching param_types.
  }];
}

def WasmStack_IfOp : WasmStack_Op<"if", [
    SingleBlock,
    NoTerminator
]> {
  let summary = "Conditional block";
  let description = [{
    Conditional execution. Pops an i32 condition; if non-zero executes then_body,
    otherwise executes else_body (if present).

    Supports WebAssembly multi-value: in addition to the condition, the if can
    consume additional parameters from the stack (param_types) and produce
    results (result_types). The condition is always consumed first (implicit i32).
  }];

  let arguments = (ins
    OptionalAttr<SymbolNameAttr>:$label,
    TypeArrayAttr:$param_types,
    TypeArrayAttr:$result_types
  );
  let regions = (region SizedRegion<1>:$then_body, AnyRegion:$else_body);

  let assemblyFormat = "($label^)? `:` `(` $param_types `)` `->` $result_types `then` $then_body (`else` $else_body^)? attr-dict";
}

def WasmStack_TryOp : WasmStack_Op<"try", [
    SingleBlock,
    NoTerminator
]> {
  let summary = "Exception-catching block";
  let description = [{
    Runs `body`. An exception with the given tag that leaves `body` empties
    its operand stack and continues at the start of `handler` with the payload
    of the exception on the stack; exceptions with other tags propagate. Both
    regions leave values of `result_types` behind. Branches to the label exit
    the whole construct.

    This is `try ... catch $tag ... end` of the legacy exception-handling
    instructions, see `wami.try`.

    ```mlir
    wasmstack.try @try_0 : -> [i32] {
      wasmstack.call @work : () -> i32
    } catch @failure {
      wasmstack.i32.load offset = 0 align = 4 : i32
    }
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$label,
    TypeArrayAttr:$result_types,
    FlatSymbolRefAttr:$tag
  );
  let regions = (region SizedRegion<1>:$body, SizedRegion<1>:$handler);

  let assemblyFormat = "$label `:` `->` $result_types $body `catch` $tag $handler attr-dict";
}

class WasmStack_BranchOp<string mnemonic> : WasmStack_Op<mnemonic> {
  let arguments = (ins FlatSymbolRefAttr:$target);
  let assemblyFormat = "$target attr-dict";

  let hasVerifier = 1;
  let extraClassDefinition = [{
    ::llvm::LogicalResult $cppClass::verify() {
      return verifyBranchTarget(*this, getTarget());
    }
  }];
}

def WasmStack_BrOp : WasmStack_BranchOp<"br"> {
  let summary = "Unconditional branch";
  let description = [{
    Unconditional branch to a block/loop/if label. NOT a terminator in MLIR sense
    since wasmstack uses NoTerminator regions.
  }];
}

def WasmStack_BrIfOp : WasmStack_BranchOp<"br_if"> {
  let summary = "Conditional branch";
  let description = [{
    Conditional branch. Pops an i32; if non-zero, branches to target.
    Targets can be block/loop/if labels.
    NOT a terminator - execution can fall through if condition is false.
  }];
}

def WasmStack_BrTableOp : WasmStack_Op<"br_table"> {
  let summary = "Branch table";
  let description = [{
    Branch table for switch-like control flow. Pops an i32 index and branches
    to targets[index] or default_target if index is out of bounds.
  }];

  let arguments = (ins
    FlatSymbolRefArrayAttr:$targets,
    FlatSymbolRefAttr:$default_target
  );
  let assemblyFormat = "$targets `default` $default_target attr-dict";
}

def WasmStack_ReturnOp : WasmStack_Op<"return"> {
  let summary = "Return from function";
  let description = [{
    Returns from the current function. Stack must have the function's
    return type values on top. The number and types of values are validated
    against the enclosing function's signature.
  }];

  let assemblyFormat = "attr-dict";
}

def WasmStack_UnreachableOp : WasmStack_Op<"unreachable"> {
  let summary = "Unreachable trap";
  let description = [{
    Trap immediately. Used to signal unreachable code.
  }];

  let assemblyFormat = "attr-dict";
}

def WasmStack_NopOp : WasmStack_Op<"nop"> {
  let summary = "No operation";
  let assemblyFormat = "attr-dict";
}

def WasmStack_CallOp : WasmStack_Op<"call"> {
  let summary = "Direct function call";
  let description = [{
    Calls a function by reference. Arguments are popped from stack in reverse
    order, results are pushed to stack.
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$callee,
    TypeAttrOf<FunctionType>:$callee_type
  );

  let assemblyFormat = "$callee `:` $callee_type attr-dict";

  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::Type> getStackInputTypes() {
      return llvm::to_vector(getCalleeType().getInputs());
    }
    ::llvm::SmallVector<::mlir::Type> getStackOutputTypes() {
      return llvm::to_vector(getCalleeType().getResults());
    }
  }];
}

def WasmStack_CallIndirectOp : WasmStack_Op<"call_indirect"> {
  let summary = "Indirect function call through table";
  let description = [{
    Calls a function through a table. The table index is popped from stack,
    then arguments are popped, then results are pushed.
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$table,
    TypeAttrOf<FunctionType>:$callee_type
  );

  let assemblyFormat = "$table `:` $callee_type attr-dict";

  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::Type> getStackInputTypes() {
      auto inputs = llvm::to_vector(getCalleeType().getInputs());
      inputs.push_back(::mlir::IntegerType::get(getContext(), 32));
      return inputs;
    }
    ::llvm::SmallVector<::mlir::Type> getStackOutputTypes() {
      return llvm::to_vector(getCalleeType().getResults());
    }
  }];
}

#endif // WASMSTACK_CONTROL_OPS
