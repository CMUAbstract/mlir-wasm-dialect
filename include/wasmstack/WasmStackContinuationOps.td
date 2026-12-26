//===- WasmStackContinuationOps.td - Stack switching -------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_CONTINUATION_OPS
#define WASMSTACK_CONTINUATION_OPS

include "wasmstack/WasmStackOpBase.td"

def WasmStack_TypeFuncOp : WasmStack_Op<"type.func", [SymbolName, Symbol]> {
  let summary = "Declare a function type";
  let description = [{
    Declares a named function type for use with call_indirect and continuations.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$type
  );

  let assemblyFormat = "$sym_name `=` $type attr-dict";

  let extraClassDeclaration = PublicSymbolDecls;
}

def WasmStack_TypeContOp : WasmStack_Op<"type.cont", [SymbolName, Symbol]> {
  let summary = "Declare a continuation type";
  let description = [{
    Declares a named continuation type referencing a function type.
    Used with cont.new, resume, suspend, and switch.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    FlatSymbolRefAttr:$func_type
  );

  let assemblyFormat = "$sym_name `=` `cont` $func_type attr-dict";
  let hasVerifier = 1;

  let extraClassDeclaration = PublicSymbolDecls;
}

def WasmStack_TagOp : WasmStack_Op<"tag", [SymbolName, Symbol]> {
  let summary = "Declare a tag for exceptions/suspensions";
  let description = [{
    Declares a tag that can be used with suspend and resume handlers.
    Tags have a type signature for the values passed when suspending.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$type,
    OptionalAttr<StrAttr>:$export_name
  );

  let assemblyFormat = "$sym_name `:` $type (`export` $export_name^)? attr-dict";

  let extraClassDeclaration = PublicSymbolDecls;
}

def WasmStack_RefFuncOp : WasmStack_FixedEffectOp<"ref.func", [], [
    "::mlir::wasmstack::FuncRefType::get(getContext(), getFuncAttr())"]> {
  let summary = "Get function reference";
  let description = [{
    Pushes a reference to the named function onto the stack.
  }];

  let arguments = (ins FlatSymbolRefAttr:$func);
  let assemblyFormat = "$func attr-dict";
}

def WasmStack_RefNullOp : WasmStack_TypedOp<"ref.null", [], [StackT]> {
  let summary = "Get null reference";
  let hasVerifier = 1;
}

def WasmStack_ContNewOp : WasmStack_Op<"cont.new"> {
  let summary = "Create new continuation";
  let description = [{
    Pops a function reference and pushes a new continuation reference.
    The continuation captures the function to be invoked later via resume.
  }];

  let arguments = (ins FlatSymbolRefAttr:$cont_type);
  let assemblyFormat = "$cont_type attr-dict";
}

def WasmStack_ContBindOp : WasmStack_Op<"cont.bind"> {
  let summary = "Bind arguments to continuation";
  let description = [{
    Binds arguments to a continuation, creating a new continuation with
    fewer expected arguments. The continuation is on top of the stack, above
    the bound arguments.
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$src_cont_type,
    FlatSymbolRefAttr:$dst_cont_type
  );
  let assemblyFormat = "$src_cont_type `->` $dst_cont_type attr-dict";
}

class WasmStack_ResumeLikeOp<string mnemonic> : WasmStack_Op<mnemonic> {
  let arguments = (ins
    FlatSymbolRefAttr:$cont_type,
    ArrayAttr:$handlers
  );

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let extraClassDefinition = [{
    ::mlir::ParseResult $cppClass::parse(::mlir::OpAsmParser &parser,
                                         ::mlir::OperationState &result) {
      return parseResumeLike(parser, result);
    }
    void $cppClass::print(::mlir::OpAsmPrinter &p) {
      printResumeLike(p, *this, getContTypeAttr(), getHandlers());
    }
    ::llvm::LogicalResult $cppClass::verify() {
      return verifyResumeHandlers(*this, getHandlers());
    }
  }];
}

def WasmStack_ResumeOp : WasmStack_ResumeLikeOp<"resume"> {
  let summary = "Resume a continuation";
  let description = [{
    Resumes a continuation with the given arguments. Handlers specify how
    to handle suspensions from the continuation.

    Handlers is an array of `#wasmstack.on_label` / `#wasmstack.on_switch`
    attributes. For assembly syntax these print as `@tag -> @label` and
    `@tag -> switch`.
  }];
}

def WasmStack_ResumeThrowOp : WasmStack_ResumeLikeOp<"resume_throw"> {
  let summary = "Resume a continuation and throw on suspension";
  let description = [{
    Like `resume`, but handles suspension as an exceptional transfer. The
    operation does not produce normal continuation results.
  }];
}

def WasmStack_SuspendOp : WasmStack_Op<"suspend"> {
  let summary = "Suspend current continuation";
  let description = [{
    Suspends the current continuation with the given tag.
    Values on stack matching the tag type are passed to the handler.
  }];

  let arguments = (ins FlatSymbolRefAttr:$tag);
  let assemblyFormat = "$tag attr-dict";
}

def WasmStack_BarrierOp : WasmStack_Op<"barrier"> {
  let summary = "Barrier for stack switching";
  let description = [{
    Delimits execution across stack-switching boundaries. Stack effects are
    expressed as a function type.
  }];

  let arguments = (ins TypeAttrOf<FunctionType>:$type);
  let assemblyFormat = "`:` $type attr-dict";

  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::Type> getStackInputTypes() {
      return llvm::to_vector(getType().getInputs());
    }
    ::llvm::SmallVector<::mlir::Type> getStackOutputTypes() {
      return llvm::to_vector(getType().getResults());
    }
  }];
}

def WasmStack_SwitchOp : WasmStack_Op<"switch"> {
  let summary = "Switch to another continuation";
  let description = [{
    Direct switch to another continuation, suspending the current one. The
    target receives the current continuation as its last argument; the values
    the current continuation is resumed with are pushed onto the stack.
    More efficient than suspend+resume for symmetric coroutines.
    This operation is kept for compatibility; prefer resume_throw + barrier
    in new IR.
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$cont_type,
    FlatSymbolRefAttr:$tag
  );
  let assemblyFormat = "$cont_type `(` `tag` `:` $tag `)` attr-dict";
}

#endif // WASMSTACK_CONTINUATION_OPS
