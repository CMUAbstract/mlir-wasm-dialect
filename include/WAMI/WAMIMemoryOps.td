//===- WAMIMemoryOps.td - Linear memory accesses -----------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WAMI_MEMORY_OPS
#define WAMI_MEMORY_OPS

include "WAMI/WAMIOpBase.td"

def WAMI_NarrowMemoryTypeAttr : TypeAttrOf<AnyTypeOf<[I8, I16]>>;

class NarrowAccessIsI32<string value>
    : PredOpTrait<"narrow memory accesses transfer an i32",
                  Or<[CPred<"!$_op.getAttr(\"memory_type\")">,
                      TypeIsPred<value, I32>]>>;

defvar MemoryAccessModifierDoc = [{
    `volatile` marks a C `volatile` access, which must neither be removed nor
    merged with another access. `align A` states that the address is a multiple
    of `A` bytes; without it the access is aligned to the bytes it transfers.
}];

def WAMI_LoadOp : WAMI_Op<"load", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    NarrowAccessIsI32<"result">
]> {
  let summary = "Load value from linear memory";
  let description = [{
    Load a value from WebAssembly linear memory at the given address.
    The address is a 32-bit integer (i32) representing a byte offset
    into linear memory. With a `memory_type`, only an integer of that type is
    read. It is zero-extended, or sign-extended if `signed` is given.

  }] # MemoryAccessModifierDoc # [{
    Example:
    ```mlir
    %value = wami.load %addr : i32
    %float = wami.load %addr : f32
    %byte = wami.load %addr from i8 : i32
    %half = wami.load %addr from i16 signed : i32
    %packed = wami.load %addr volatile align 1 : i64
    ```
  }];
  let arguments = (ins
    I32:$address,
    OptionalAttr<WAMI_NarrowMemoryTypeAttr>:$memory_type,
    UnitAttr:$sign_extend,
    UnitAttr:$is_volatile,
    OptionalAttr<WAMI_AlignmentAttr>:$alignment
  );
  let results = (outs WAMI_NumericType:$result);
  let assemblyFormat = [{
    $address (`from` $memory_type^)? (`signed` $sign_extend^)?
    (`volatile` $is_volatile^)? (`align` $alignment^)? attr-dict
    `:` type($result)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Type":$resultType, "::mlir::Value":$address,
      "::mlir::TypeAttr":$memoryType,
      CArg<"std::optional<uint64_t>", "std::nullopt">:$alignment,
      CArg<"bool", "false">:$isVolatile), [{
      build($_builder, $_state, resultType, address, memoryType,
            /*sign_extend=*/false, isVolatile,
            alignment ? $_builder.getI64IntegerAttr(*alignment)
                      : ::mlir::IntegerAttr());
    }]>,
    OpBuilder<(ins "::mlir::Type":$resultType, "::mlir::Value":$address,
      CArg<"std::optional<uint64_t>", "std::nullopt">:$alignment,
      CArg<"bool", "false">:$isVolatile), [{
      build($_builder, $_state, resultType, address,
            /*memoryType=*/::mlir::TypeAttr(), alignment, isVolatile);
    }]>
  ];
  let hasVerifier = 1;
}

def WAMI_StoreOp : WAMI_Op<"store", [
    MemoryEffects<[MemWrite]>,
    NarrowAccessIsI32<"value">
]> {
  let summary = "Store value to linear memory";
  let description = [{
    Store a value to WebAssembly linear memory at the given address.
    The address is a 32-bit integer (i32) representing a byte offset
    into linear memory. With a `memory_type`, only the low bits of the value
    that fit that type are written.

  }] # MemoryAccessModifierDoc # [{
    Example:
    ```mlir
    wami.store %addr, %value : i32
    wami.store %addr, %float : f32
    wami.store %addr, %value to i8 : i32
    wami.store %addr, %value volatile align 1 : i64
    ```
  }];
  let arguments = (ins
    I32:$address,
    WAMI_NumericType:$value,
    OptionalAttr<WAMI_NarrowMemoryTypeAttr>:$memory_type,
    UnitAttr:$is_volatile,
    OptionalAttr<WAMI_AlignmentAttr>:$alignment
  );
  let assemblyFormat = [{
    $address `,` $value (`to` $memory_type^)? (`volatile` $is_volatile^)?
    (`align` $alignment^)? attr-dict `:` type($value)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$address, "::mlir::Value":$value,
      "::mlir::TypeAttr":$memoryType,
      CArg<"std::optional<uint64_t>", "std::nullopt">:$alignment,
      CArg<"bool", "false">:$isVolatile), [{
      build($_builder, $_state, address, value, memoryType, isVolatile,
            alignment ? $_builder.getI64IntegerAttr(*alignment)
                      : ::mlir::IntegerAttr());
    }]>,
    OpBuilder<(ins "::mlir::Value":$address, "::mlir::Value":$value,
      CArg<"std::optional<uint64_t>", "std::nullopt">:$alignment,
      CArg<"bool", "false">:$isVolatile), [{
      build($_builder, $_state, address, value,
            /*memoryType=*/::mlir::TypeAttr(), alignment, isVolatile);
    }]>
  ];
}

def WAMI_NonNumericScalarType
    : AnyTypeOf<[I8, I16, I128, F128],
                "scalar without a WebAssembly number type (i8, i16, i128 or "
                "f128)">;

def WAMI_ScalarLoadOp : WAMI_Op<"scalar_load", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Load a scalar that has no WebAssembly number type";
  let description = [{
    Load a little-endian i8, i16, i128 or f128 from linear memory. Front ends
    use it to read objects of such a type; `expand-f128`, `expand-wide-ints` and
    `legalize-int-widths` rewrite it to `wami.load`, which only transfers
    WebAssembly number types. No conversion to WebAssembly accepts it.

  }] # MemoryAccessModifierDoc # [{
    Example:
    ```mlir
    %byte = wami.scalar_load %addr : i8
    %wide = wami.scalar_load %addr volatile align 8 : i128
    ```
  }];
  let arguments = (ins
    I32:$address,
    UnitAttr:$is_volatile,
    OptionalAttr<WAMI_AlignmentAttr>:$alignment
  );
  let results = (outs WAMI_NonNumericScalarType:$result);
  let assemblyFormat = [{
    $address (`volatile` $is_volatile^)? (`align` $alignment^)? attr-dict
    `:` type($result)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Type":$resultType, "::mlir::Value":$address,
      CArg<"std::optional<uint64_t>", "std::nullopt">:$alignment,
      CArg<"bool", "false">:$isVolatile), [{
      build($_builder, $_state, resultType, address, isVolatile,
            alignment ? $_builder.getI64IntegerAttr(*alignment)
                      : ::mlir::IntegerAttr());
    }]>
  ];
}

def WAMI_ScalarStoreOp
    : WAMI_Op<"scalar_store", [MemoryEffects<[MemWrite]>]> {
  let summary = "Store a scalar that has no WebAssembly number type";
  let description = [{
    Store an i8, i16, i128 or f128 to linear memory in little-endian byte
    order, the counterpart of `wami.scalar_load`.

  }] # MemoryAccessModifierDoc # [{
    Example:
    ```mlir
    wami.scalar_store %addr, %byte : i8
    wami.scalar_store %addr, %wide volatile align 8 : i128
    ```
  }];
  let arguments = (ins
    I32:$address,
    WAMI_NonNumericScalarType:$value,
    UnitAttr:$is_volatile,
    OptionalAttr<WAMI_AlignmentAttr>:$alignment
  );
  let assemblyFormat = [{
    $address `,` $value (`volatile` $is_volatile^)? (`align` $alignment^)?
    attr-dict `:` type($value)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$address, "::mlir::Value":$value,
      CArg<"std::optional<uint64_t>", "std::nullopt">:$alignment,
      CArg<"bool", "false">:$isVolatile), [{
      build($_builder, $_state, address, value, isVolatile,
            alignment ? $_builder.getI64IntegerAttr(*alignment)
                      : ::mlir::IntegerAttr());
    }]>
  ];
}

def WAMI_AllocaOp : WAMI_Op<"alloca"> {
  let summary = "Reserve a fixed-size slot in the function's stack frame";
  let description = [{
    Yields the address of `size` bytes of linear-memory stack storage aligned
    to `alignment` bytes. The slot lives until the enclosing function returns,
    whatever block the op is in, and executing the op again yields the same
    address. The contents are uninitialized.

    Example:
    ```mlir
    %slot = wami.alloca size 16 align 4 : i32
    ```
  }];
  let arguments = (ins
    WAMI_ByteSizeAttr:$size,
    WAMI_AlignmentAttr:$alignment
  );
  let results = (outs
    Res<I32, "", [MemAlloc<AutomaticAllocationScopeResource>]>:$result
  );
  let assemblyFormat = [{
    `size` $size `align` $alignment attr-dict `:` type($result)
  }];
  let builders = [
    OpBuilder<(ins "uint64_t":$size, "uint64_t":$alignment), [{
      build($_builder, $_state, $_builder.getI32Type(), size, alignment);
    }]>
  ];
}

def WAMI_DynamicAllocaOp : WAMI_Op<"dynamic_alloca", [
    MemoryEffects<[MemAlloc<AutomaticAllocationScopeResource>, MemWrite]>
]> {
  let summary = "Allocate a run-time sized block on the linear-memory stack";
  let description = [{
    Moves the stack pointer down by at least `size` bytes and yields the
    address of the new block, aligned to `alignment` bytes. Every execution
    allocates a fresh block. The block lives until the function returns or
    until a `wami.stack_restore` of a stack pointer saved before the
    allocation.

    Besides allocating, the op reports a write because it changes the stack
    pointer observed by `wami.stack_save`.

    Example:
    ```mlir
    %vla = wami.dynamic_alloca %size align 16 : i32
    ```
  }];
  let arguments = (ins
    I32:$size,
    WAMI_AlignmentAttr:$alignment
  );
  let results = (outs I32:$result);
  let assemblyFormat = [{
    $size `align` $alignment attr-dict `:` type($result)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$size, "uint64_t":$alignment), [{
      build($_builder, $_state, $_builder.getI32Type(), size, alignment);
    }]>
  ];
}

def WAMI_StackSaveOp : WAMI_Op<"stack_save", [MemoryEffects<[MemRead]>]> {
  let summary = "Read the linear-memory stack pointer";
  let description = [{
    Yields the current stack pointer for a later `wami.stack_restore`.

    Example:
    ```mlir
    %sp = wami.stack_save : i32
    ```
  }];
  let results = (outs I32:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let builders = [
    OpBuilder<(ins), [{
      build($_builder, $_state, $_builder.getI32Type());
    }]>
  ];
}

def WAMI_StackRestoreOp
    : WAMI_Op<"stack_restore", [MemoryEffects<[MemWrite]>]> {
  let summary = "Reset the linear-memory stack pointer";
  let description = [{
    Sets the stack pointer to a value obtained from `wami.stack_save` in the
    same function, releasing every `wami.dynamic_alloca` block allocated
    since.

    Example:
    ```mlir
    wami.stack_restore %sp
    ```
  }];
  let arguments = (ins I32:$stack_pointer);
  let assemblyFormat = "$stack_pointer attr-dict";
}

def WAMI_MemoryCopyOp
    : WAMI_Op<"memory_copy", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Copy a byte range within linear memory";
  let description = [{
    Copies `size` bytes from address `source` to address `destination`. The
    ranges may overlap (memmove semantics). Corresponds to the WebAssembly
    bulk-memory instruction `memory.copy`.

    Example:
    ```mlir
    wami.memory_copy %dst, %src, %size
    ```
  }];
  let arguments = (ins I32:$destination, I32:$source, I32:$size);
  let assemblyFormat = "$destination `,` $source `,` $size attr-dict";
}

def WAMI_MemoryFillOp : WAMI_Op<"memory_fill", [MemoryEffects<[MemWrite]>]> {
  let summary = "Fill a byte range of linear memory";
  let description = [{
    Sets `size` bytes starting at address `destination` to the low 8 bits of
    `value`. Corresponds to the WebAssembly bulk-memory instruction
    `memory.fill`.

    Example:
    ```mlir
    wami.memory_fill %dst, %byte, %size
    ```
  }];
  let arguments = (ins I32:$destination, I32:$value, I32:$size);
  let assemblyFormat = "$destination `,` $value `,` $size attr-dict";
}

def WAMI_MemorySizeOp : WAMI_Op<"memory_size", [MemoryEffects<[MemRead]>]> {
  let summary = "Read the size of linear memory";
  let description = [{
    Yields the current size of linear memory in pages of 64 KiB. Corresponds to
    the WebAssembly instruction `memory.size`.

    Example:
    ```mlir
    %pages = wami.memory_size : i32
    ```
  }];
  let results = (outs I32:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let builders = [
    OpBuilder<(ins), [{
      build($_builder, $_state, $_builder.getI32Type());
    }]>
  ];
}

def WAMI_MemoryGrowOp
    : WAMI_Op<"memory_grow", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Add pages to linear memory";
  let description = [{
    Enlarges linear memory by `delta` pages of 64 KiB and yields its previous
    size in pages, or -1 if it cannot grow by that much. Corresponds to the
    WebAssembly instruction `memory.grow`.

    Example:
    ```mlir
    %previous = wami.memory_grow %delta : i32
    ```
  }];
  let arguments = (ins I32:$delta);
  let results = (outs I32:$result);
  let assemblyFormat = "$delta attr-dict `:` type($result)";
  let builders = [
    OpBuilder<(ins "::mlir::Value":$delta), [{
      build($_builder, $_state, $_builder.getI32Type(), delta);
    }]>
  ];
}

#endif // WAMI_MEMORY_OPS
