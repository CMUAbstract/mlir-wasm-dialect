// RUN: wasm-emit %s --mlir-to-wasm --relocatable -split-input-file -verify-diagnostics

// Linkers reject objects with continuation types.
wasmstack.module {
  wasmstack.type.func @ft = () -> ()
  // expected-error @+1 {{continuation types are not supported in relocatable output}}
  wasmstack.type.cont @ct = cont @ft
}

// -----

// Linkers renumber globals without patching global initializers.
wasmstack.module {
  wasmstack.global @a : i32 {
    wasmstack.i32.const 1
  }
  wasmstack.global @b : i32 {
    // expected-error @+1 {{cannot be relocated in a global initializer}}
    wasmstack.global.get @a : i32
  }
}

// -----

wasmstack.module {
  wasmstack.func @f : () -> () {
    wasmstack.return
  }
  wasmstack.global @r : !wasmstack.funcref {
    // expected-error @+1 {{cannot be relocated in a global initializer}}
    wasmstack.ref.func @f
  }
}

// -----

wasmstack.module {
  wasmstack.memory @memory min = 1
  // expected-error @+1 {{needs a base global in relocatable output, where the linker chooses the address}}
  wasmstack.data @memory offset = 1024 "abcd"
}

// -----

// Linkers ignore the element segments that fill tables.
wasmstack.module {
  // expected-error @+1 {{tables are not supported in relocatable output}}
  wasmstack.table @table []
}
