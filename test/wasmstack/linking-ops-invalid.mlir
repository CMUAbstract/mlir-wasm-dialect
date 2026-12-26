// RUN: wasm-opt %s -split-input-file -verify-diagnostics

wasmstack.module {
  // expected-error @+1 {{cannot be both local and weak}}
  wasmstack.data_object @both local weak size = 4 align = 4
}

// -----

wasmstack.module {
  // expected-error @+1 {{alignment must be a power of two, but got 3}}
  wasmstack.data_object @misaligned size = 4 align = 3
}

// -----

wasmstack.module {
  // expected-error @+1 {{payload has 2 bytes but size is 4}}
  wasmstack.data_object @short size = 4 align = 1 "ab"
}

// -----

wasmstack.module {
  // expected-error @+1 {{size must fit in 32 bits}}
  wasmstack.data_object @huge size = 4294967296 align = 1
}

// -----

wasmstack.module {
  wasmstack.data_object @target size = 4 align = 4
  // expected-error @+1 {{relocations require an explicit payload}}
  wasmstack.data_object @implicit size = 4 align = 4 relocations [#wasmstack.address_reloc<offset = 0, symbol = @target>]
}

// -----

wasmstack.module {
  wasmstack.data_object @target size = 4 align = 4
  // expected-error @+1 {{relocation at offset 4 does not fit in 6 bytes}}
  wasmstack.data_object @truncated size = 6 align = 4 "\00\00\00\00\00\00" relocations [#wasmstack.address_reloc<offset = 4, symbol = @target>]
}

// -----

wasmstack.module {
  wasmstack.data_object @target size = 4 align = 4
  // expected-error @+1 {{relocations must be sorted by offset and must not overlap}}
  wasmstack.data_object @overlapping size = 8 align = 4 "\00\00\00\00\00\00\00\00" relocations [#wasmstack.address_reloc<offset = 2, symbol = @target>, #wasmstack.address_reloc<offset = 4, symbol = @target>]
}

// -----

wasmstack.module {
  // expected-error @+1 {{relocations must be #wasmstack.address_reloc or #wasmstack.function_reloc attributes, but got 0 : i32}}
  wasmstack.data_object @untyped size = 4 align = 4 "\00\00\00\00" relocations [0 : i32]
}

// -----

wasmstack.module {
  // expected-error @+1 {{imported global type must be i32, i64, f32 or f64, but got 'i8'}}
  wasmstack.import_global "narrow" from "env" as @narrow : i8
}

// -----

wasmstack.module {
  // expected-error @+1 {{cannot be both local and weak}}
  wasmstack.func @both : () -> () local weak {
    wasmstack.return
  }
}

// -----

wasmstack.module {
  // expected-error @+1 {{a local function cannot be exported}}
  wasmstack.func @hidden : () -> () local export("hidden") {
    wasmstack.return
  }
}

// -----

wasmstack.module {
  // expected-error @+1 {{an init function must have type () -> ()}}
  wasmstack.func @constructor : (i32) -> () init_priority(101) {
    wasmstack.return
  }
}
