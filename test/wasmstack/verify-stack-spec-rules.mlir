// RUN: wasm-opt %s -split-input-file -verify-wasmstack -verify-diagnostics

// Rules of the WebAssembly validation algorithm. Modules without an
// expected-error are valid and must be accepted.

wasmstack.module @br_table_targets_must_be_labels {
  wasmstack.func @f : () -> () {
    wasmstack.block @b : ([]) -> [] {
      wasmstack.i32.const 0
      // expected-error @+1 {{attribute 'targets' failed to satisfy constraint: flat symbol ref array attribute}}
      wasmstack.br_table [1, 2] default @b
    }
  }
}

// -----

wasmstack.module @cont_new_on_polymorphic_stack {
  wasmstack.type.func @ft = () -> ()
  wasmstack.type.cont @ct = cont @ft
  wasmstack.func @f : () -> () {
    wasmstack.unreachable
    wasmstack.cont.new @ct
    wasmstack.drop : !wasmstack.contref_nonnull<@ct>
  }
}

// -----

wasmstack.module @cont_new_on_untyped_funcref {
  wasmstack.type.func @ft = () -> ()
  wasmstack.type.cont @ct = cont @ft
  wasmstack.func @f : (!wasmstack.funcref) -> () {
    wasmstack.local.get 0 : !wasmstack.funcref
    // expected-error @+1 {{cont.new expects typed funcref on stack, got '!wasmstack.funcref'}}
    wasmstack.cont.new @ct
    wasmstack.drop : !wasmstack.contref_nonnull<@ct>
  }
}

// -----

// A label may shadow an enclosing one; branches resolve to the innermost.
wasmstack.module @shadowed_label {
  wasmstack.func @f : () -> i32 {
    wasmstack.block @l : ([]) -> [i32] {
      wasmstack.block @l : ([]) -> [f32] {
        wasmstack.f32.const 1.0
        wasmstack.br @l
      }
      wasmstack.drop : f32
      wasmstack.i32.const 1
      wasmstack.br @l
    }
  }
}

// -----

wasmstack.module @call_indirect_stack_effect {
  wasmstack.func @valid : () -> i64 {
    wasmstack.f32.const 1.0
    wasmstack.i32.const 0
    wasmstack.call_indirect @t : (f32) -> i64
    wasmstack.return
  }

  wasmstack.func @missing_argument : () -> i64 {
    wasmstack.i32.const 0
    // expected-error @+1 {{stack underflow: expected 'f32'}}
    wasmstack.call_indirect @t : (f32) -> i64
    wasmstack.return
  }
}

// -----

wasmstack.module @if_without_else {
  wasmstack.func @passes_parameter_through : () -> i32 {
    wasmstack.i32.const 1
    wasmstack.i32.const 0
    wasmstack.if : ([i32]) -> [i32] then {
      wasmstack.nop
    }
  }

  wasmstack.func @drops_parameter : () -> () {
    wasmstack.i32.const 1
    wasmstack.i32.const 0
    // expected-error @+1 {{if without else requires matching parameter and result types}}
    wasmstack.if : ([i32]) -> [] then {
      wasmstack.drop : i32
    }
  }
}
