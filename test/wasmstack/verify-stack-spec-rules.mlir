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

// -----

wasmstack.module @values_pushed_in_dead_code_are_checked {
  wasmstack.func @valid : () -> i32 {
    wasmstack.f32.const 1.0
    wasmstack.unreachable
    wasmstack.i32.const 1
    wasmstack.add : i32
  }

  wasmstack.func @wrong_type : () -> () {
    wasmstack.unreachable
    wasmstack.f32.const 1.0
    // expected-error @+1 {{type mismatch: expected 'i32' but got 'f32'}}
    wasmstack.drop : i32
  }
}

// -----

wasmstack.module @block_nested_in_dead_code_is_checked {
  wasmstack.func @f : () -> () {
    wasmstack.unreachable
    // expected-error @+1 {{stack height mismatch at frame exit: expected 0 values but got 1}}
    wasmstack.block @c : ([]) -> [] {
      wasmstack.i32.const 1
    }
  }
}

// -----

wasmstack.module @dead_code_result_type {
  // expected-error @+1 {{frame result type mismatch at index 1: expected 'i32' but got 'f32'}}
  wasmstack.func @f : () -> (i64, i32) {
    wasmstack.unreachable
    wasmstack.f32.const 1.0
  }
}

// -----

wasmstack.module @br_if_in_dead_code {
  wasmstack.func @f : () -> i32 {
    wasmstack.block @l : ([]) -> [i32] {
      wasmstack.unreachable
      wasmstack.br_if @l
    }
  }
}

// -----

wasmstack.module @br_table_targets_with_different_types_in_dead_code {
  wasmstack.func @f : () -> i32 {
    wasmstack.block @a : ([]) -> [i32] {
      wasmstack.block @b : ([]) -> [f32] {
        wasmstack.unreachable
        wasmstack.br_table [@b] default @a
      }
      wasmstack.drop : f32
      wasmstack.i32.const 1
    }
  }
}

// -----

wasmstack.module @br_table_checks_operands_against_every_target {
  wasmstack.func @f : () -> i32 {
    wasmstack.block @a : ([]) -> [i32] {
      wasmstack.block @b : ([]) -> [f32] {
        wasmstack.i32.const 1
        wasmstack.i32.const 0
        // expected-error @+1 {{type mismatch: expected 'f32' but got 'i32'}}
        wasmstack.br_table [@b] default @a
      }
      wasmstack.drop : f32
      wasmstack.i32.const 1
    }
  }
}

// -----

wasmstack.module @switch_stack_effect {
  wasmstack.type.func @ft = (i32, !wasmstack.contref<@ct>) -> ()
  wasmstack.type.cont @ct = cont @ft
  wasmstack.tag @t : () -> ()
  wasmstack.func @f : (!wasmstack.contref<@ct>) -> () {
    wasmstack.i32.const 1
    wasmstack.local.get 0 : !wasmstack.contref<@ct>
    wasmstack.switch @ct (tag: @t)
    wasmstack.drop : !wasmstack.contref<@ct>
    wasmstack.drop : i32
  }
}

// -----

wasmstack.module @switch_target_without_continuation_argument {
  wasmstack.type.func @ft = (i32) -> ()
  wasmstack.type.cont @ct = cont @ft
  wasmstack.tag @t : () -> ()
  wasmstack.func @f : (!wasmstack.contref<@ct>) -> () {
    wasmstack.i32.const 1
    wasmstack.local.get 0 : !wasmstack.contref<@ct>
    // expected-error @+1 {{switch target must take a continuation reference as its last argument}}
    wasmstack.switch @ct (tag: @t)
  }
}

// -----

wasmstack.module @switch_result_mismatch {
  wasmstack.type.func @ft = (!wasmstack.contref<@ct>) -> ()
  wasmstack.type.cont @ct = cont @ft
  wasmstack.tag @t : () -> i32
  wasmstack.func @f : (!wasmstack.contref<@ct>) -> () {
    wasmstack.local.get 0 : !wasmstack.contref<@ct>
    // expected-error @+1 {{switch continuation and tag result types must match}}
    wasmstack.switch @ct (tag: @t)
  }
}

// -----

wasmstack.module @cont_bind_unbound_input_mismatch {
  wasmstack.type.func @src_ft = (i32, i64) -> i32
  wasmstack.type.cont @src = cont @src_ft
  wasmstack.type.func @dst_ft = (i32) -> i32
  wasmstack.type.cont @dst = cont @dst_ft
  wasmstack.func @f : (!wasmstack.contref<@src>) -> () {
    wasmstack.i32.const 1
    wasmstack.local.get 0 : !wasmstack.contref<@src>
    // expected-error @+1 {{unbound source continuation inputs must match destination continuation inputs}}
    wasmstack.cont.bind @src -> @dst
    wasmstack.drop : !wasmstack.contref_nonnull<@dst>
  }
}

// -----

wasmstack.module @cont_bind_to_supertype {
  wasmstack.type.func @ft = () -> ()
  wasmstack.type.cont @ct = cont @ft
  wasmstack.type.func @src_ft = (i32, !wasmstack.contref<@ct>) -> !wasmstack.contref_nonnull<@ct>
  wasmstack.type.cont @src = cont @src_ft
  wasmstack.type.func @dst_ft = (!wasmstack.contref_nonnull<@ct>) -> !wasmstack.contref<@ct>
  wasmstack.type.cont @dst = cont @dst_ft
  wasmstack.func @f : (!wasmstack.contref<@src>) -> () {
    wasmstack.i32.const 1
    wasmstack.local.get 0 : !wasmstack.contref<@src>
    wasmstack.cont.bind @src -> @dst
    wasmstack.drop : !wasmstack.contref_nonnull<@dst>
  }
}

// -----

wasmstack.module @switch_handler_result_mismatch {
  wasmstack.type.func @ft = () -> i32
  wasmstack.type.cont @ct = cont @ft
  wasmstack.tag @t : () -> i64
  wasmstack.func @f : (!wasmstack.contref<@ct>) -> i32 {
    wasmstack.local.get 0 : !wasmstack.contref<@ct>
    // expected-error @+1 {{switch handler tag and continuation result types must match}}
    wasmstack.resume @ct (@t -> switch)
  }
}
