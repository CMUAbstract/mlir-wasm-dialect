// RUN: wasm-opt %s --split-input-file --verify-wasmstack --verify-diagnostics

wasmstack.module @valid {
  wasmstack.tag @failure : (i32, f32) -> ()
  wasmstack.func @payload_and_branch : () -> i32 {
    wasmstack.i64.const 1
    wasmstack.try @try : -> [i32] {
      wasmstack.i32.const 2
      wasmstack.i32.const 3
      wasmstack.br_if @try
    } catch @failure {
      wasmstack.drop : f32
      wasmstack.br @try
    }
    wasmstack.drop : i32
    wasmstack.drop : i64
    wasmstack.i32.const 0
    wasmstack.return
  }
}

// -----

wasmstack.module @missing_result {
  wasmstack.tag @failure : () -> ()
  wasmstack.func @body : () -> () {
    // expected-error @+1 {{stack height mismatch at frame exit: expected 1 values but got 0}}
    wasmstack.try @try : -> [i32] {
    } catch @failure {
      wasmstack.i32.const 0
    }
    wasmstack.drop : i32
    wasmstack.return
  }
}

// -----

wasmstack.module @leftover_payload {
  wasmstack.import_tag "failure" from "env" as @failure : (i32) -> ()
  wasmstack.func @handler : () -> () {
    // expected-error @+1 {{stack height mismatch at frame exit: expected 0 values but got 1}}
    wasmstack.try @try : -> [] {
    } catch @failure {
    }
    wasmstack.return
  }
}

// -----

wasmstack.module @enclosing_stack {
  wasmstack.tag @failure : () -> ()
  wasmstack.func @isolated : () -> () {
    wasmstack.i32.const 1
    wasmstack.try @try : -> [] {
      // expected-error @+1 {{stack underflow}}
      wasmstack.drop : i32
    } catch @failure {
    }
    wasmstack.return
  }
}

// -----

wasmstack.module @unknown_tag {
  wasmstack.func @catches : () -> () {
    // expected-error @+1 {{catch: unknown wasmstack.tag symbol @missing}}
    wasmstack.try @try : -> [] {
    } catch @missing {
    }
    wasmstack.return
  }
}
