// RUN: wasm-opt %s --split-input-file --verify-diagnostics

// expected-error @+1 {{an external tag cannot be exported}}
wami.tag @both external : (i32) -> () export "both"

// -----

func.func @unknown_tag() {
  // expected-error @+1 {{unknown wami.tag symbol @missing}}
  wami.try {
    wami.try.yield
  } catch @missing {
    wami.try.yield
  }
  return
}

// -----

wami.tag @suspension : () -> (i32)
func.func @suspension_tag() {
  // expected-error @+1 {{the tag of an exception must not have results}}
  wami.try {
    wami.try.yield
  } catch @suspension {
    wami.try.yield
  }
  return
}

// -----

wami.tag @failure : (i32) -> ()
func.func @payload_mismatch() {
  // expected-error @+1 {{handler argument arity mismatch: expected 1 but got 0}}
  wami.try {
    wami.try.yield
  } catch @failure {
    wami.try.yield
  }
  return
}

// -----

wami.tag @failure : () -> ()
func.func @yield_mismatch(%x: f32) -> i32 {
  %result = wami.try -> i32 {
    // expected-error @+1 {{try.yield type mismatch at index 0: expected 'i32' but got 'f32'}}
    wami.try.yield %x : f32
  } catch @failure {
    %zero = arith.constant 0 : i32
    wami.try.yield %zero : i32
  }
  return %result : i32
}
