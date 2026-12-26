// RUN: wasm-opt %s --split-input-file --lower-setjmp --verify-diagnostics

func.func private @setjmp(i32) -> i32
func.func @address() -> i32 {
  // expected-error @+1 {{setjmp can only be called directly, its address has no meaning}}
  %0 = wami.func_address @setjmp : i32
  return %0 : i32
}

// -----

func.func private @setjmp(i32) -> i32
func.func @structured(%buf: i32, %condition: i1) {
  scf.if %condition {
    // expected-error @+1 {{setjmp must be lowered before control flow is structured}}
    %0 = func.call @setjmp(%buf) : (i32) -> i32
  }
  return
}

// -----

// expected-error @+1 {{setjmp is declared with type '() -> i32', expected '(i32) -> i32'}}
func.func private @setjmp() -> i32

// -----

// expected-error @+1 {{longjmp is declared with type '(i32) -> ()', expected '(i32, i32) -> ()'}}
func.func private @longjmp(i32)

// -----

func.func private @setjmp(i32) -> i32
// expected-error @+1 {{__wasm_setjmp conflicts with a function of the setjmp runtime}}
func.func @__wasm_setjmp() {
  return
}
func.func @save(%buf: i32) {
  %0 = call @setjmp(%buf) : (i32) -> i32
  return
}
