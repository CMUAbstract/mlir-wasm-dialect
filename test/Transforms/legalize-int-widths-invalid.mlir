// RUN: wasm-opt %s --legalize-int-widths --allow-unregistered-dialect -split-input-file -verify-diagnostics

// Whether a narrow argument or result is sign- or zero-extended at a function
// boundary is part of the ABI, which a signless iN cannot express.

// expected-error @+1 {{narrow integer in the signature of a function that is not a private definition: how it is extended at the boundary is an ABI decision the frontend has to make}}
func.func @public_narrow_argument(%a: i8) {
  return
}

// -----

// expected-error @+1 {{narrow integer in the signature of a function that is not a private definition}}
func.func @public_narrow_result(%a: i32) -> i48 {
  %r = arith.extui %a : i32 to i48
  return %r : i48
}

// -----

// expected-error @+1 {{narrow integer in the signature of a function that is not a private definition}}
func.func private @declaration_narrow_argument(i16)

// -----

// expected-error @+1 {{narrow integer in the signature of a function that is not a private definition}}
func.func private @declaration_narrow_result() -> i8

// -----

func.func private @narrow_induction_variable(%lb: i8, %ub: i8, %step: i8) {
  // expected-error @+1 {{scf.for with a narrow integer induction variable is not supported}}
  scf.for %i = %lb to %ub step %step : i8 {
  }
  return
}

// -----

func.func private @unknown_op_narrow_operand(%a: i8) {
  // expected-error @+1 {{failed to legalize operation 'test.consume' that was explicitly marked illegal}}
  "test.consume"(%a) : (i8) -> ()
  return
}

// -----

func.func @unknown_op_narrow_result() {
  // expected-error @+1 {{failed to legalize operation 'test.produce' that was explicitly marked illegal}}
  %a = "test.produce"() : () -> i24
  return
}

// -----

func.func @unknown_op_narrow_region_argument() {
  // expected-error @+1 {{failed to legalize operation 'test.region' that was explicitly marked illegal}}
  "test.region"() ({
  ^bb0(%a: i8):
    "test.end"() : () -> ()
  }) : () -> ()
  return
}

// -----

func.func @memref_element(%m: memref<4xi8>, %i: index) -> i32 {
  // expected-error @+1 {{failed to legalize operation 'memref.load' that was explicitly marked illegal}}
  %a = memref.load %m[%i] : memref<4xi8>
  %r = arith.extui %a : i8 to i32
  return %r : i32
}

// -----

func.func private @integer_power(%a: i8) -> i8 {
  // expected-error @+1 {{failed to legalize operation 'math.ipowi' that was explicitly marked illegal}}
  %r = math.ipowi %a, %a : i8
  return %r : i8
}

// -----

func.func private @bitcast_to_narrow_float(%a: i16) -> f16 {
  // expected-error @+1 {{failed to legalize operation 'arith.bitcast' that was explicitly marked illegal}}
  %r = arith.bitcast %a : i16 to f16
  return %r : f16
}

// -----

// Signed division on i1 has no representation-independent replacement.

func.func @i1_divsi(%a: i1, %b: i1) -> i1 {
  // expected-error @+1 {{failed to legalize operation 'arith.divsi' that was explicitly marked illegal}}
  %r = arith.divsi %a, %b : i1
  return %r : i1
}

// -----

func.func @i1_remsi(%a: i1, %b: i1) -> i1 {
  // expected-error @+1 {{failed to legalize operation 'arith.remsi' that was explicitly marked illegal}}
  %r = arith.remsi %a, %b : i1
  return %r : i1
}

// -----

func.func @i1_addui_extended(%a: i1, %b: i1) -> i1 {
  // expected-error @+1 {{failed to legalize operation 'arith.addui_extended' that was explicitly marked illegal}}
  %sum, %overflow = arith.addui_extended %a, %b : i1, i1
  return %sum : i1
}

// -----

func.func @i1_mulsi_extended(%a: i1, %b: i1) -> i1 {
  // expected-error @+1 {{failed to legalize operation 'arith.mulsi_extended' that was explicitly marked illegal}}
  %low, %high = arith.mulsi_extended %a, %b : i1
  return %high : i1
}

// -----

func.func @i1_ctlz(%a: i1) -> i1 {
  // expected-error @+1 {{failed to legalize operation 'math.ctlz' that was explicitly marked illegal}}
  %r = math.ctlz %a : i1
  return %r : i1
}

// -----

func.func @i1_absi(%a: i1) -> i1 {
  // expected-error @+1 {{failed to legalize operation 'math.absi' that was explicitly marked illegal}}
  %r = math.absi %a : i1
  return %r : i1
}
