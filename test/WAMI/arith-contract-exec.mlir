// REQUIRES: wabt, wasm_interp
// RUN: wasm-opt %s --wami-convert-math --wami-convert-arith --wami-convert-func --reconcile-unrealized-casts --convert-to-wasmstack --verify-wasmstack \
// RUN:   | wasm-emit --mlir-to-wasm -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: wasm-interp %t.wasm --run-all-exports | FileCheck %s

// Edge cases of the scalar lowering, observed by running the module: NaN in
// every arith.cmpf predicate and in the min/max family, saturating
// float-to-integer conversion, i1 as a 0/1 value, carries and high halves,
// 32-bit index arithmetic. wasm-interp prints integers as unsigned.

func.func @compare_oeq(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf oeq, %a, %b : f64
  return %r : i1
}

func.func @compare_ogt(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf ogt, %a, %b : f64
  return %r : i1
}

func.func @compare_oge(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf oge, %a, %b : f64
  return %r : i1
}

func.func @compare_olt(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf olt, %a, %b : f64
  return %r : i1
}

func.func @compare_ole(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf ole, %a, %b : f64
  return %r : i1
}

func.func @compare_one(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf one, %a, %b : f64
  return %r : i1
}

func.func @compare_ord(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf ord, %a, %b : f64
  return %r : i1
}

func.func @compare_ueq(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf ueq, %a, %b : f64
  return %r : i1
}

func.func @compare_ugt(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf ugt, %a, %b : f64
  return %r : i1
}

func.func @compare_uge(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf uge, %a, %b : f64
  return %r : i1
}

func.func @compare_ult(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf ult, %a, %b : f64
  return %r : i1
}

func.func @compare_ule(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf ule, %a, %b : f64
  return %r : i1
}

func.func @compare_une(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf une, %a, %b : f64
  return %r : i1
}

func.func @compare_uno(%a: f64, %b: f64) -> i1 {
  %r = arith.cmpf uno, %a, %b : f64
  return %r : i1
}

func.func @compare_all(%a: f64, %b: f64) -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) {
  %oeq = call @compare_oeq(%a, %b) : (f64, f64) -> i1
  %ogt = call @compare_ogt(%a, %b) : (f64, f64) -> i1
  %oge = call @compare_oge(%a, %b) : (f64, f64) -> i1
  %olt = call @compare_olt(%a, %b) : (f64, f64) -> i1
  %ole = call @compare_ole(%a, %b) : (f64, f64) -> i1
  %one = call @compare_one(%a, %b) : (f64, f64) -> i1
  %ord = call @compare_ord(%a, %b) : (f64, f64) -> i1
  %ueq = call @compare_ueq(%a, %b) : (f64, f64) -> i1
  %ugt = call @compare_ugt(%a, %b) : (f64, f64) -> i1
  %uge = call @compare_uge(%a, %b) : (f64, f64) -> i1
  %ult = call @compare_ult(%a, %b) : (f64, f64) -> i1
  %ule = call @compare_ule(%a, %b) : (f64, f64) -> i1
  %une = call @compare_une(%a, %b) : (f64, f64) -> i1
  %uno = call @compare_uno(%a, %b) : (f64, f64) -> i1
  return %oeq, %ogt, %oge, %olt, %ole, %one, %ord, %ueq, %ugt, %uge, %ult, %ule, %une, %uno : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

func.func @float_to_int(%a: f64) -> (i32, i32, i64, i64) {
  %0 = arith.fptosi %a : f64 to i32
  %1 = arith.fptoui %a : f64 to i32
  %2 = arith.fptosi %a : f64 to i64
  %3 = arith.fptoui %a : f64 to i64
  return %0, %1, %2, %3 : i32, i32, i64, i64
}

func.func @int_to_float(%a: i64) -> (f64, f64, f32, f32) {
  %0 = arith.sitofp %a : i64 to f64
  %1 = arith.uitofp %a : i64 to f64
  %t = arith.trunci %a : i64 to i32
  %2 = arith.sitofp %t : i32 to f32
  %3 = arith.uitofp %t : i32 to f32
  return %0, %1, %2, %3 : f64, f64, f32, f32
}

func.func @bool_extensions(%a: i32) -> (i32, i64, i32, i64) {
  %bit = arith.trunci %a : i32 to i1
  %0 = arith.extui %bit : i1 to i32
  %1 = arith.extui %bit : i1 to i64
  %2 = arith.extsi %bit : i1 to i32
  %3 = arith.extsi %bit : i1 to i64
  return %0, %1, %2, %3 : i32, i64, i32, i64
}

func.func @width_changes(%a: i32, %b: i64) -> (i64, i64, i32) {
  %0 = arith.extsi %a : i32 to i64
  %1 = arith.extui %a : i32 to i64
  %2 = arith.trunci %b : i64 to i32
  return %0, %1, %2 : i64, i64, i32
}

func.func @narrow_bytes(%a: i32) -> (i32, i32) {
  %byte = arith.trunci %a : i32 to i8
  %0 = arith.extsi %byte : i8 to i32
  %1 = arith.extui %byte : i8 to i32
  return %0, %1 : i32, i32
}

func.func @float_min_max(%a: f64, %b: f64) -> (f64, f64, f64, f64) {
  %0 = arith.minimumf %a, %b : f64
  %1 = arith.maximumf %a, %b : f64
  %2 = arith.minnumf %a, %b : f64
  %3 = arith.maxnumf %a, %b : f64
  return %0, %1, %2, %3 : f64, f64, f64, f64
}

func.func @add_with_carry(%a: i32, %b: i32) -> (i32, i1) {
  %sum, %carry = arith.addui_extended %a, %b : i32, i1
  return %sum, %carry : i32, i1
}

func.func @multiply_high_signed(%a: i32, %b: i32) -> (i32, i32) {
  %low, %high = arith.mulsi_extended %a, %b : i32
  return %low, %high : i32, i32
}

func.func @multiply_high_unsigned(%a: i32, %b: i32) -> (i32, i32) {
  %low, %high = arith.mului_extended %a, %b : i32
  return %low, %high : i32, i32
}

func.func @shifts(%a: i32, %b: i32) -> (i32, i32, i32) {
  %0 = arith.shli %a, %b : i32
  %1 = arith.shrsi %a, %b : i32
  %2 = arith.shrui %a, %b : i32
  return %0, %1, %2 : i32, i32, i32
}

func.func @bit_math(%a: i32, %b: i64) -> (i32, i32, i32, i64, i32, i64) {
  %0 = math.ctlz %a : i32
  %1 = math.cttz %a : i32
  %2 = math.ctpop %a : i32
  %3 = math.ctlz %b : i64
  %4 = math.absi %a : i32
  %5 = math.absi %b : i64
  return %0, %1, %2, %3, %4, %5 : i32, i32, i32, i64, i32, i64
}

func.func @float_math(%a: f64, %b: f64) -> (f64, f64, f64, f64, f64, f64) {
  %0 = math.absf %a : f64
  %1 = math.copysign %a, %b : f64
  %2 = math.floor %a : f64
  %3 = math.ceil %a : f64
  %4 = math.trunc %a : f64
  %5 = math.sqrt %b : f64
  return %0, %1, %2, %3, %4, %5 : f64, f64, f64, f64, f64, f64
}

func.func @select_bool(%c: i32, %a: i32, %b: i32) -> i1 {
  %zero = arith.constant 0 : i32
  %cond = arith.cmpi ne, %c, %zero : i32
  %x = arith.cmpi sgt, %a, %b : i32
  %y = arith.cmpi ult, %a, %b : i32
  %r = arith.select %cond, %x, %y : i1
  return %r : i1
}

func.func @index_arithmetic(%a: i64, %b: i32) -> (i64, i64) {
  %ia = arith.index_cast %a : i64 to index
  %ib = arith.index_castui %b : i32 to index
  %three = arith.constant 3 : index
  %sum = arith.addi %ia, %ib : index
  %scaled = arith.muli %sum, %three : index
  %0 = arith.index_cast %scaled : index to i64
  %1 = arith.index_castui %scaled : index to i64
  return %0, %1 : i64, i64
}

// CHECK: compare_all_case0() => i32:0, i32:0, i32:0, i32:1, i32:1, i32:1, i32:1, i32:0, i32:0, i32:0, i32:1, i32:1, i32:1, i32:0
func.func @compare_all_case0() -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) attributes { exported } {
  %a0 = arith.constant 1.0 : f64
  %a1 = arith.constant 2.0 : f64
  %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13 = call @compare_all(%a0, %a1) : (f64, f64) -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1)
  return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// CHECK: compare_all_case1() => i32:1, i32:0, i32:1, i32:0, i32:1, i32:0, i32:1, i32:1, i32:0, i32:1, i32:0, i32:1, i32:0, i32:0
func.func @compare_all_case1() -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) attributes { exported } {
  %a0 = arith.constant 2.0 : f64
  %a1 = arith.constant 2.0 : f64
  %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13 = call @compare_all(%a0, %a1) : (f64, f64) -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1)
  return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// CHECK: compare_all_case2() => i32:0, i32:1, i32:1, i32:0, i32:0, i32:1, i32:1, i32:0, i32:1, i32:1, i32:0, i32:0, i32:1, i32:0
func.func @compare_all_case2() -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) attributes { exported } {
  %a0 = arith.constant 3.0 : f64
  %a1 = arith.constant 2.0 : f64
  %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13 = call @compare_all(%a0, %a1) : (f64, f64) -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1)
  return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// CHECK: compare_all_case3() => i32:0, i32:0, i32:0, i32:0, i32:0, i32:0, i32:0, i32:1, i32:1, i32:1, i32:1, i32:1, i32:1, i32:1
func.func @compare_all_case3() -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) attributes { exported } {
  %a0 = arith.constant 0x7FF8000000000000 : f64
  %a1 = arith.constant 2.0 : f64
  %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13 = call @compare_all(%a0, %a1) : (f64, f64) -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1)
  return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// CHECK: compare_all_case4() => i32:0, i32:0, i32:0, i32:0, i32:0, i32:0, i32:0, i32:1, i32:1, i32:1, i32:1, i32:1, i32:1, i32:1
func.func @compare_all_case4() -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) attributes { exported } {
  %a0 = arith.constant 2.0 : f64
  %a1 = arith.constant 0x7FF8000000000000 : f64
  %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13 = call @compare_all(%a0, %a1) : (f64, f64) -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1)
  return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// CHECK: compare_all_case5() => i32:1, i32:0, i32:1, i32:0, i32:1, i32:0, i32:1, i32:1, i32:0, i32:1, i32:0, i32:1, i32:0, i32:0
func.func @compare_all_case5() -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) attributes { exported } {
  %a0 = arith.constant 0.0 : f64
  %a1 = arith.constant -0.0 : f64
  %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13 = call @compare_all(%a0, %a1) : (f64, f64) -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1)
  return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12, %r13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// CHECK: float_to_int_case0() => i32:4294967295, i32:0, i64:18446744073709551615, i64:0
func.func @float_to_int_case0() -> (i32, i32, i64, i64) attributes { exported } {
  %a0 = arith.constant -1.5 : f64
  %r0, %r1, %r2, %r3 = call @float_to_int(%a0) : (f64) -> (i32, i32, i64, i64)
  return %r0, %r1, %r2, %r3 : i32, i32, i64, i64
}

// CHECK: float_to_int_case1() => i32:2147483647, i32:4294967295, i64:9223372036854775807, i64:18446744073709551615
func.func @float_to_int_case1() -> (i32, i32, i64, i64) attributes { exported } {
  %a0 = arith.constant 1.0e+30 : f64
  %r0, %r1, %r2, %r3 = call @float_to_int(%a0) : (f64) -> (i32, i32, i64, i64)
  return %r0, %r1, %r2, %r3 : i32, i32, i64, i64
}

// CHECK: float_to_int_case2() => i32:2147483648, i32:0, i64:9223372036854775808, i64:0
func.func @float_to_int_case2() -> (i32, i32, i64, i64) attributes { exported } {
  %a0 = arith.constant -1.0e+30 : f64
  %r0, %r1, %r2, %r3 = call @float_to_int(%a0) : (f64) -> (i32, i32, i64, i64)
  return %r0, %r1, %r2, %r3 : i32, i32, i64, i64
}

// CHECK: float_to_int_case3() => i32:0, i32:0, i64:0, i64:0
func.func @float_to_int_case3() -> (i32, i32, i64, i64) attributes { exported } {
  %a0 = arith.constant 0x7FF8000000000000 : f64
  %r0, %r1, %r2, %r3 = call @float_to_int(%a0) : (f64) -> (i32, i32, i64, i64)
  return %r0, %r1, %r2, %r3 : i32, i32, i64, i64
}

// CHECK: float_to_int_case4() => i32:2147483647, i32:3000000000, i64:3000000000, i64:3000000000
func.func @float_to_int_case4() -> (i32, i32, i64, i64) attributes { exported } {
  %a0 = arith.constant 3.0e+09 : f64
  %r0, %r1, %r2, %r3 = call @float_to_int(%a0) : (f64) -> (i32, i32, i64, i64)
  return %r0, %r1, %r2, %r3 : i32, i32, i64, i64
}

// CHECK: int_to_float_case0() => f64:-1.000000, f64:18446744073709551616.000000, f32:-1.000000, f32:4294967296.000000
func.func @int_to_float_case0() -> (f64, f64, f32, f32) attributes { exported } {
  %a0 = arith.constant -1 : i64
  %r0, %r1, %r2, %r3 = call @int_to_float(%a0) : (i64) -> (f64, f64, f32, f32)
  return %r0, %r1, %r2, %r3 : f64, f64, f32, f32
}

// CHECK: int_to_float_case1() => f64:4294967296.000000, f64:4294967296.000000, f32:0.000000, f32:0.000000
func.func @int_to_float_case1() -> (f64, f64, f32, f32) attributes { exported } {
  %a0 = arith.constant 4294967296 : i64
  %r0, %r1, %r2, %r3 = call @int_to_float(%a0) : (i64) -> (f64, f64, f32, f32)
  return %r0, %r1, %r2, %r3 : f64, f64, f32, f32
}

// CHECK: int_to_float_case2() => f64:-9223372036854775808.000000, f64:9223372036854775808.000000, f32:0.000000, f32:0.000000
func.func @int_to_float_case2() -> (f64, f64, f32, f32) attributes { exported } {
  %a0 = arith.constant -9223372036854775808 : i64
  %r0, %r1, %r2, %r3 = call @int_to_float(%a0) : (i64) -> (f64, f64, f32, f32)
  return %r0, %r1, %r2, %r3 : f64, f64, f32, f32
}

// CHECK: bool_extensions_case0() => i32:1, i64:1, i32:4294967295, i64:18446744073709551615
func.func @bool_extensions_case0() -> (i32, i64, i32, i64) attributes { exported } {
  %a0 = arith.constant 7 : i32
  %r0, %r1, %r2, %r3 = call @bool_extensions(%a0) : (i32) -> (i32, i64, i32, i64)
  return %r0, %r1, %r2, %r3 : i32, i64, i32, i64
}

// CHECK: bool_extensions_case1() => i32:0, i64:0, i32:0, i64:0
func.func @bool_extensions_case1() -> (i32, i64, i32, i64) attributes { exported } {
  %a0 = arith.constant 6 : i32
  %r0, %r1, %r2, %r3 = call @bool_extensions(%a0) : (i32) -> (i32, i64, i32, i64)
  return %r0, %r1, %r2, %r3 : i32, i64, i32, i64
}

// CHECK: width_changes_case0() => i64:18446744073709551614, i64:4294967294, i32:1
func.func @width_changes_case0() -> (i64, i64, i32) attributes { exported } {
  %a0 = arith.constant -2 : i32
  %a1 = arith.constant -4294967295 : i64
  %r0, %r1, %r2 = call @width_changes(%a0, %a1) : (i32, i64) -> (i64, i64, i32)
  return %r0, %r1, %r2 : i64, i64, i32
}

// CHECK: width_changes_case1() => i64:2147483647, i64:2147483647, i32:5
func.func @width_changes_case1() -> (i64, i64, i32) attributes { exported } {
  %a0 = arith.constant 2147483647 : i32
  %a1 = arith.constant 4294967301 : i64
  %r0, %r1, %r2 = call @width_changes(%a0, %a1) : (i32, i64) -> (i64, i64, i32)
  return %r0, %r1, %r2 : i64, i64, i32
}

// CHECK: narrow_bytes_case0() => i32:4294967240, i32:200
func.func @narrow_bytes_case0() -> (i32, i32) attributes { exported } {
  %a0 = arith.constant 200 : i32
  %r0, %r1 = call @narrow_bytes(%a0) : (i32) -> (i32, i32)
  return %r0, %r1 : i32, i32
}

// CHECK: narrow_bytes_case1() => i32:127, i32:127
func.func @narrow_bytes_case1() -> (i32, i32) attributes { exported } {
  %a0 = arith.constant 127 : i32
  %r0, %r1 = call @narrow_bytes(%a0) : (i32) -> (i32, i32)
  return %r0, %r1 : i32, i32
}

// CHECK: narrow_bytes_case2() => i32:4294967295, i32:255
func.func @narrow_bytes_case2() -> (i32, i32) attributes { exported } {
  %a0 = arith.constant -1 : i32
  %r0, %r1 = call @narrow_bytes(%a0) : (i32) -> (i32, i32)
  return %r0, %r1 : i32, i32
}

// CHECK: float_min_max_case0() => f64:1.000000, f64:2.000000, f64:1.000000, f64:2.000000
func.func @float_min_max_case0() -> (f64, f64, f64, f64) attributes { exported } {
  %a0 = arith.constant 1.0 : f64
  %a1 = arith.constant 2.0 : f64
  %r0, %r1, %r2, %r3 = call @float_min_max(%a0, %a1) : (f64, f64) -> (f64, f64, f64, f64)
  return %r0, %r1, %r2, %r3 : f64, f64, f64, f64
}

// CHECK: float_min_max_case1() => f64:nan, f64:nan, f64:2.000000, f64:2.000000
func.func @float_min_max_case1() -> (f64, f64, f64, f64) attributes { exported } {
  %a0 = arith.constant 0x7FF8000000000000 : f64
  %a1 = arith.constant 2.0 : f64
  %r0, %r1, %r2, %r3 = call @float_min_max(%a0, %a1) : (f64, f64) -> (f64, f64, f64, f64)
  return %r0, %r1, %r2, %r3 : f64, f64, f64, f64
}

// CHECK: float_min_max_case2() => f64:nan, f64:nan, f64:2.000000, f64:2.000000
func.func @float_min_max_case2() -> (f64, f64, f64, f64) attributes { exported } {
  %a0 = arith.constant 2.0 : f64
  %a1 = arith.constant 0x7FF8000000000000 : f64
  %r0, %r1, %r2, %r3 = call @float_min_max(%a0, %a1) : (f64, f64) -> (f64, f64, f64, f64)
  return %r0, %r1, %r2, %r3 : f64, f64, f64, f64
}

// CHECK: float_min_max_case3() => f64:-0.000000, f64:0.000000, f64:-0.000000, f64:0.000000
func.func @float_min_max_case3() -> (f64, f64, f64, f64) attributes { exported } {
  %a0 = arith.constant 0.0 : f64
  %a1 = arith.constant -0.0 : f64
  %r0, %r1, %r2, %r3 = call @float_min_max(%a0, %a1) : (f64, f64) -> (f64, f64, f64, f64)
  return %r0, %r1, %r2, %r3 : f64, f64, f64, f64
}

// CHECK: float_min_max_case4() => f64:-0.000000, f64:0.000000, f64:-0.000000, f64:0.000000
func.func @float_min_max_case4() -> (f64, f64, f64, f64) attributes { exported } {
  %a0 = arith.constant -0.0 : f64
  %a1 = arith.constant 0.0 : f64
  %r0, %r1, %r2, %r3 = call @float_min_max(%a0, %a1) : (f64, f64) -> (f64, f64, f64, f64)
  return %r0, %r1, %r2, %r3 : f64, f64, f64, f64
}

// CHECK: add_with_carry_case0() => i32:1, i32:1
func.func @add_with_carry_case0() -> (i32, i1) attributes { exported } {
  %a0 = arith.constant -1 : i32
  %a1 = arith.constant 2 : i32
  %r0, %r1 = call @add_with_carry(%a0, %a1) : (i32, i32) -> (i32, i1)
  return %r0, %r1 : i32, i1
}

// CHECK: add_with_carry_case1() => i32:2, i32:1
func.func @add_with_carry_case1() -> (i32, i1) attributes { exported } {
  %a0 = arith.constant -3 : i32
  %a1 = arith.constant 5 : i32
  %r0, %r1 = call @add_with_carry(%a0, %a1) : (i32, i32) -> (i32, i1)
  return %r0, %r1 : i32, i1
}

// CHECK: add_with_carry_case2() => i32:131072, i32:0
func.func @add_with_carry_case2() -> (i32, i1) attributes { exported } {
  %a0 = arith.constant 65536 : i32
  %a1 = arith.constant 65536 : i32
  %r0, %r1 = call @add_with_carry(%a0, %a1) : (i32, i32) -> (i32, i1)
  return %r0, %r1 : i32, i1
}

// CHECK: add_with_carry_case3() => i32:0, i32:1
func.func @add_with_carry_case3() -> (i32, i1) attributes { exported } {
  %a0 = arith.constant -2147483648 : i32
  %a1 = arith.constant -2147483648 : i32
  %r0, %r1 = call @add_with_carry(%a0, %a1) : (i32, i32) -> (i32, i1)
  return %r0, %r1 : i32, i1
}

// CHECK: multiply_high_signed_case0() => i32:4294967294, i32:4294967295
func.func @multiply_high_signed_case0() -> (i32, i32) attributes { exported } {
  %a0 = arith.constant -1 : i32
  %a1 = arith.constant 2 : i32
  %r0, %r1 = call @multiply_high_signed(%a0, %a1) : (i32, i32) -> (i32, i32)
  return %r0, %r1 : i32, i32
}

// CHECK: multiply_high_signed_case1() => i32:4294967281, i32:4294967295
func.func @multiply_high_signed_case1() -> (i32, i32) attributes { exported } {
  %a0 = arith.constant -3 : i32
  %a1 = arith.constant 5 : i32
  %r0, %r1 = call @multiply_high_signed(%a0, %a1) : (i32, i32) -> (i32, i32)
  return %r0, %r1 : i32, i32
}

// CHECK: multiply_high_signed_case2() => i32:0, i32:1
func.func @multiply_high_signed_case2() -> (i32, i32) attributes { exported } {
  %a0 = arith.constant 65536 : i32
  %a1 = arith.constant 65536 : i32
  %r0, %r1 = call @multiply_high_signed(%a0, %a1) : (i32, i32) -> (i32, i32)
  return %r0, %r1 : i32, i32
}

// CHECK: multiply_high_signed_case3() => i32:0, i32:1073741824
func.func @multiply_high_signed_case3() -> (i32, i32) attributes { exported } {
  %a0 = arith.constant -2147483648 : i32
  %a1 = arith.constant -2147483648 : i32
  %r0, %r1 = call @multiply_high_signed(%a0, %a1) : (i32, i32) -> (i32, i32)
  return %r0, %r1 : i32, i32
}

// CHECK: multiply_high_unsigned_case0() => i32:4294967294, i32:1
func.func @multiply_high_unsigned_case0() -> (i32, i32) attributes { exported } {
  %a0 = arith.constant -1 : i32
  %a1 = arith.constant 2 : i32
  %r0, %r1 = call @multiply_high_unsigned(%a0, %a1) : (i32, i32) -> (i32, i32)
  return %r0, %r1 : i32, i32
}

// CHECK: multiply_high_unsigned_case1() => i32:4294967281, i32:4
func.func @multiply_high_unsigned_case1() -> (i32, i32) attributes { exported } {
  %a0 = arith.constant -3 : i32
  %a1 = arith.constant 5 : i32
  %r0, %r1 = call @multiply_high_unsigned(%a0, %a1) : (i32, i32) -> (i32, i32)
  return %r0, %r1 : i32, i32
}

// CHECK: multiply_high_unsigned_case2() => i32:0, i32:1
func.func @multiply_high_unsigned_case2() -> (i32, i32) attributes { exported } {
  %a0 = arith.constant 65536 : i32
  %a1 = arith.constant 65536 : i32
  %r0, %r1 = call @multiply_high_unsigned(%a0, %a1) : (i32, i32) -> (i32, i32)
  return %r0, %r1 : i32, i32
}

// CHECK: multiply_high_unsigned_case3() => i32:0, i32:1073741824
func.func @multiply_high_unsigned_case3() -> (i32, i32) attributes { exported } {
  %a0 = arith.constant -2147483648 : i32
  %a1 = arith.constant -2147483648 : i32
  %r0, %r1 = call @multiply_high_unsigned(%a0, %a1) : (i32, i32) -> (i32, i32)
  return %r0, %r1 : i32, i32
}

// CHECK: shifts_case0() => i32:4294967232, i32:4294967292, i32:1073741820
func.func @shifts_case0() -> (i32, i32, i32) attributes { exported } {
  %a0 = arith.constant -16 : i32
  %a1 = arith.constant 2 : i32
  %r0, %r1, %r2 = call @shifts(%a0, %a1) : (i32, i32) -> (i32, i32, i32)
  return %r0, %r1, %r2 : i32, i32, i32
}

// CHECK: shifts_case1() => i32:2147483648, i32:0, i32:0
func.func @shifts_case1() -> (i32, i32, i32) attributes { exported } {
  %a0 = arith.constant 1 : i32
  %a1 = arith.constant 31 : i32
  %r0, %r1, %r2 = call @shifts(%a0, %a1) : (i32, i32) -> (i32, i32, i32)
  return %r0, %r1, %r2 : i32, i32, i32
}

// CHECK: shifts_case2() => i32:4294967295, i32:4294967295, i32:4294967295
func.func @shifts_case2() -> (i32, i32, i32) attributes { exported } {
  %a0 = arith.constant -1 : i32
  %a1 = arith.constant 0 : i32
  %r0, %r1, %r2 = call @shifts(%a0, %a1) : (i32, i32) -> (i32, i32, i32)
  return %r0, %r1, %r2 : i32, i32, i32
}

// CHECK: bit_math_case0() => i32:31, i32:0, i32:1, i64:0, i32:1, i64:7
func.func @bit_math_case0() -> (i32, i32, i32, i64, i32, i64) attributes { exported } {
  %a0 = arith.constant 1 : i32
  %a1 = arith.constant -7 : i64
  %r0, %r1, %r2, %r3, %r4, %r5 = call @bit_math(%a0, %a1) : (i32, i64) -> (i32, i32, i32, i64, i32, i64)
  return %r0, %r1, %r2, %r3, %r4, %r5 : i32, i32, i32, i64, i32, i64
}

// CHECK: bit_math_case1() => i32:0, i32:3, i32:29, i64:61, i32:8, i64:5
func.func @bit_math_case1() -> (i32, i32, i32, i64, i32, i64) attributes { exported } {
  %a0 = arith.constant -8 : i32
  %a1 = arith.constant 5 : i64
  %r0, %r1, %r2, %r3, %r4, %r5 = call @bit_math(%a0, %a1) : (i32, i64) -> (i32, i32, i32, i64, i32, i64)
  return %r0, %r1, %r2, %r3, %r4, %r5 : i32, i32, i32, i64, i32, i64
}

// CHECK: bit_math_case2() => i32:32, i32:32, i32:0, i64:64, i32:0, i64:0
func.func @bit_math_case2() -> (i32, i32, i32, i64, i32, i64) attributes { exported } {
  %a0 = arith.constant 0 : i32
  %a1 = arith.constant 0 : i64
  %r0, %r1, %r2, %r3, %r4, %r5 = call @bit_math(%a0, %a1) : (i32, i64) -> (i32, i32, i32, i64, i32, i64)
  return %r0, %r1, %r2, %r3, %r4, %r5 : i32, i32, i32, i64, i32, i64
}

// CHECK: bit_math_case3() => i32:0, i32:31, i32:1, i64:0, i32:2147483648, i64:9223372036854775808
func.func @bit_math_case3() -> (i32, i32, i32, i64, i32, i64) attributes { exported } {
  %a0 = arith.constant -2147483648 : i32
  %a1 = arith.constant -9223372036854775808 : i64
  %r0, %r1, %r2, %r3, %r4, %r5 = call @bit_math(%a0, %a1) : (i32, i64) -> (i32, i32, i32, i64, i32, i64)
  return %r0, %r1, %r2, %r3, %r4, %r5 : i32, i32, i32, i64, i32, i64
}

// CHECK: float_math_case0() => f64:2.500000, f64:2.500000, f64:-3.000000, f64:-2.000000, f64:-2.000000, f64:2.000000
func.func @float_math_case0() -> (f64, f64, f64, f64, f64, f64) attributes { exported } {
  %a0 = arith.constant -2.5 : f64
  %a1 = arith.constant 4.0 : f64
  %r0, %r1, %r2, %r3, %r4, %r5 = call @float_math(%a0, %a1) : (f64, f64) -> (f64, f64, f64, f64, f64, f64)
  return %r0, %r1, %r2, %r3, %r4, %r5 : f64, f64, f64, f64, f64, f64
}

// CHECK: float_math_case1() => f64:2.500000, f64:-2.500000, f64:2.000000, f64:3.000000, f64:2.000000, f64:-0.000000
func.func @float_math_case1() -> (f64, f64, f64, f64, f64, f64) attributes { exported } {
  %a0 = arith.constant 2.5 : f64
  %a1 = arith.constant -0.0 : f64
  %r0, %r1, %r2, %r3, %r4, %r5 = call @float_math(%a0, %a1) : (f64, f64) -> (f64, f64, f64, f64, f64, f64)
  return %r0, %r1, %r2, %r3, %r4, %r5 : f64, f64, f64, f64, f64, f64
}

// CHECK: float_math_case2() => f64:0.500000, f64:0.500000, f64:-1.000000, f64:-0.000000, f64:-0.000000, f64:1.414214
func.func @float_math_case2() -> (f64, f64, f64, f64, f64, f64) attributes { exported } {
  %a0 = arith.constant -0.5 : f64
  %a1 = arith.constant 2.0 : f64
  %r0, %r1, %r2, %r3, %r4, %r5 = call @float_math(%a0, %a1) : (f64, f64) -> (f64, f64, f64, f64, f64, f64)
  return %r0, %r1, %r2, %r3, %r4, %r5 : f64, f64, f64, f64, f64, f64
}

// CHECK: float_math_case3() => f64:inf, f64:-inf, f64:inf, f64:inf, f64:inf, f64:nan
func.func @float_math_case3() -> (f64, f64, f64, f64, f64, f64) attributes { exported } {
  %a0 = arith.constant 0x7FF0000000000000 : f64
  %a1 = arith.constant -1.0 : f64
  %r0, %r1, %r2, %r3, %r4, %r5 = call @float_math(%a0, %a1) : (f64, f64) -> (f64, f64, f64, f64, f64, f64)
  return %r0, %r1, %r2, %r3, %r4, %r5 : f64, f64, f64, f64, f64, f64
}

// CHECK: select_bool_case0() => i32:1
func.func @select_bool_case0() -> (i1) attributes { exported } {
  %a0 = arith.constant 1 : i32
  %a1 = arith.constant 5 : i32
  %a2 = arith.constant 3 : i32
  %r0 = call @select_bool(%a0, %a1, %a2) : (i32, i32, i32) -> (i1)
  return %r0 : i1
}

// CHECK: select_bool_case1() => i32:0
func.func @select_bool_case1() -> (i1) attributes { exported } {
  %a0 = arith.constant 0 : i32
  %a1 = arith.constant 5 : i32
  %a2 = arith.constant 3 : i32
  %r0 = call @select_bool(%a0, %a1, %a2) : (i32, i32, i32) -> (i1)
  return %r0 : i1
}

// CHECK: select_bool_case2() => i32:1
func.func @select_bool_case2() -> (i1) attributes { exported } {
  %a0 = arith.constant 0 : i32
  %a1 = arith.constant 3 : i32
  %a2 = arith.constant 5 : i32
  %r0 = call @select_bool(%a0, %a1, %a2) : (i32, i32, i32) -> (i1)
  return %r0 : i1
}

// CHECK: select_bool_case3() => i32:0
func.func @select_bool_case3() -> (i1) attributes { exported } {
  %a0 = arith.constant 1 : i32
  %a1 = arith.constant -1 : i32
  %a2 = arith.constant 1 : i32
  %r0 = call @select_bool(%a0, %a1, %a2) : (i32, i32, i32) -> (i1)
  return %r0 : i1
}

// CHECK: select_bool_case4() => i32:0
func.func @select_bool_case4() -> (i1) attributes { exported } {
  %a0 = arith.constant 0 : i32
  %a1 = arith.constant -1 : i32
  %a2 = arith.constant 1 : i32
  %r0 = call @select_bool(%a0, %a1, %a2) : (i32, i32, i32) -> (i1)
  return %r0 : i1
}

// CHECK: index_arithmetic_case0() => i64:18446744073709551610, i64:4294967290
func.func @index_arithmetic_case0() -> (i64, i64) attributes { exported } {
  %a0 = arith.constant -5 : i64
  %a1 = arith.constant 3 : i32
  %r0, %r1 = call @index_arithmetic(%a0, %a1) : (i64, i32) -> (i64, i64)
  return %r0, %r1 : i64, i64
}

// CHECK: index_arithmetic_case1() => i64:6, i64:6
func.func @index_arithmetic_case1() -> (i64, i64) attributes { exported } {
  %a0 = arith.constant 4294967297 : i64
  %a1 = arith.constant 1 : i32
  %r0, %r1 = call @index_arithmetic(%a0, %a1) : (i64, i32) -> (i64, i64)
  return %r0, %r1 : i64, i64
}

// CHECK: index_arithmetic_case2() => i64:2, i64:2
func.func @index_arithmetic_case2() -> (i64, i64) attributes { exported } {
  %a0 = arith.constant 1431655765 : i64
  %a1 = arith.constant 1 : i32
  %r0, %r1 = call @index_arithmetic(%a0, %a1) : (i64, i32) -> (i64, i64)
  return %r0, %r1 : i64, i64
}
