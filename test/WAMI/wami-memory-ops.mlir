// RUN: wasm-opt %s | FileCheck %s
// RUN: wasm-opt %s -mlir-print-op-generic | wasm-opt | FileCheck %s

wami.global @buffer size 16 align 4
func.func private @callee(i32) -> i32

// CHECK-LABEL: func.func @load_value_types
func.func @load_value_types(%addr: i32) {
  // CHECK: wami.scalar_load %{{.*}} : i8
  %a = wami.scalar_load %addr : i8
  // CHECK: wami.scalar_load %{{.*}} : i16
  %b = wami.scalar_load %addr : i16
  // CHECK: wami.load %{{.*}} : i32
  %c = wami.load %addr : i32
  // CHECK: wami.load %{{.*}} : i64
  %d = wami.load %addr : i64
  // CHECK: wami.scalar_load %{{.*}} : i128
  %e = wami.scalar_load %addr : i128
  // CHECK: wami.load %{{.*}} : f32
  %f = wami.load %addr : f32
  // CHECK: wami.load %{{.*}} : f64
  %g = wami.load %addr : f64
  // CHECK: wami.scalar_load %{{.*}} : f128
  %h = wami.scalar_load %addr : f128
  return
}

// CHECK-LABEL: func.func @load_modifiers
func.func @load_modifiers(%addr: i32) {
  // CHECK: wami.load %{{.*}} align 1 : i32
  %a = wami.load %addr align 1 : i32
  // CHECK: wami.scalar_load %{{.*}} volatile : i16
  %b = wami.scalar_load %addr volatile : i16
  // CHECK: wami.load %{{.*}} from i8 : i32
  %c = wami.load %addr from i8 : i32
  // CHECK: wami.load %{{.*}} from i16 signed : i32
  %d = wami.load %addr from i16 signed : i32
  // CHECK: wami.load %{{.*}} from i16 signed volatile align 2 : i32
  %e = wami.load %addr from i16 signed volatile align 2 : i32
  // CHECK: wami.scalar_load %{{.*}} volatile align 8 : i128
  %f = wami.scalar_load %addr volatile align 8 : i128
  return
}

// CHECK-LABEL: func.func @store_forms
func.func @store_forms(%addr: i32, %byte: i8, %word: i32, %wide: i64, %huge: i128, %quad: f128) {
  // CHECK: wami.scalar_store %{{.*}}, %{{.*}} : i8
  wami.scalar_store %addr, %byte : i8
  // CHECK: wami.scalar_store %{{.*}}, %{{.*}} : i128
  wami.scalar_store %addr, %huge : i128
  // CHECK: wami.scalar_store %{{.*}}, %{{.*}} : f128
  wami.scalar_store %addr, %quad : f128
  // CHECK: wami.store %{{.*}}, %{{.*}} align 1 : i32
  wami.store %addr, %word align 1 : i32
  // CHECK: wami.store %{{.*}}, %{{.*}} volatile : i32
  wami.store %addr, %word volatile : i32
  // CHECK: wami.store %{{.*}}, %{{.*}} to i8 : i32
  wami.store %addr, %word to i8 : i32
  // CHECK: wami.store %{{.*}}, %{{.*}} to i16 volatile align 4 : i32
  wami.store %addr, %word to i16 volatile align 4 : i32
  // CHECK: wami.store %{{.*}}, %{{.*}} volatile align 4 : i64
  wami.store %addr, %wide volatile align 4 : i64
  // CHECK: wami.scalar_store %{{.*}}, %{{.*}} volatile align 1 : i8
  wami.scalar_store %addr, %byte volatile align 1 : i8
  return
}

// CHECK-LABEL: func.func @stack_frame
func.func @stack_frame(%count: i32) -> i32 {
  // CHECK: %[[SLOT:.*]] = wami.alloca size 16 align 8 : i32
  %slot = wami.alloca size 16 align 8 : i32
  // CHECK: wami.alloca size 0 align 1 : i32
  %empty = wami.alloca size 0 align 1 : i32
  // CHECK: %[[SP:.*]] = wami.stack_save : i32
  %sp = wami.stack_save : i32
  // CHECK: wami.dynamic_alloca %{{.*}} align 16 : i32
  %vla = wami.dynamic_alloca %count align 16 : i32
  // CHECK: wami.stack_restore %[[SP]]
  wami.stack_restore %sp
  return %slot : i32
}

// CHECK-LABEL: func.func @addresses
func.func @addresses() -> (i32, i32, i32, i32) {
  // CHECK: wami.symbol_address @buffer : i32
  %base = wami.symbol_address @buffer : i32
  // CHECK: wami.symbol_address @buffer + 8 : i32
  %inside = wami.symbol_address @buffer + 8 : i32
  // CHECK: wami.symbol_address @buffer + -4 : i32
  %before = wami.symbol_address @buffer + -4 : i32
  // CHECK: wami.func_address @callee : i32
  %function = wami.func_address @callee : i32
  return %base, %inside, %before, %function : i32, i32, i32, i32
}

// CHECK-LABEL: func.func @indirect_calls
func.func @indirect_calls(%callee: i32, %a: i32, %b: i64, %c: i128, %d: f128) -> i32 {
  // CHECK: wami.call_indirect %{{.*}}() : () -> ()
  wami.call_indirect %callee() : () -> ()
  // CHECK: %[[R:.*]] = wami.call_indirect %{{.*}}(%{{.*}}, %{{.*}}) : (i32, i64) -> i32
  %r = wami.call_indirect %callee(%a, %b) : (i32, i64) -> i32
  // CHECK: wami.call_indirect %{{.*}}(%{{.*}}, %{{.*}}) : (i128, f128) -> (f32, f64)
  %x, %y = wami.call_indirect %callee(%c, %d) : (i128, f128) -> (f32, f64)
  return %r : i32
}

// CHECK-LABEL: func.func @bulk_memory_and_trap
func.func @bulk_memory_and_trap(%dst: i32, %src: i32, %size: i32, %byte: i32) {
  // CHECK: wami.memory_copy %{{.*}}, %{{.*}}, %{{.*}}
  wami.memory_copy %dst, %src, %size
  // CHECK: wami.memory_fill %{{.*}}, %{{.*}}, %{{.*}}
  wami.memory_fill %dst, %byte, %size
  // CHECK: wami.trap
  wami.trap
  // CHECK-NEXT: ub.unreachable
  ub.unreachable
}

// CHECK-LABEL: func.func @memory_size_and_growth
func.func @memory_size_and_growth(%delta: i32) -> (i32, i32) {
  // CHECK: %[[SIZE:.*]] = wami.memory_size : i32
  %size = wami.memory_size : i32
  // CHECK: %[[PREVIOUS:.*]] = wami.memory_grow %{{.*}} : i32
  %previous = wami.memory_grow %delta : i32
  // CHECK: return %[[SIZE]], %[[PREVIOUS]]
  return %size, %previous : i32, i32
}

// CHECK-LABEL: func.func @wasmssa_function_address
// CHECK: wami.func_address @wasm_callee : i32
wasmssa.func @wasm_callee() -> i32 {
  %zero = wasmssa.const 0 : i32
  wasmssa.return %zero : i32
}
func.func @wasmssa_function_address() -> i32 {
  %function = wami.func_address @wasm_callee : i32
  return %function : i32
}
