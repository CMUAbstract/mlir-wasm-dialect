// RUN: wasm-opt %s --canonicalize --cse | FileCheck %s

wami.global @data size 8 align 4
func.func private @callee()

// CHECK-LABEL: func.func @unused_load_is_removed
// CHECK-NOT: wami.load
func.func @unused_load_is_removed(%addr: i32) {
  %unused = wami.load %addr : i32
  return
}

// CHECK-LABEL: func.func @unused_volatile_load_is_kept
// CHECK: wami.load %{{.*}} volatile : i32
func.func @unused_volatile_load_is_kept(%addr: i32) {
  %unused = wami.load %addr volatile : i32
  return
}

// CHECK-LABEL: func.func @repeated_loads_are_merged
// CHECK: %[[V:.*]] = wami.load
// CHECK-NOT: wami.load
// CHECK: return %[[V]], %[[V]]
func.func @repeated_loads_are_merged(%addr: i32) -> (i32, i32) {
  %first = wami.load %addr : i32
  %second = wami.load %addr : i32
  return %first, %second : i32, i32
}

// CHECK-LABEL: func.func @volatile_loads_are_not_merged
// CHECK: wami.load %{{.*}} volatile : i32
// CHECK: wami.load %{{.*}} volatile : i32
func.func @volatile_loads_are_not_merged(%addr: i32) -> (i32, i32) {
  %first = wami.load %addr volatile : i32
  %second = wami.load %addr volatile : i32
  return %first, %second : i32, i32
}

// CHECK-LABEL: func.func @scalar_loads_have_the_effects_of_loads
// CHECK: %[[BYTE:.*]] = wami.scalar_load %{{.*}} : i8
// CHECK-NOT: wami.scalar_load %{{.*}} : i8
// CHECK: wami.scalar_load %{{.*}} volatile : i16
// CHECK: return %[[BYTE]], %[[BYTE]]
func.func @scalar_loads_have_the_effects_of_loads(%addr: i32) -> (i8, i8) {
  %first = wami.scalar_load %addr : i8
  %second = wami.scalar_load %addr : i8
  %unused = wami.scalar_load %addr : i128
  %unused_volatile = wami.scalar_load %addr volatile : i16
  return %first, %second : i8, i8
}

// CHECK-LABEL: func.func @zero_and_sign_extending_loads_are_not_merged
// CHECK: wami.load %{{.*}} from i8 : i32
// CHECK: wami.load %{{.*}} from i8 signed : i32
func.func @zero_and_sign_extending_loads_are_not_merged(%addr: i32) -> (i32, i32) {
  %zext = wami.load %addr from i8 : i32
  %sext = wami.load %addr from i8 signed : i32
  return %zext, %sext : i32, i32
}

// CHECK-LABEL: func.func @store_separates_loads
// CHECK: wami.load
// CHECK: wami.store
// CHECK: wami.load
func.func @store_separates_loads(%addr: i32, %other: i32, %value: i32) -> (i32, i32) {
  %before = wami.load %addr : i32
  wami.store %other, %value : i32
  %after = wami.load %addr : i32
  return %before, %after : i32, i32
}

// CHECK-LABEL: func.func @memory_copy_separates_loads
// CHECK: wami.load
// CHECK: wami.memory_copy
// CHECK: wami.load
func.func @memory_copy_separates_loads(%addr: i32, %src: i32, %size: i32) -> (i32, i32) {
  %before = wami.load %addr : i32
  wami.memory_copy %addr, %src, %size
  %after = wami.load %addr : i32
  return %before, %after : i32, i32
}

// CHECK-LABEL: func.func @memory_fill_separates_loads
// CHECK: wami.load
// CHECK: wami.memory_fill
// CHECK: wami.load
func.func @memory_fill_separates_loads(%addr: i32, %byte: i32, %size: i32) -> (i32, i32) {
  %before = wami.load %addr : i32
  wami.memory_fill %addr, %byte, %size
  %after = wami.load %addr : i32
  return %before, %after : i32, i32
}

// CHECK-LABEL: func.func @memory_growth_separates_memory_sizes
// CHECK: wami.memory_size
// CHECK: wami.memory_grow
// CHECK: wami.memory_size
func.func @memory_growth_separates_memory_sizes(%delta: i32) -> (i32, i32) {
  %before = wami.memory_size : i32
  %unused = wami.memory_grow %delta : i32
  %after = wami.memory_size : i32
  return %before, %after : i32, i32
}

// CHECK-LABEL: func.func @calls_separate_loads
// CHECK: wami.load
// CHECK: wami.call_indirect
// CHECK: wami.load
// CHECK: call @callee
// CHECK: wami.load
func.func @calls_separate_loads(%addr: i32, %callee: i32) -> (i32, i32, i32) {
  %first = wami.load %addr : i32
  wami.call_indirect %callee() : () -> ()
  %second = wami.load %addr : i32
  call @callee() : () -> ()
  %third = wami.load %addr : i32
  return %first, %second, %third : i32, i32, i32
}

// CHECK-LABEL: func.func @unused_call_indirect_result_keeps_call
// CHECK: wami.call_indirect
func.func @unused_call_indirect_result_keeps_call(%callee: i32) {
  %unused = wami.call_indirect %callee() : () -> i32
  return
}

// CHECK-LABEL: func.func @allocas_are_distinct_objects
// CHECK: wami.alloca size 4 align 4
// CHECK: wami.alloca size 4 align 4
func.func @allocas_are_distinct_objects() -> (i32, i32) {
  %first = wami.alloca size 4 align 4 : i32
  %second = wami.alloca size 4 align 4 : i32
  return %first, %second : i32, i32
}

// CHECK-LABEL: func.func @unused_alloca_is_removed
// CHECK-NOT: wami.alloca
func.func @unused_alloca_is_removed() {
  %unused = wami.alloca size 4 align 4 : i32
  return
}

// CHECK-LABEL: func.func @unused_dynamic_alloca_is_kept
// CHECK: wami.dynamic_alloca
func.func @unused_dynamic_alloca_is_kept(%size: i32) {
  %unused = wami.dynamic_alloca %size align 16 : i32
  return
}

// CHECK-LABEL: func.func @dynamic_alloca_separates_stack_saves
// CHECK: wami.stack_save
// CHECK: wami.dynamic_alloca
// CHECK: wami.stack_save
func.func @dynamic_alloca_separates_stack_saves(%size: i32) -> (i32, i32, i32) {
  %before = wami.stack_save : i32
  %block = wami.dynamic_alloca %size align 16 : i32
  %after = wami.stack_save : i32
  return %before, %block, %after : i32, i32, i32
}

// CHECK-LABEL: func.func @stack_restore_separates_stack_saves
// CHECK: wami.stack_save
// CHECK: wami.stack_restore
// CHECK: wami.stack_save
func.func @stack_restore_separates_stack_saves(%sp: i32) -> (i32, i32) {
  %before = wami.stack_save : i32
  wami.stack_restore %sp
  %after = wami.stack_save : i32
  return %before, %after : i32, i32
}

// CHECK-LABEL: func.func @trap_is_kept
// CHECK: wami.trap
// CHECK-NEXT: return
func.func @trap_is_kept() {
  wami.trap
  return
}

// CHECK-LABEL: func.func @addresses_are_pure
// CHECK: %[[DATA:.*]] = wami.symbol_address @data + 4 : i32
// CHECK-NOT: wami.symbol_address
// CHECK: %[[FN:.*]] = wami.func_address @callee : i32
// CHECK-NOT: wami.func_address
// CHECK: return %[[DATA]], %[[DATA]], %[[FN]], %[[FN]]
func.func @addresses_are_pure() -> (i32, i32, i32, i32) {
  %data = wami.symbol_address @data + 4 : i32
  %same_data = wami.symbol_address @data + 4 : i32
  %unused_data = wami.symbol_address @data : i32
  %function = wami.func_address @callee : i32
  %same_function = wami.func_address @callee : i32
  return %data, %same_data, %function, %same_function : i32, i32, i32, i32
}
