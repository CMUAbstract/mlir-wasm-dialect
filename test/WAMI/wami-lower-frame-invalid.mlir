// RUN: not wasm-opt %s --wami-lower-frame 2>&1 | FileCheck %s

// CHECK: error: stack frame of 3000000016 bytes does not fit in the 32-bit address space
func.func @frame_exceeds_address_space() -> i32 {
  %small = wami.alloca size 4 align 4 : i32
  %huge = wami.alloca size 3000000000 align 16 : i32
  return %huge : i32
}
