// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// CHECK: wasmstack.func @used : () -> () local retain {
// CHECK: wasmstack.data_object @counter size = 4 align = 4
// CHECK-NEXT: wasmstack.alias @counter_alias = @counter weak
// CHECK-NEXT: wasmstack.alias @static_alias = @counter local
// CHECK-NEXT: wasmstack.alias @used_alias = @used{{$}}

module {
  wami.global @counter size 4 align 4
  wami.global weak @counter_alias alias @counter
  wami.global private @static_alias alias @counter
  wami.func_alias @used_alias alias @used : () -> ()

  wasmssa.func @used() attributes {wasm.binding = "local", wasm.retain} {
    wasmssa.return
  }
}
