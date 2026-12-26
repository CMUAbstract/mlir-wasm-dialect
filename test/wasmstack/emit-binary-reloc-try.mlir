// REQUIRES: wabt
// RUN: wasm-emit %s --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-objdump -x -r %t.o | FileCheck %s
// RUN: wasm-objdump -d %t.o | FileCheck %s --check-prefix=CODE

// Imported tags precede defined ones in the index space, and both are symbols
// so that the linker can renumber the uses. Only exported tags are visible to
// other objects.

// CHECK-LABEL: Import[
// CHECK:         - tag[0] sig={{[0-9]+}} <{{.*}}__c_longjmp> <- env.__c_longjmp
// CHECK-LABEL: Tag[2]:
// CHECK:         - tag[1]{{.*}}sig=
// CHECK:         - tag[2]{{.*}}sig=
// CHECK-LABEL: symbol table [count=4]
// CHECK:         E <{{.*}}__c_longjmp> tag=0 [ undefined binding=global vis=default ]
// CHECK-NEXT:    E <own> tag=1 [ binding=local vis=default ]
// CHECK-NEXT:    E <shared> tag=2 [ exported binding=global vis=default ]
// CHECK-LABEL: name: "reloc.CODE"
// CHECK:         R_WASM_TAG_INDEX_LEB {{.*}} symbol=2
// CHECK-NEXT:    R_WASM_TAG_INDEX_LEB {{.*}} symbol=1
// CHECK:         {{\[\+\]}} exception-handling

// CODE:      try i32
// CODE-NEXT:   try
// CODE-NEXT:   catch 1
// CODE-NEXT:   end
// CODE-NEXT:   i32.const 7
// CODE-NEXT:   br 0
// CODE-NEXT: catch 0
// CODE-NEXT: end

wasmstack.module {
  wasmstack.tag @own : () -> ()
  wasmstack.tag @shared : () -> () export "shared"
  wasmstack.import_tag "__c_longjmp" from "env" as @__c_longjmp : (i32) -> ()
  wasmstack.func @nested : () -> i32 {
    wasmstack.try @outer : -> [i32] {
      wasmstack.try @inner : -> [] {
      } catch @own {
      }
      wasmstack.i32.const 7
      wasmstack.br @outer
    } catch @__c_longjmp {
    }
    wasmstack.return
  }
}
