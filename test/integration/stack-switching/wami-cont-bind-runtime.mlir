// REQUIRES: wizard_exec
// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm -o %t.wasm
// RUN: %run_wizard_bin --input %t.wasm --expect-i32 42 --quiet

module {
  wami.type.func @sub_ft = (i32, i32) -> i32
  wami.type.cont @sub_ct = cont @sub_ft
  wami.type.func @bound_ft = (i32) -> i32
  wami.type.cont @bound_ct = cont @bound_ft

  wasmssa.func @sub(%x: !wasmssa<local ref to i32>, %y: !wasmssa<local ref to i32>) -> i32 {
    %lhs = wasmssa.local_get %x : !wasmssa<local ref to i32>
    %rhs = wasmssa.local_get %y : !wasmssa<local ref to i32>
    %d = wasmssa.sub %lhs %rhs : i32
    wasmssa.return %d : i32
  }

  wasmssa.func exported @main() -> i32 {
    %f = wami.ref.func @sub : !wami.funcref<@sub>
    %c = wami.cont.new %f : !wami.funcref<@sub> as @sub_ct -> !wami.cont<@sub_ct>
    %lhs = wasmssa.const 50 : i32
    %b = "wami.cont.bind"(%c, %lhs) <{src_cont_type = @sub_ct, dst_cont_type = @bound_ct}> : (!wami.cont<@sub_ct>, i32) -> !wami.cont<@bound_ct>
    %rhs = wasmssa.const 8 : i32
    %r = wami.resume %b(%rhs) @bound_ct [] : (!wami.cont<@bound_ct>, i32) -> i32
    wasmssa.return %r : i32
  }
}
