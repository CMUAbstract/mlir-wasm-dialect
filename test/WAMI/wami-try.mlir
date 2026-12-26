// RUN: wasm-opt %s | wasm-opt | FileCheck %s
// RUN: wasm-opt %s --wami-convert-all --reconcile-unrealized-casts --convert-to-wasmstack --verify-wasmstack | FileCheck %s --check-prefix=STACK

// CHECK: wami.tag @failure : (i32, f64) -> ()
wami.tag @failure : (i32, f64) -> ()
// CHECK: wami.tag @__c_longjmp external : (i32) -> ()
wami.tag @__c_longjmp external : (i32) -> ()

func.func private @work(i32) -> f64

// The import precedes the definition whatever the order in the source.
// STACK: wasmstack.import_tag "__c_longjmp" from "env" as @__c_longjmp : (i32) -> ()
// STACK: wasmstack.tag @failure : (i32, f64) -> ()

// CHECK-LABEL: func.func @results
// CHECK: wami.try -> f64, i32 {
// CHECK:   wami.try.yield %{{.*}}, %{{.*}} : f64, i32
// CHECK: } catch @failure {
// CHECK: ^{{.*}}(%[[CODE:.*]]: i32, %[[DETAIL:.*]]: f64):
// CHECK:   wami.try.yield %[[DETAIL]], %[[CODE]] : f64, i32

// STACK-LABEL: wasmstack.func @results
// STACK:       wasmstack.try @[[TRY:.*]] : -> [f64, i32] {
// STACK-NEXT:    wasmstack.local.get 0 : i32
// STACK-NEXT:    wasmstack.call @work : (i32) -> f64
// STACK:         wasmstack.local.get [[RESULT:.*]] : f64
// STACK-NEXT:    wasmstack.local.get [[ZERO:.*]] : i32
// STACK-NEXT:  } catch @failure {
// STACK-NEXT:    wasmstack.local.set [[DETAIL:.*]] : f64
// STACK-NEXT:    wasmstack.local.set [[CODE:.*]] : i32
// STACK-NEXT:    wasmstack.local.get [[DETAIL]] : f64
// STACK-NEXT:    wasmstack.local.get [[CODE]] : i32
// STACK-NEXT:  }
// STACK-NEXT:  wasmstack.local.set
// STACK-NEXT:  wasmstack.local.set
func.func @results(%x: i32) -> f64 {
  %value, %code = wami.try -> f64, i32 {
    %result = func.call @work(%x) : (i32) -> f64
    %zero = arith.constant 0 : i32
    wami.try.yield %result, %zero : f64, i32
  } catch @failure {
  ^bb0(%code: i32, %detail: f64):
    wami.try.yield %detail, %code : f64, i32
  }
  %converted = arith.sitofp %code : i32 to f64
  %sum = arith.addf %value, %converted : f64
  return %sum : f64
}

// CHECK-LABEL: func.func @no_results
// CHECK: wami.try {
// CHECK:   wami.try.yield
// CHECK: } catch @__c_longjmp {

// STACK-LABEL: wasmstack.func @no_results
// STACK:       wasmstack.try @{{.*}} : -> [] {
// STACK:         wasmstack.if
// STACK:       } catch @__c_longjmp {
// STACK-NEXT:    wasmstack.local.set
// STACK-NEXT:  }
func.func @no_results(%x: i32, %condition: i1) {
  wami.try {
    scf.if %condition {
      %ignored = func.call @work(%x) : (i32) -> f64
    }
    wami.try.yield
  } catch @__c_longjmp {
  ^bb0(%thrown: i32):
    wami.try.yield
  }
  return
}
