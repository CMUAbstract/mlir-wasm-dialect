// RUN: wasm-opt %s --flatten-early-returns | FileCheck %s
// RUN: wasm-opt %s --flatten-early-returns --lift-cf-to-scf --canonicalize | FileCheck %s --check-prefix=LIFT

// LIFT-NOT: cf.{{.*}}br

func.func private @side_effect(i32)

// The code behind the first return moves up to it. The last two returns end the
// function and stay, so that the lift merges them.

// CHECK-LABEL: func.func @chain
// CHECK-SAME:      (%[[X:.*]]: i32, %[[A:.*]]: i1, %[[B:.*]]: i1)
// CHECK-NEXT:    scf.if %[[A]] {
// CHECK-NEXT:      func.call @side_effect(%[[X]])
// CHECK-NEXT:      wami.return %[[X]] : i32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[SUM:.*]] = arith.addi %[[X]], %[[X]] : i32
// CHECK-NEXT:    cf.cond_br %[[B]], ^[[REST:.*]](%[[SUM]] : i32), ^[[SECOND:.*]](%[[X]] : i32)
// CHECK-NEXT:  ^[[SECOND]](%[[RESULT:.*]]: i32):
// CHECK-NEXT:    return %[[RESULT]] : i32
// CHECK-NEXT:  ^[[REST]](%[[Y:.*]]: i32):
// CHECK-NEXT:    call @side_effect(%[[Y]])
// CHECK-NEXT:    return %[[Y]] : i32
// CHECK-NEXT:  }

// LIFT-LABEL: func.func @chain
// LIFT:         scf.if
// LIFT-NEXT:      func.call @side_effect
// LIFT-NEXT:      wami.return
// LIFT-NEXT:    }
func.func @chain(%x: i32, %a: i1, %b: i1) -> i32 {
  cf.cond_br %a, ^first, ^after_first
^first:
  func.call @side_effect(%x) : (i32) -> ()
  return %x : i32
^after_first:
  %sum = arith.addi %x, %x : i32
  cf.cond_br %b, ^after_second(%sum : i32), ^second(%x : i32)
^second(%result: i32):
  return %result : i32
^after_second(%y: i32):
  func.call @side_effect(%y) : (i32) -> ()
  return %y : i32
}

// CHECK-LABEL: func.func @on_false
// CHECK-SAME:      (%[[X:.*]]: i32, %[[A:.*]]: i1)
// CHECK-NEXT:    %[[TRUE:.*]] = arith.constant true
// CHECK-NEXT:    %[[NOT_A:.*]] = arith.xori %[[A]], %[[TRUE]] : i1
// CHECK-NEXT:    scf.if %[[NOT_A]] {
// CHECK-NEXT:      wami.return %[[X]] : i32
// CHECK-NEXT:    }
// CHECK-NEXT:    cf.cond_br
func.func @on_false(%x: i32, %a: i1) -> i32 {
  cf.cond_br %a, ^rest, ^early
^early:
  return %x : i32
^rest:
  cf.cond_br %a, ^more, ^end
^more:
  func.call @side_effect(%x) : (i32) -> ()
  cf.br ^end
^end:
  return %x : i32
}

// The lift builds the conditional for a path of several blocks. It only needs
// an edge to the code behind the path.

// CHECK-LABEL: func.func @path_with_branches
// CHECK-SAME:      (%[[X:.*]]: i32, %[[A:.*]]: i1, %[[B:.*]]: i1)
// CHECK-NEXT:    cf.cond_br %[[A]], ^[[EARLY:.*]], ^[[REST:.*]](%[[X]] : i32)
// CHECK-NEXT:  ^[[EARLY]]:
// CHECK-NEXT:    cf.cond_br %[[B]], ^[[CALL:.*]], ^[[LEAVE:.*]]{{$}}
// CHECK-NEXT:  ^[[CALL]]:
// CHECK-NEXT:    call @side_effect(%[[X]])
// CHECK-NEXT:    cf.br ^[[LEAVE]]
// CHECK-NEXT:  ^[[LEAVE]]:
// CHECK-NEXT:    wami.return %[[X]] : i32
// CHECK-NEXT:    cf.br ^[[REST]](%[[X]] : i32)
// CHECK-NEXT:  ^[[REST]](%[[Y:.*]]: i32):
// CHECK:         return %[[Y]] : i32

// LIFT-LABEL: func.func @path_with_branches
// LIFT:         scf.if
// LIFT-NEXT:      scf.if
// LIFT-NEXT:        func.call @side_effect
// LIFT-NEXT:      }
// LIFT-NEXT:      wami.return
// LIFT-NEXT:    }
// LIFT-NEXT:    scf.if
func.func @path_with_branches(%x: i32, %a: i1, %b: i1) -> i32 {
  cf.cond_br %a, ^early, ^rest(%x : i32)
^early:
  cf.cond_br %b, ^call, ^leave
^call:
  func.call @side_effect(%x) : (i32) -> ()
  cf.br ^leave
^leave:
  return %x : i32
^rest(%y: i32):
  cf.cond_br %b, ^more, ^end
^more:
  func.call @side_effect(%y) : (i32) -> ()
  cf.br ^end
^end:
  return %y : i32
}

// CHECK-LABEL: func.func @both_return
// CHECK-NOT:     wami.return
// CHECK:       }

// LIFT-LABEL: func.func @both_return
// LIFT-NEXT:    arith.select
func.func @both_return(%x: i32, %y: i32, %a: i1) -> i32 {
  cf.cond_br %a, ^left, ^right
^left:
  return %x : i32
^right:
  return %y : i32
}

// Only one path branches to the other. A branch back would form a loop.

// CHECK-LABEL: func.func @two_paths_with_branches
// CHECK:         cf.cond_br %{{.*}}, ^[[LEFT:.*]], ^[[RIGHT:.*]]{{$}}
// CHECK-NEXT:  ^[[LEFT]]:
// CHECK:         wami.return
// CHECK-NEXT:    cf.br ^[[RIGHT]]
// CHECK-NEXT:  ^[[RIGHT]]:
// CHECK-NOT:     wami.return
// CHECK:         {{^}}    return
func.func @two_paths_with_branches(%x: i32, %a: i1, %b: i1) -> i32 {
  cf.cond_br %a, ^left, ^right
^left:
  cf.cond_br %b, ^left_call, ^left_end
^left_call:
  func.call @side_effect(%x) : (i32) -> ()
  cf.br ^left_end
^left_end:
  return %x : i32
^right:
  %sum = arith.addi %x, %x : i32
  cf.cond_br %b, ^right_call, ^right_end
^right_call:
  func.call @side_effect(%sum) : (i32) -> ()
  cf.br ^right_end
^right_end:
  return %sum : i32
}

// The loop keeps its regular exit.

// CHECK-LABEL: func.func @search
// CHECK-SAME:      (%[[N:.*]]: i32, %[[X:.*]]: i32)
// CHECK:       ^[[HEADER:.*]](%[[I:.*]]: i32):
// CHECK:         cf.cond_br %{{.*}}, ^[[BODY:.*]], ^[[EXHAUSTED:.*]]{{$}}
// CHECK-NEXT:  ^[[BODY]]:
// CHECK:         scf.if %{{.*}} {
// CHECK-NEXT:      wami.return %[[I]] : i32
// CHECK-NEXT:    }
// CHECK:         cf.br ^[[HEADER]]
// CHECK-NEXT:  ^[[EXHAUSTED]]:
// CHECK-NEXT:    return %[[N]] : i32
func.func @search(%n: i32, %x: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  cf.br ^header(%zero : i32)
^header(%i: i32):
  %continues = arith.cmpi slt, %i, %n : i32
  cf.cond_br %continues, ^body, ^exhausted
^body:
  %square = arith.muli %i, %i : i32
  %matches = arith.cmpi eq, %square, %x : i32
  cf.cond_br %matches, ^found, ^latch
^found:
  return %i : i32
^latch:
  %next = arith.addi %i, %one : i32
  cf.br ^header(%next : i32)
^exhausted:
  return %n : i32
}

// CHECK-LABEL: func.func @only_exit_of_loop
// CHECK-NOT:     wami.return
// CHECK:       }
func.func @only_exit_of_loop(%n: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  cf.br ^header(%zero : i32)
^header(%i: i32):
  %continues = arith.cmpi slt, %i, %n : i32
  cf.cond_br %continues, ^body, ^exit
^body:
  func.call @side_effect(%i) : (i32) -> ()
  %next = arith.addi %i, %one : i32
  cf.br ^header(%next : i32)
^exit:
  return %i : i32
}

// CHECK-LABEL: func.func @switch
// CHECK:         cf.switch %[[X:.*]] : i32, [
// CHECK-NEXT:      default: ^[[REST:.*]](%[[X]] : i32),
// CHECK:           wami.return %[[X]] : i32
// CHECK-NEXT:      cf.br ^[[REST]](%[[X]] : i32)
// CHECK:           wami.return %{{.*}} : i32
// CHECK-NEXT:      cf.br ^[[REST]](%[[X]] : i32)
func.func @switch(%x: i32, %b: i1) -> i32 {
  cf.switch %x : i32, [
    default: ^rest(%x : i32),
    0: ^zero,
    1: ^one
  ]
^zero:
  return %x : i32
^one:
  %two = arith.constant 2 : i32
  return %two : i32
^rest(%y: i32):
  func.call @side_effect(%y) : (i32) -> ()
  cf.cond_br %b, ^a, ^b
^a:
  func.call @side_effect(%x) : (i32) -> ()
  cf.br ^b
^b:
  return %y : i32
}

// Every path ends at this return.

// CHECK-LABEL: func.func @common_exit
// CHECK-NOT:     wami.return
// CHECK:       }
func.func @common_exit(%x: i32, %a: i1) -> i32 {
  cf.cond_br %a, ^then, ^exit
^then:
  func.call @side_effect(%x) : (i32) -> ()
  cf.br ^exit
^exit:
  return %x : i32
}

// CHECK-LABEL: func.func @straight_line
// CHECK-SAME:      (%[[X:.*]]: i32)
// CHECK-NEXT:    call @side_effect(%[[X]])
// CHECK-NEXT:    return %[[X]] : i32
func.func @straight_line(%x: i32) -> i32 {
  cf.br ^next(%x : i32)
^next(%y: i32):
  func.call @side_effect(%y) : (i32) -> ()
  cf.br ^last
^last:
  return %y : i32
}

// CHECK-LABEL: func.func @endless_loop_after_return
// CHECK:         wami.return
// CHECK-NOT:     {{^}}    return

// LIFT-LABEL: func.func @endless_loop_after_return
// LIFT:         wami.return
// LIFT:         scf.while
func.func @endless_loop_after_return(%x: i32, %a: i1) -> i32 {
  cf.cond_br %a, ^early, ^loop
^early:
  return %x : i32
^loop:
  func.call @side_effect(%x) : (i32) -> ()
  cf.br ^loop
}
