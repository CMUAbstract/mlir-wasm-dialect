// REQUIRES: wasi_exec
// RUN: wasm-opt %s %core_contract_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %expect_exit 3 %run_wasi %t.wasm | FileCheck %s

// Stack frames and linear memory: the stack pointer is restored on every
// return path, a frame survives deeper recursion, variable-length arrays are
// released with stack_save/stack_restore inside a loop, alloca in a loop
// keeps growing the frame until the function returns, over-aligned slots are
// aligned, function pointers from a relocated table are called indirectly,
// bulk memory copies overlap correctly, and `stdout` is an undefined data
// symbol resolved by the linker. The program ends in exit(3) followed by
// ub.unreachable.

// CHECK:      same_frame 1
// CHECK-NEXT: recursion 1
// CHECK-NEXT: vla 330
// CHECK-NEXT: leaky_alloca 256
// CHECK-NEXT: over_aligned 7
// CHECK-NEXT: early_return 184
// CHECK-NEXT: dispatch 1062
// CHECK-NEXT: ababcdxxxxkl
// CHECK-NEXT: copy_fill 120
// CHECK-NEXT: sp_balanced 1
// CHECK-NEXT: written with fputs

wami.global private constant @fmt size 7 align 1 initializer "%s %d\0A\00"
wami.global private constant @name_same_frame size 11 align 1 initializer "same_frame\00"
wami.global private constant @name_recursion size 10 align 1 initializer "recursion\00"
wami.global private constant @name_vla size 4 align 1 initializer "vla\00"
wami.global private constant @name_leaky size 13 align 1 initializer "leaky_alloca\00"
wami.global private constant @name_aligned size 13 align 1 initializer "over_aligned\00"
wami.global private constant @name_early size 13 align 1 initializer "early_return\00"
wami.global private constant @name_table size 9 align 1 initializer "dispatch\00"
wami.global private constant @name_copy size 10 align 1 initializer "copy_fill\00"
wami.global private constant @name_balanced size 12 align 1 initializer "sp_balanced\00"
wami.global private constant @via_stdout size 20 align 1 initializer "written with fputs\0A\00"

wami.global private @stdout external
wami.global private constant @operations size 12 align 4
    initializer "\00\00\00\00\00\00\00\00\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = function, symbol = @add>,
                 #wami.relocation<offset = 4, kind = function, symbol = @subtract>,
                 #wami.relocation<offset = 8, kind = function, symbol = @weak_multiply>]
wami.global @buffer size 16 align 4 initializer "abcdefghijklmno\00"

func.func private @printf(i32, i32) -> i32
func.func private @fputs(i32, i32) -> i32
func.func private @exit(i32)

func.func private @report(%name: i32, %value: i32) {
  %args = wami.alloca size 8 align 4 : i32
  wami.store %args, %name : i32
  %four = arith.constant 4 : i32
  %slot = arith.addi %args, %four : i32
  wami.store %slot, %value : i32
  %fmt = wami.symbol_address @fmt : i32
  %r = call @printf(%fmt, %args) : (i32, i32) -> i32
  return
}

func.func private @frame_address() -> i32 {
  %x = wami.alloca size 4 align 4 : i32
  %one = arith.constant 1 : i32
  wami.store %x, %one : i32
  return %x : i32
}

func.func private @deepest_frame(%n: i32) -> i32 {
  %buffer = wami.alloca size 40 align 1 : i32
  %n8 = arith.trunci %n : i32 to i8
  wami.scalar_store %buffer, %n8 : i8
  %zero = arith.constant 0 : i32
  %done = arith.cmpi eq, %n, %zero : i32
  cf.cond_br %done, ^base, ^recurse
^base:
  return %buffer : i32
^recurse:
  %one = arith.constant 1 : i32
  %next = arith.subi %n, %one : i32
  %deeper = call @deepest_frame(%next) : (i32) -> i32
  %stored = wami.scalar_load %buffer : i8
  %stored32 = arith.extui %stored : i8 to i32
  %intact = arith.cmpi eq, %stored32, %n : i32
  cf.cond_br %intact, ^ok, ^corrupted
^ok:
  return %deeper : i32
^corrupted:
  wami.trap
  ub.unreachable
}

func.func private @vla_sum(%n: i32) -> i32 {
  %total = wami.alloca size 4 align 4 : i32
  %i = wami.alloca size 4 align 4 : i32
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  wami.store %total, %zero : i32
  wami.store %i, %one : i32
  cf.br ^cond
^cond:
  %0 = wami.load %i : i32
  %more = arith.cmpi sle, %0, %n : i32
  cf.cond_br %more, ^body, ^end
^body:
  %saved = wami.stack_save : i32
  %1 = wami.load %i : i32
  %two = arith.constant 2 : i32
  %bytes = arith.shli %1, %two : i32
  %vla = wami.dynamic_alloca %bytes align 4 : i32
  cf.br ^fill(%zero : i32)
^fill(%j: i32):
  %2 = wami.load %i : i32
  %in_range = arith.cmpi slt, %j, %2 : i32
  cf.cond_br %in_range, ^fill_body, ^filled
^fill_body:
  %offset = arith.shli %j, %two : i32
  %element = arith.addi %vla, %offset : i32
  %value = arith.muli %j, %2 : i32
  wami.store %element, %value : i32
  %j_next = arith.addi %j, %one : i32
  cf.br ^fill(%j_next : i32)
^filled:
  %last_index = arith.subi %2, %one : i32
  %last_offset = arith.shli %last_index, %two : i32
  %last = arith.addi %vla, %last_offset : i32
  %last_value = wami.load %last : i32
  %3 = wami.load %total : i32
  %4 = arith.addi %3, %last_value : i32
  wami.store %total, %4 : i32
  wami.stack_restore %saved
  %5 = arith.addi %2, %one : i32
  wami.store %i, %5 : i32
  cf.br ^cond
^end:
  %after = wami.stack_save : i32
  %result = wami.load %total : i32
  return %result : i32
}

func.func private @leaky_alloca(%n: i32) -> i32 {
  %first = wami.alloca size 4 align 4 : i32
  %zero = arith.constant 0 : i32
  wami.store %first, %zero : i32
  cf.br ^cond(%zero, %zero : i32, i32)
^cond(%i: i32, %previous: i32):
  %more = arith.cmpi slt, %i, %n : i32
  cf.cond_br %more, ^body, ^end
^body:
  %sixty_four = arith.constant 64 : i32
  %block = wami.dynamic_alloca %sixty_four align 16 : i32
  wami.store %block, %i : i32
  %is_first = arith.cmpi eq, %i, %zero : i32
  cf.cond_br %is_first, ^remember, ^step
^remember:
  wami.store %first, %block : i32
  cf.br ^step
^step:
  %one = arith.constant 1 : i32
  %next = arith.addi %i, %one : i32
  cf.br ^cond(%next, %block : i32, i32)
^end:
  %first_block = wami.load %first : i32
  %distance = arith.subi %first_block, %previous : i32
  return %distance : i32
}

func.func private @over_aligned() -> i32 {
  %small = wami.alloca size 1 align 1 : i32
  %aligned = wami.alloca size 64 align 64 : i32
  %seven = arith.constant 7 : i8
  wami.scalar_store %small, %seven : i8
  %mask = arith.constant 63 : i32
  %low_bits = arith.andi %aligned, %mask : i32
  %byte = wami.scalar_load %small : i8
  %byte32 = arith.extui %byte : i8 to i32
  %result = arith.addi %low_bits, %byte32 : i32
  return %result : i32
}

func.func private @early_return(%x: i32) -> i32 {
  %slot = wami.alloca size 128 align 16 : i32
  wami.store %slot, %x : i32
  %zero = arith.constant 0 : i32
  %negative = arith.cmpi slt, %x, %zero : i32
  cf.cond_br %negative, ^return_negative, ^check_small
^return_negative:
  %minus_one = arith.constant -1 : i32
  return %minus_one : i32
^check_small:
  %ten = arith.constant 10 : i32
  %small = arith.cmpi slt, %x, %ten : i32
  cf.cond_br %small, ^return_small, ^loop(%zero : i32)
^return_small:
  %stored = wami.load %slot : i32
  return %stored : i32
^loop(%i: i32):
  %hundred = arith.constant 100 : i32
  %found = arith.cmpi eq, %i, %x : i32
  cf.cond_br %found, ^return_from_loop, ^continue
^return_from_loop:
  %doubled = arith.addi %i, %i : i32
  return %doubled : i32
^continue:
  %one = arith.constant 1 : i32
  %next = arith.addi %i, %one : i32
  %more = arith.cmpi slt, %next, %hundred : i32
  cf.cond_br %more, ^loop(%next : i32), ^exhausted
^exhausted:
  return %hundred : i32
}

func.func private @add(%a: i32, %b: i32) -> i32 {
  %r = arith.addi %a, %b : i32
  return %r : i32
}

func.func @subtract(%a: i32, %b: i32) -> i32 {
  %r = arith.subi %a, %b : i32
  return %r : i32
}

func.func @weak_multiply(%a: i32, %b: i32) -> i32 attributes {wasm.binding = "weak"} {
  %r = arith.muli %a, %b : i32
  return %r : i32
}

func.func private @dispatch(%a: i32, %b: i32) -> i32 {
  %table = wami.symbol_address @operations : i32
  %zero = arith.constant 0 : i32
  cf.br ^cond(%zero, %zero : i32, i32)
^cond(%i: i32, %acc: i32):
  %three = arith.constant 3 : i32
  %more = arith.cmpi slt, %i, %three : i32
  cf.cond_br %more, ^body, ^end
^body:
  %two = arith.constant 2 : i32
  %offset = arith.shli %i, %two : i32
  %entry = arith.addi %table, %offset : i32
  %callee = wami.load %entry : i32
  %result = wami.call_indirect %callee(%a, %b) : (i32, i32) -> i32
  %ten = arith.constant 10 : i32
  %scaled = arith.muli %acc, %ten : i32
  %next_acc = arith.addi %scaled, %result : i32
  %one = arith.constant 1 : i32
  %next = arith.addi %i, %one : i32
  cf.br ^cond(%next, %next_acc : i32, i32)
^end:
  %direct = wami.func_address @add : i32
  %same = arith.cmpi eq, %direct, %direct : i32
  %first = wami.load %table : i32
  %is_add = arith.cmpi eq, %first, %direct : i32
  %bonus = arith.extui %is_add : i1 to i32
  %total = arith.addi %acc, %bonus : i32
  return %total : i32
}

func.func private @copy_fill() -> i32 {
  %local = wami.alloca size 16 align 1 : i32
  %global = wami.symbol_address @buffer : i32
  %sixteen = arith.constant 16 : i32
  wami.memory_copy %local, %global, %sixteen
  %four = arith.constant 4 : i32
  %x = arith.constant 120 : i32
  %middle = arith.addi %local, %four : i32
  wami.memory_fill %middle, %x, %four
  %two = arith.constant 2 : i32
  %overlap = arith.addi %local, %two : i32
  %eight = arith.constant 8 : i32
  wami.memory_copy %overlap, %local, %eight
  %stdout_address = wami.symbol_address @stdout : i32
  %stream = wami.load %stdout_address : i32
  %twelve = arith.constant 12 : i32
  %newline_at = arith.addi %local, %twelve : i32
  %newline = arith.constant 10 : i16
  wami.scalar_store %newline_at, %newline : i16
  %r = call @fputs(%local, %stream) : (i32, i32) -> i32
  %nine = arith.constant 9 : i32
  %probe = arith.addi %local, %nine : i32
  %character = wami.scalar_load %probe : i8
  %character32 = arith.extui %character : i8 to i32
  return %character32 : i32
}

func.func @__main_void() -> i32 {
  %sp_at_entry = wami.stack_save : i32
  %first = call @frame_address() : () -> i32
  %second = call @frame_address() : () -> i32
  %same = arith.cmpi eq, %first, %second : i32
  %same32 = arith.extui %same : i1 to i32
  %n0 = wami.symbol_address @name_same_frame : i32
  call @report(%n0, %same32) : (i32, i32) -> ()

  %hundred = arith.constant 100 : i32
  %deepest = call @deepest_frame(%hundred) : (i32) -> i32
  %probe = call @frame_address() : () -> i32
  %unchanged = arith.cmpi eq, %probe, %first : i32
  %below = arith.cmpi ult, %deepest, %first : i32
  %both = arith.andi %unchanged, %below : i1
  %both32 = arith.extui %both : i1 to i32
  %n1 = wami.symbol_address @name_recursion : i32
  call @report(%n1, %both32) : (i32, i32) -> ()

  %ten = arith.constant 10 : i32
  %vla = call @vla_sum(%ten) : (i32) -> i32
  %n2 = wami.symbol_address @name_vla : i32
  call @report(%n2, %vla) : (i32, i32) -> ()

  %five = arith.constant 5 : i32
  %leaky = call @leaky_alloca(%five) : (i32) -> i32
  %n3 = wami.symbol_address @name_leaky : i32
  call @report(%n3, %leaky) : (i32, i32) -> ()

  %aligned = call @over_aligned() : () -> i32
  %n4 = wami.symbol_address @name_aligned : i32
  call @report(%n4, %aligned) : (i32, i32) -> ()

  %minus_five = arith.constant -5 : i32
  %e0 = call @early_return(%minus_five) : (i32) -> i32
  %e1 = call @early_return(%five) : (i32) -> i32
  %forty = arith.constant 40 : i32
  %e2 = call @early_return(%forty) : (i32) -> i32
  %thousand = arith.constant 1000 : i32
  %e3 = call @early_return(%thousand) : (i32) -> i32
  %s0 = arith.addi %e0, %e1 : i32
  %s1 = arith.addi %s0, %e2 : i32
  %s2 = arith.addi %s1, %e3 : i32
  %n5 = wami.symbol_address @name_early : i32
  call @report(%n5, %s2) : (i32, i32) -> ()

  %seven = arith.constant 7 : i32
  %three = arith.constant 3 : i32
  %dispatched = call @dispatch(%seven, %three) : (i32, i32) -> i32
  %n6 = wami.symbol_address @name_table : i32
  call @report(%n6, %dispatched) : (i32, i32) -> ()

  %copied = call @copy_fill() : () -> i32
  %n7 = wami.symbol_address @name_copy : i32
  call @report(%n7, %copied) : (i32, i32) -> ()

  %final_probe = call @frame_address() : () -> i32
  %sp_now = wami.stack_save : i32
  %sp_same = arith.cmpi eq, %sp_now, %sp_at_entry : i32
  %frame_same = arith.cmpi eq, %final_probe, %first : i32
  %balanced = arith.andi %sp_same, %frame_same : i1
  %balanced32 = arith.extui %balanced : i1 to i32
  %n8 = wami.symbol_address @name_balanced : i32
  call @report(%n8, %balanced32) : (i32, i32) -> ()

  %string = wami.symbol_address @via_stdout : i32
  %stdout_address = wami.symbol_address @stdout : i32
  %stream = wami.load %stdout_address : i32
  %r = call @fputs(%string, %stream) : (i32, i32) -> i32
  call @exit(%three) : (i32) -> ()
  ub.unreachable
}
