// REQUIRES: wasi_exec
// RUN: wasm-opt %s %core_contract_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %expect_exit 0 %run_wasi %t.wasm

// Switches with many cases select the right one next to and between their case
// values. The exit status is the number of wrong selections.

func.func private @consecutive(%x: i32) -> i32 {
  cf.switch %x : i32, [
    default: ^default,
    5: ^case0,
    6: ^case1,
    7: ^case2,
    8: ^case3,
    9: ^case4,
    10: ^case5,
    11: ^case6,
    12: ^case7,
    13: ^case8,
    14: ^case9
  ]
^case0:
  %c0 = arith.constant 1 : i32
  return %c0 : i32
^case1:
  %c1 = arith.constant 2 : i32
  return %c1 : i32
^case2:
  %c2 = arith.constant 3 : i32
  return %c2 : i32
^case3:
  %c3 = arith.constant 4 : i32
  return %c3 : i32
^case4:
  %c4 = arith.constant 5 : i32
  return %c4 : i32
^case5:
  %c5 = arith.constant 6 : i32
  return %c5 : i32
^case6:
  %c6 = arith.constant 7 : i32
  return %c6 : i32
^case7:
  %c7 = arith.constant 8 : i32
  return %c7 : i32
^case8:
  %c8 = arith.constant 9 : i32
  return %c8 : i32
^case9:
  %c9 = arith.constant 10 : i32
  return %c9 : i32
^default:
  %default = arith.constant 40 : i32
  return %default : i32
}

func.func private @sparse(%x: i32) -> i32 {
  cf.switch %x : i32, [
    default: ^default,
    -2147483648: ^case0,
    -1: ^case1,
    0: ^case2,
    1: ^case3,
    100: ^case4,
    101: ^case5,
    1000: ^case6,
    4097: ^case7,
    2147483647: ^case8,
    -7: ^case9
  ]
^case0:
  %c0 = arith.constant 1 : i32
  return %c0 : i32
^case1:
  %c1 = arith.constant 2 : i32
  return %c1 : i32
^case2:
  %c2 = arith.constant 3 : i32
  return %c2 : i32
^case3:
  %c3 = arith.constant 4 : i32
  return %c3 : i32
^case4:
  %c4 = arith.constant 5 : i32
  return %c4 : i32
^case5:
  %c5 = arith.constant 6 : i32
  return %c5 : i32
^case6:
  %c6 = arith.constant 7 : i32
  return %c6 : i32
^case7:
  %c7 = arith.constant 8 : i32
  return %c7 : i32
^case8:
  %c8 = arith.constant 9 : i32
  return %c8 : i32
^case9:
  %c9 = arith.constant 10 : i32
  return %c9 : i32
^default:
  %default = arith.constant 50 : i32
  return %default : i32
}

func.func private @sparse_wide(%x: i64) -> i32 {
  cf.switch %x : i64, [
    default: ^default,
    4294967296: ^case0,
    -1: ^case1,
    0: ^case2,
    4294967295: ^case3,
    7: ^case4,
    9: ^case5,
    11: ^case6,
    -9223372036854775808: ^case7,
    13: ^case8,
    15: ^case9
  ]
^case0:
  %c0 = arith.constant 1 : i32
  return %c0 : i32
^case1:
  %c1 = arith.constant 2 : i32
  return %c1 : i32
^case2:
  %c2 = arith.constant 3 : i32
  return %c2 : i32
^case3:
  %c3 = arith.constant 4 : i32
  return %c3 : i32
^case4:
  %c4 = arith.constant 5 : i32
  return %c4 : i32
^case5:
  %c5 = arith.constant 6 : i32
  return %c5 : i32
^case6:
  %c6 = arith.constant 7 : i32
  return %c6 : i32
^case7:
  %c7 = arith.constant 8 : i32
  return %c7 : i32
^case8:
  %c8 = arith.constant 9 : i32
  return %c8 : i32
^case9:
  %c9 = arith.constant 10 : i32
  return %c9 : i32
^default:
  %default = arith.constant 60 : i32
  return %default : i32
}

func.func @__main_void() -> i32 {
  %wrong0 = arith.constant 0 : i32
  %x0 = arith.constant 3 : i32
  %selected0 = func.call @consecutive(%x0) : (i32) -> i32
  %expected0 = arith.constant 40 : i32
  %differs0 = arith.cmpi ne, %selected0, %expected0 : i32
  %error0 = arith.extui %differs0 : i1 to i32
  %wrong1 = arith.addi %wrong0, %error0 : i32
  %x1 = arith.constant 4 : i32
  %selected1 = func.call @consecutive(%x1) : (i32) -> i32
  %expected1 = arith.constant 40 : i32
  %differs1 = arith.cmpi ne, %selected1, %expected1 : i32
  %error1 = arith.extui %differs1 : i1 to i32
  %wrong2 = arith.addi %wrong1, %error1 : i32
  %x2 = arith.constant 5 : i32
  %selected2 = func.call @consecutive(%x2) : (i32) -> i32
  %expected2 = arith.constant 1 : i32
  %differs2 = arith.cmpi ne, %selected2, %expected2 : i32
  %error2 = arith.extui %differs2 : i1 to i32
  %wrong3 = arith.addi %wrong2, %error2 : i32
  %x3 = arith.constant 6 : i32
  %selected3 = func.call @consecutive(%x3) : (i32) -> i32
  %expected3 = arith.constant 2 : i32
  %differs3 = arith.cmpi ne, %selected3, %expected3 : i32
  %error3 = arith.extui %differs3 : i1 to i32
  %wrong4 = arith.addi %wrong3, %error3 : i32
  %x4 = arith.constant 7 : i32
  %selected4 = func.call @consecutive(%x4) : (i32) -> i32
  %expected4 = arith.constant 3 : i32
  %differs4 = arith.cmpi ne, %selected4, %expected4 : i32
  %error4 = arith.extui %differs4 : i1 to i32
  %wrong5 = arith.addi %wrong4, %error4 : i32
  %x5 = arith.constant 8 : i32
  %selected5 = func.call @consecutive(%x5) : (i32) -> i32
  %expected5 = arith.constant 4 : i32
  %differs5 = arith.cmpi ne, %selected5, %expected5 : i32
  %error5 = arith.extui %differs5 : i1 to i32
  %wrong6 = arith.addi %wrong5, %error5 : i32
  %x6 = arith.constant 9 : i32
  %selected6 = func.call @consecutive(%x6) : (i32) -> i32
  %expected6 = arith.constant 5 : i32
  %differs6 = arith.cmpi ne, %selected6, %expected6 : i32
  %error6 = arith.extui %differs6 : i1 to i32
  %wrong7 = arith.addi %wrong6, %error6 : i32
  %x7 = arith.constant 10 : i32
  %selected7 = func.call @consecutive(%x7) : (i32) -> i32
  %expected7 = arith.constant 6 : i32
  %differs7 = arith.cmpi ne, %selected7, %expected7 : i32
  %error7 = arith.extui %differs7 : i1 to i32
  %wrong8 = arith.addi %wrong7, %error7 : i32
  %x8 = arith.constant 11 : i32
  %selected8 = func.call @consecutive(%x8) : (i32) -> i32
  %expected8 = arith.constant 7 : i32
  %differs8 = arith.cmpi ne, %selected8, %expected8 : i32
  %error8 = arith.extui %differs8 : i1 to i32
  %wrong9 = arith.addi %wrong8, %error8 : i32
  %x9 = arith.constant 12 : i32
  %selected9 = func.call @consecutive(%x9) : (i32) -> i32
  %expected9 = arith.constant 8 : i32
  %differs9 = arith.cmpi ne, %selected9, %expected9 : i32
  %error9 = arith.extui %differs9 : i1 to i32
  %wrong10 = arith.addi %wrong9, %error9 : i32
  %x10 = arith.constant 13 : i32
  %selected10 = func.call @consecutive(%x10) : (i32) -> i32
  %expected10 = arith.constant 9 : i32
  %differs10 = arith.cmpi ne, %selected10, %expected10 : i32
  %error10 = arith.extui %differs10 : i1 to i32
  %wrong11 = arith.addi %wrong10, %error10 : i32
  %x11 = arith.constant 14 : i32
  %selected11 = func.call @consecutive(%x11) : (i32) -> i32
  %expected11 = arith.constant 10 : i32
  %differs11 = arith.cmpi ne, %selected11, %expected11 : i32
  %error11 = arith.extui %differs11 : i1 to i32
  %wrong12 = arith.addi %wrong11, %error11 : i32
  %x12 = arith.constant 15 : i32
  %selected12 = func.call @consecutive(%x12) : (i32) -> i32
  %expected12 = arith.constant 40 : i32
  %differs12 = arith.cmpi ne, %selected12, %expected12 : i32
  %error12 = arith.extui %differs12 : i1 to i32
  %wrong13 = arith.addi %wrong12, %error12 : i32
  %x13 = arith.constant 16 : i32
  %selected13 = func.call @consecutive(%x13) : (i32) -> i32
  %expected13 = arith.constant 40 : i32
  %differs13 = arith.cmpi ne, %selected13, %expected13 : i32
  %error13 = arith.extui %differs13 : i1 to i32
  %wrong14 = arith.addi %wrong13, %error13 : i32
  %x14 = arith.constant -1 : i32
  %selected14 = func.call @consecutive(%x14) : (i32) -> i32
  %expected14 = arith.constant 40 : i32
  %differs14 = arith.cmpi ne, %selected14, %expected14 : i32
  %error14 = arith.extui %differs14 : i1 to i32
  %wrong15 = arith.addi %wrong14, %error14 : i32
  %x15 = arith.constant -2147483648 : i32
  %selected15 = func.call @consecutive(%x15) : (i32) -> i32
  %expected15 = arith.constant 40 : i32
  %differs15 = arith.cmpi ne, %selected15, %expected15 : i32
  %error15 = arith.extui %differs15 : i1 to i32
  %wrong16 = arith.addi %wrong15, %error15 : i32
  %x16 = arith.constant -2147483648 : i32
  %selected16 = func.call @sparse(%x16) : (i32) -> i32
  %expected16 = arith.constant 1 : i32
  %differs16 = arith.cmpi ne, %selected16, %expected16 : i32
  %error16 = arith.extui %differs16 : i1 to i32
  %wrong17 = arith.addi %wrong16, %error16 : i32
  %x17 = arith.constant -2147483647 : i32
  %selected17 = func.call @sparse(%x17) : (i32) -> i32
  %expected17 = arith.constant 50 : i32
  %differs17 = arith.cmpi ne, %selected17, %expected17 : i32
  %error17 = arith.extui %differs17 : i1 to i32
  %wrong18 = arith.addi %wrong17, %error17 : i32
  %x18 = arith.constant -2 : i32
  %selected18 = func.call @sparse(%x18) : (i32) -> i32
  %expected18 = arith.constant 50 : i32
  %differs18 = arith.cmpi ne, %selected18, %expected18 : i32
  %error18 = arith.extui %differs18 : i1 to i32
  %wrong19 = arith.addi %wrong18, %error18 : i32
  %x19 = arith.constant -1 : i32
  %selected19 = func.call @sparse(%x19) : (i32) -> i32
  %expected19 = arith.constant 2 : i32
  %differs19 = arith.cmpi ne, %selected19, %expected19 : i32
  %error19 = arith.extui %differs19 : i1 to i32
  %wrong20 = arith.addi %wrong19, %error19 : i32
  %x20 = arith.constant 0 : i32
  %selected20 = func.call @sparse(%x20) : (i32) -> i32
  %expected20 = arith.constant 3 : i32
  %differs20 = arith.cmpi ne, %selected20, %expected20 : i32
  %error20 = arith.extui %differs20 : i1 to i32
  %wrong21 = arith.addi %wrong20, %error20 : i32
  %x21 = arith.constant -1 : i32
  %selected21 = func.call @sparse(%x21) : (i32) -> i32
  %expected21 = arith.constant 2 : i32
  %differs21 = arith.cmpi ne, %selected21, %expected21 : i32
  %error21 = arith.extui %differs21 : i1 to i32
  %wrong22 = arith.addi %wrong21, %error21 : i32
  %x22 = arith.constant 0 : i32
  %selected22 = func.call @sparse(%x22) : (i32) -> i32
  %expected22 = arith.constant 3 : i32
  %differs22 = arith.cmpi ne, %selected22, %expected22 : i32
  %error22 = arith.extui %differs22 : i1 to i32
  %wrong23 = arith.addi %wrong22, %error22 : i32
  %x23 = arith.constant 1 : i32
  %selected23 = func.call @sparse(%x23) : (i32) -> i32
  %expected23 = arith.constant 4 : i32
  %differs23 = arith.cmpi ne, %selected23, %expected23 : i32
  %error23 = arith.extui %differs23 : i1 to i32
  %wrong24 = arith.addi %wrong23, %error23 : i32
  %x24 = arith.constant 0 : i32
  %selected24 = func.call @sparse(%x24) : (i32) -> i32
  %expected24 = arith.constant 3 : i32
  %differs24 = arith.cmpi ne, %selected24, %expected24 : i32
  %error24 = arith.extui %differs24 : i1 to i32
  %wrong25 = arith.addi %wrong24, %error24 : i32
  %x25 = arith.constant 1 : i32
  %selected25 = func.call @sparse(%x25) : (i32) -> i32
  %expected25 = arith.constant 4 : i32
  %differs25 = arith.cmpi ne, %selected25, %expected25 : i32
  %error25 = arith.extui %differs25 : i1 to i32
  %wrong26 = arith.addi %wrong25, %error25 : i32
  %x26 = arith.constant 2 : i32
  %selected26 = func.call @sparse(%x26) : (i32) -> i32
  %expected26 = arith.constant 50 : i32
  %differs26 = arith.cmpi ne, %selected26, %expected26 : i32
  %error26 = arith.extui %differs26 : i1 to i32
  %wrong27 = arith.addi %wrong26, %error26 : i32
  %x27 = arith.constant 99 : i32
  %selected27 = func.call @sparse(%x27) : (i32) -> i32
  %expected27 = arith.constant 50 : i32
  %differs27 = arith.cmpi ne, %selected27, %expected27 : i32
  %error27 = arith.extui %differs27 : i1 to i32
  %wrong28 = arith.addi %wrong27, %error27 : i32
  %x28 = arith.constant 100 : i32
  %selected28 = func.call @sparse(%x28) : (i32) -> i32
  %expected28 = arith.constant 5 : i32
  %differs28 = arith.cmpi ne, %selected28, %expected28 : i32
  %error28 = arith.extui %differs28 : i1 to i32
  %wrong29 = arith.addi %wrong28, %error28 : i32
  %x29 = arith.constant 101 : i32
  %selected29 = func.call @sparse(%x29) : (i32) -> i32
  %expected29 = arith.constant 6 : i32
  %differs29 = arith.cmpi ne, %selected29, %expected29 : i32
  %error29 = arith.extui %differs29 : i1 to i32
  %wrong30 = arith.addi %wrong29, %error29 : i32
  %x30 = arith.constant 100 : i32
  %selected30 = func.call @sparse(%x30) : (i32) -> i32
  %expected30 = arith.constant 5 : i32
  %differs30 = arith.cmpi ne, %selected30, %expected30 : i32
  %error30 = arith.extui %differs30 : i1 to i32
  %wrong31 = arith.addi %wrong30, %error30 : i32
  %x31 = arith.constant 101 : i32
  %selected31 = func.call @sparse(%x31) : (i32) -> i32
  %expected31 = arith.constant 6 : i32
  %differs31 = arith.cmpi ne, %selected31, %expected31 : i32
  %error31 = arith.extui %differs31 : i1 to i32
  %wrong32 = arith.addi %wrong31, %error31 : i32
  %x32 = arith.constant 102 : i32
  %selected32 = func.call @sparse(%x32) : (i32) -> i32
  %expected32 = arith.constant 50 : i32
  %differs32 = arith.cmpi ne, %selected32, %expected32 : i32
  %error32 = arith.extui %differs32 : i1 to i32
  %wrong33 = arith.addi %wrong32, %error32 : i32
  %x33 = arith.constant 999 : i32
  %selected33 = func.call @sparse(%x33) : (i32) -> i32
  %expected33 = arith.constant 50 : i32
  %differs33 = arith.cmpi ne, %selected33, %expected33 : i32
  %error33 = arith.extui %differs33 : i1 to i32
  %wrong34 = arith.addi %wrong33, %error33 : i32
  %x34 = arith.constant 1000 : i32
  %selected34 = func.call @sparse(%x34) : (i32) -> i32
  %expected34 = arith.constant 7 : i32
  %differs34 = arith.cmpi ne, %selected34, %expected34 : i32
  %error34 = arith.extui %differs34 : i1 to i32
  %wrong35 = arith.addi %wrong34, %error34 : i32
  %x35 = arith.constant 1001 : i32
  %selected35 = func.call @sparse(%x35) : (i32) -> i32
  %expected35 = arith.constant 50 : i32
  %differs35 = arith.cmpi ne, %selected35, %expected35 : i32
  %error35 = arith.extui %differs35 : i1 to i32
  %wrong36 = arith.addi %wrong35, %error35 : i32
  %x36 = arith.constant 4096 : i32
  %selected36 = func.call @sparse(%x36) : (i32) -> i32
  %expected36 = arith.constant 50 : i32
  %differs36 = arith.cmpi ne, %selected36, %expected36 : i32
  %error36 = arith.extui %differs36 : i1 to i32
  %wrong37 = arith.addi %wrong36, %error36 : i32
  %x37 = arith.constant 4097 : i32
  %selected37 = func.call @sparse(%x37) : (i32) -> i32
  %expected37 = arith.constant 8 : i32
  %differs37 = arith.cmpi ne, %selected37, %expected37 : i32
  %error37 = arith.extui %differs37 : i1 to i32
  %wrong38 = arith.addi %wrong37, %error37 : i32
  %x38 = arith.constant 4098 : i32
  %selected38 = func.call @sparse(%x38) : (i32) -> i32
  %expected38 = arith.constant 50 : i32
  %differs38 = arith.cmpi ne, %selected38, %expected38 : i32
  %error38 = arith.extui %differs38 : i1 to i32
  %wrong39 = arith.addi %wrong38, %error38 : i32
  %x39 = arith.constant 2147483646 : i32
  %selected39 = func.call @sparse(%x39) : (i32) -> i32
  %expected39 = arith.constant 50 : i32
  %differs39 = arith.cmpi ne, %selected39, %expected39 : i32
  %error39 = arith.extui %differs39 : i1 to i32
  %wrong40 = arith.addi %wrong39, %error39 : i32
  %x40 = arith.constant 2147483647 : i32
  %selected40 = func.call @sparse(%x40) : (i32) -> i32
  %expected40 = arith.constant 9 : i32
  %differs40 = arith.cmpi ne, %selected40, %expected40 : i32
  %error40 = arith.extui %differs40 : i1 to i32
  %wrong41 = arith.addi %wrong40, %error40 : i32
  %x41 = arith.constant -8 : i32
  %selected41 = func.call @sparse(%x41) : (i32) -> i32
  %expected41 = arith.constant 50 : i32
  %differs41 = arith.cmpi ne, %selected41, %expected41 : i32
  %error41 = arith.extui %differs41 : i1 to i32
  %wrong42 = arith.addi %wrong41, %error41 : i32
  %x42 = arith.constant -7 : i32
  %selected42 = func.call @sparse(%x42) : (i32) -> i32
  %expected42 = arith.constant 10 : i32
  %differs42 = arith.cmpi ne, %selected42, %expected42 : i32
  %error42 = arith.extui %differs42 : i1 to i32
  %wrong43 = arith.addi %wrong42, %error42 : i32
  %x43 = arith.constant -6 : i32
  %selected43 = func.call @sparse(%x43) : (i32) -> i32
  %expected43 = arith.constant 50 : i32
  %differs43 = arith.cmpi ne, %selected43, %expected43 : i32
  %error43 = arith.extui %differs43 : i1 to i32
  %wrong44 = arith.addi %wrong43, %error43 : i32
  %x44 = arith.constant 4294967295 : i64
  %selected44 = func.call @sparse_wide(%x44) : (i64) -> i32
  %expected44 = arith.constant 4 : i32
  %differs44 = arith.cmpi ne, %selected44, %expected44 : i32
  %error44 = arith.extui %differs44 : i1 to i32
  %wrong45 = arith.addi %wrong44, %error44 : i32
  %x45 = arith.constant 4294967296 : i64
  %selected45 = func.call @sparse_wide(%x45) : (i64) -> i32
  %expected45 = arith.constant 1 : i32
  %differs45 = arith.cmpi ne, %selected45, %expected45 : i32
  %error45 = arith.extui %differs45 : i1 to i32
  %wrong46 = arith.addi %wrong45, %error45 : i32
  %x46 = arith.constant 4294967297 : i64
  %selected46 = func.call @sparse_wide(%x46) : (i64) -> i32
  %expected46 = arith.constant 60 : i32
  %differs46 = arith.cmpi ne, %selected46, %expected46 : i32
  %error46 = arith.extui %differs46 : i1 to i32
  %wrong47 = arith.addi %wrong46, %error46 : i32
  %x47 = arith.constant -2 : i64
  %selected47 = func.call @sparse_wide(%x47) : (i64) -> i32
  %expected47 = arith.constant 60 : i32
  %differs47 = arith.cmpi ne, %selected47, %expected47 : i32
  %error47 = arith.extui %differs47 : i1 to i32
  %wrong48 = arith.addi %wrong47, %error47 : i32
  %x48 = arith.constant -1 : i64
  %selected48 = func.call @sparse_wide(%x48) : (i64) -> i32
  %expected48 = arith.constant 2 : i32
  %differs48 = arith.cmpi ne, %selected48, %expected48 : i32
  %error48 = arith.extui %differs48 : i1 to i32
  %wrong49 = arith.addi %wrong48, %error48 : i32
  %x49 = arith.constant 0 : i64
  %selected49 = func.call @sparse_wide(%x49) : (i64) -> i32
  %expected49 = arith.constant 3 : i32
  %differs49 = arith.cmpi ne, %selected49, %expected49 : i32
  %error49 = arith.extui %differs49 : i1 to i32
  %wrong50 = arith.addi %wrong49, %error49 : i32
  %x50 = arith.constant -1 : i64
  %selected50 = func.call @sparse_wide(%x50) : (i64) -> i32
  %expected50 = arith.constant 2 : i32
  %differs50 = arith.cmpi ne, %selected50, %expected50 : i32
  %error50 = arith.extui %differs50 : i1 to i32
  %wrong51 = arith.addi %wrong50, %error50 : i32
  %x51 = arith.constant 0 : i64
  %selected51 = func.call @sparse_wide(%x51) : (i64) -> i32
  %expected51 = arith.constant 3 : i32
  %differs51 = arith.cmpi ne, %selected51, %expected51 : i32
  %error51 = arith.extui %differs51 : i1 to i32
  %wrong52 = arith.addi %wrong51, %error51 : i32
  %x52 = arith.constant 1 : i64
  %selected52 = func.call @sparse_wide(%x52) : (i64) -> i32
  %expected52 = arith.constant 60 : i32
  %differs52 = arith.cmpi ne, %selected52, %expected52 : i32
  %error52 = arith.extui %differs52 : i1 to i32
  %wrong53 = arith.addi %wrong52, %error52 : i32
  %x53 = arith.constant 4294967294 : i64
  %selected53 = func.call @sparse_wide(%x53) : (i64) -> i32
  %expected53 = arith.constant 60 : i32
  %differs53 = arith.cmpi ne, %selected53, %expected53 : i32
  %error53 = arith.extui %differs53 : i1 to i32
  %wrong54 = arith.addi %wrong53, %error53 : i32
  %x54 = arith.constant 4294967295 : i64
  %selected54 = func.call @sparse_wide(%x54) : (i64) -> i32
  %expected54 = arith.constant 4 : i32
  %differs54 = arith.cmpi ne, %selected54, %expected54 : i32
  %error54 = arith.extui %differs54 : i1 to i32
  %wrong55 = arith.addi %wrong54, %error54 : i32
  %x55 = arith.constant 4294967296 : i64
  %selected55 = func.call @sparse_wide(%x55) : (i64) -> i32
  %expected55 = arith.constant 1 : i32
  %differs55 = arith.cmpi ne, %selected55, %expected55 : i32
  %error55 = arith.extui %differs55 : i1 to i32
  %wrong56 = arith.addi %wrong55, %error55 : i32
  %x56 = arith.constant 6 : i64
  %selected56 = func.call @sparse_wide(%x56) : (i64) -> i32
  %expected56 = arith.constant 60 : i32
  %differs56 = arith.cmpi ne, %selected56, %expected56 : i32
  %error56 = arith.extui %differs56 : i1 to i32
  %wrong57 = arith.addi %wrong56, %error56 : i32
  %x57 = arith.constant 7 : i64
  %selected57 = func.call @sparse_wide(%x57) : (i64) -> i32
  %expected57 = arith.constant 5 : i32
  %differs57 = arith.cmpi ne, %selected57, %expected57 : i32
  %error57 = arith.extui %differs57 : i1 to i32
  %wrong58 = arith.addi %wrong57, %error57 : i32
  %x58 = arith.constant 8 : i64
  %selected58 = func.call @sparse_wide(%x58) : (i64) -> i32
  %expected58 = arith.constant 60 : i32
  %differs58 = arith.cmpi ne, %selected58, %expected58 : i32
  %error58 = arith.extui %differs58 : i1 to i32
  %wrong59 = arith.addi %wrong58, %error58 : i32
  %x59 = arith.constant 8 : i64
  %selected59 = func.call @sparse_wide(%x59) : (i64) -> i32
  %expected59 = arith.constant 60 : i32
  %differs59 = arith.cmpi ne, %selected59, %expected59 : i32
  %error59 = arith.extui %differs59 : i1 to i32
  %wrong60 = arith.addi %wrong59, %error59 : i32
  %x60 = arith.constant 9 : i64
  %selected60 = func.call @sparse_wide(%x60) : (i64) -> i32
  %expected60 = arith.constant 6 : i32
  %differs60 = arith.cmpi ne, %selected60, %expected60 : i32
  %error60 = arith.extui %differs60 : i1 to i32
  %wrong61 = arith.addi %wrong60, %error60 : i32
  %x61 = arith.constant 10 : i64
  %selected61 = func.call @sparse_wide(%x61) : (i64) -> i32
  %expected61 = arith.constant 60 : i32
  %differs61 = arith.cmpi ne, %selected61, %expected61 : i32
  %error61 = arith.extui %differs61 : i1 to i32
  %wrong62 = arith.addi %wrong61, %error61 : i32
  %x62 = arith.constant 10 : i64
  %selected62 = func.call @sparse_wide(%x62) : (i64) -> i32
  %expected62 = arith.constant 60 : i32
  %differs62 = arith.cmpi ne, %selected62, %expected62 : i32
  %error62 = arith.extui %differs62 : i1 to i32
  %wrong63 = arith.addi %wrong62, %error62 : i32
  %x63 = arith.constant 11 : i64
  %selected63 = func.call @sparse_wide(%x63) : (i64) -> i32
  %expected63 = arith.constant 7 : i32
  %differs63 = arith.cmpi ne, %selected63, %expected63 : i32
  %error63 = arith.extui %differs63 : i1 to i32
  %wrong64 = arith.addi %wrong63, %error63 : i32
  %x64 = arith.constant 12 : i64
  %selected64 = func.call @sparse_wide(%x64) : (i64) -> i32
  %expected64 = arith.constant 60 : i32
  %differs64 = arith.cmpi ne, %selected64, %expected64 : i32
  %error64 = arith.extui %differs64 : i1 to i32
  %wrong65 = arith.addi %wrong64, %error64 : i32
  %x65 = arith.constant -9223372036854775808 : i64
  %selected65 = func.call @sparse_wide(%x65) : (i64) -> i32
  %expected65 = arith.constant 8 : i32
  %differs65 = arith.cmpi ne, %selected65, %expected65 : i32
  %error65 = arith.extui %differs65 : i1 to i32
  %wrong66 = arith.addi %wrong65, %error65 : i32
  %x66 = arith.constant -9223372036854775807 : i64
  %selected66 = func.call @sparse_wide(%x66) : (i64) -> i32
  %expected66 = arith.constant 60 : i32
  %differs66 = arith.cmpi ne, %selected66, %expected66 : i32
  %error66 = arith.extui %differs66 : i1 to i32
  %wrong67 = arith.addi %wrong66, %error66 : i32
  %x67 = arith.constant 12 : i64
  %selected67 = func.call @sparse_wide(%x67) : (i64) -> i32
  %expected67 = arith.constant 60 : i32
  %differs67 = arith.cmpi ne, %selected67, %expected67 : i32
  %error67 = arith.extui %differs67 : i1 to i32
  %wrong68 = arith.addi %wrong67, %error67 : i32
  %x68 = arith.constant 13 : i64
  %selected68 = func.call @sparse_wide(%x68) : (i64) -> i32
  %expected68 = arith.constant 9 : i32
  %differs68 = arith.cmpi ne, %selected68, %expected68 : i32
  %error68 = arith.extui %differs68 : i1 to i32
  %wrong69 = arith.addi %wrong68, %error68 : i32
  %x69 = arith.constant 14 : i64
  %selected69 = func.call @sparse_wide(%x69) : (i64) -> i32
  %expected69 = arith.constant 60 : i32
  %differs69 = arith.cmpi ne, %selected69, %expected69 : i32
  %error69 = arith.extui %differs69 : i1 to i32
  %wrong70 = arith.addi %wrong69, %error69 : i32
  %x70 = arith.constant 14 : i64
  %selected70 = func.call @sparse_wide(%x70) : (i64) -> i32
  %expected70 = arith.constant 60 : i32
  %differs70 = arith.cmpi ne, %selected70, %expected70 : i32
  %error70 = arith.extui %differs70 : i1 to i32
  %wrong71 = arith.addi %wrong70, %error70 : i32
  %x71 = arith.constant 15 : i64
  %selected71 = func.call @sparse_wide(%x71) : (i64) -> i32
  %expected71 = arith.constant 10 : i32
  %differs71 = arith.cmpi ne, %selected71, %expected71 : i32
  %error71 = arith.extui %differs71 : i1 to i32
  %wrong72 = arith.addi %wrong71, %error71 : i32
  %x72 = arith.constant 16 : i64
  %selected72 = func.call @sparse_wide(%x72) : (i64) -> i32
  %expected72 = arith.constant 60 : i32
  %differs72 = arith.cmpi ne, %selected72, %expected72 : i32
  %error72 = arith.extui %differs72 : i1 to i32
  %wrong73 = arith.addi %wrong72, %error72 : i32
  return %wrong73 : i32
}
