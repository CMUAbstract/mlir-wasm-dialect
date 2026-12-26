#!/usr/bin/env python3
"""Rewrites the wami linear-memory ops of an expanded module to the llvm dialect.

Only what expand-wide-ints / expand-f128 emit is understood: wami.alloca and
natural-alignment wami.load / wami.store. This lets upstream mlir-opt lower the
module to LLVM IR so that the expansions can be executed.
"""

import re
import sys

ALLOCA = re.compile(r"^(\s*)(%\S+) = wami\.alloca size (\d+) align (\d+) : i32$")
LOAD = re.compile(r"^(\s*)(%\S+) = wami\.load (%\S+) : (\w+)$")
STORE = re.compile(r"^(\s*)wami\.store (%\S+), (%\S+) : (\w+)$")


def rewrite(lines):
    for number, line in enumerate(lines):
        line = line.rstrip("\n")
        tmp = f"%wami_tmp{number}"
        if m := ALLOCA.match(line):
            indent, result, size, align = m.groups()
            yield f"{indent}{tmp}_n = llvm.mlir.constant({size} : i32) : i32"
            yield (
                f"{indent}{tmp} = llvm.alloca {tmp}_n x i8 "
                f"{{alignment = {align} : i64}} : (i32) -> !llvm.ptr"
            )
            yield f"{indent}{result} = llvm.ptrtoint {tmp} : !llvm.ptr to i32"
        elif m := LOAD.match(line):
            indent, result, address, type_ = m.groups()
            yield f"{indent}{tmp} = llvm.inttoptr {address} : i32 to !llvm.ptr"
            yield f"{indent}{result} = llvm.load {tmp} : !llvm.ptr -> {type_}"
        elif m := STORE.match(line):
            indent, address, value, type_ = m.groups()
            yield f"{indent}{tmp} = llvm.inttoptr {address} : i32 to !llvm.ptr"
            yield f"{indent}llvm.store {value}, {tmp} : {type_}, !llvm.ptr"
        elif "wami." in line:
            sys.exit(f"unsupported wami operation: {line.strip()}")
        else:
            yield line


if __name__ == "__main__":
    print("\n".join(rewrite(sys.stdin)))
