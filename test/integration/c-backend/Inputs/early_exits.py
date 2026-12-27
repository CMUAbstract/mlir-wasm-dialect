"""Print a function with the given number of sequential jumps to its last block.

lift-cf-to-scf nests everything behind such a jump in one more scf.if.
"""

import sys

RETURN_VALUE_MODULUS = 100


def main() -> None:
    count = int(sys.argv[1])
    print("func.func private @f(%x: i32) -> i32 {")
    for i in range(count):
        print(
            f"  %value{i} = arith.constant {i} : i32\n"
            f"  %matches{i} = arith.cmpi eq, %x, %value{i} : i32\n"
            f"  %result{i} = arith.constant {i % RETURN_VALUE_MODULUS} : i32\n"
            f"  cf.cond_br %matches{i}, ^exit(%result{i} : i32), ^next{i}\n"
            f"^next{i}:"
        )
    print(
        "  %none = arith.constant -1 : i32\n"
        "  cf.br ^exit(%none : i32)\n"
        "^exit(%result: i32):\n"
        "  return %result : i32\n"
        "}\n"
        "func.func @__main_void() -> i32 {\n"
        f"  %last = arith.constant {count - 1} : i32\n"
        "  %result = func.call @f(%last) : (i32) -> i32\n"
        "  return %result : i32\n"
        "}"
    )


if __name__ == "__main__":
    main()
