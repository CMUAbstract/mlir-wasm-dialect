"""Print a function with the given number of sequential early returns.

With one exit per function, everything behind an early return would be nested in
one more scf.if.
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
            f"  cf.cond_br %matches{i}, ^return{i}, ^next{i}\n"
            f"^return{i}:\n"
            f"  %result{i} = arith.constant {i % RETURN_VALUE_MODULUS} : i32\n"
            f"  return %result{i} : i32\n"
            f"^next{i}:"
        )
    print(
        "  %none = arith.constant -1 : i32\n"
        "  return %none : i32\n"
        "}\n"
        "func.func @__main_void() -> i32 {\n"
        f"  %last = arith.constant {count - 1} : i32\n"
        "  %result = func.call @f(%last) : (i32) -> i32\n"
        "  return %result : i32\n"
        "}"
    )


if __name__ == "__main__":
    main()
