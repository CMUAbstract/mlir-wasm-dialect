"""Print a wasmstack function with one parameter and the given number of
declared locals."""

import sys


def main() -> None:
    print("wasmstack.module {\n  wasmstack.func @f : (i32) -> () {")
    for index in range(1, int(sys.argv[1]) + 1):
        print(f"    wasmstack.local {index} : i32")
    print("    wasmstack.return\n  }\n}")


if __name__ == "__main__":
    main()
