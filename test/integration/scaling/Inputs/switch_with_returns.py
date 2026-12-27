"""Print a function whose switch returns a different value for each case.

The second argument is the distance between the case values: consecutive cases
are lowered to a range check, sparse ones are compared one by one. The program
exits with the number of wrong selections.
"""

import sys

DEFAULT_RESULT = -1


def result_of_case(index: int) -> int:
    return 7 * index + 1


def main() -> None:
    count, stride = int(sys.argv[1]), int(sys.argv[2])
    destinations = ",\n".join(
        ["    default: ^default"]
        + [f"    {index * stride}: ^case{index}" for index in range(count)]
    )
    print(
        "func.func private @f(%x: i32) -> i32 {\n"
        f"  cf.switch %x : i32, [\n{destinations}\n  ]"
    )
    for index in range(count):
        print(
            f"^case{index}:\n"
            f"  %result{index} = arith.constant {result_of_case(index)} : i32\n"
            f"  return %result{index} : i32"
        )
    print(
        "^default:\n"
        f"  %default = arith.constant {DEFAULT_RESULT} : i32\n"
        "  return %default : i32\n"
        "}"
    )

    middle, last = count // 2, count - 1
    expected_results = {
        -1: DEFAULT_RESULT,
        0: result_of_case(0),
        middle * stride: result_of_case(middle),
        last * stride: result_of_case(last),
        last * stride + 1: DEFAULT_RESULT,
    }
    print("func.func @__main_void() -> i32 {\n  %wrong0 = arith.constant 0 : i32")
    for index, (argument, expected) in enumerate(expected_results.items()):
        print(
            f"  %x{index} = arith.constant {argument} : i32\n"
            f"  %selected{index} = func.call @f(%x{index}) : (i32) -> i32\n"
            f"  %expected{index} = arith.constant {expected} : i32\n"
            f"  %differs{index} = arith.cmpi ne, %selected{index}, "
            f"%expected{index} : i32\n"
            f"  %error{index} = arith.extui %differs{index} : i1 to i32\n"
            f"  %wrong{index + 1} = arith.addi %wrong{index}, %error{index} : i32"
        )
    print(f"  return %wrong{len(expected_results)} : i32\n}}")


if __name__ == "__main__":
    main()
