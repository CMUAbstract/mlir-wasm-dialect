// RUN: wasm-opt %s -split-input-file -verify-diagnostics

// expected-error @+1 {{'wami.global' op definition requires 'size' and 'align'}}
wami.global @no_size align 4

// -----

// expected-error @+1 {{'wami.global' op definition requires 'size' and 'align'}}
wami.global @no_alignment size 4

// -----

// expected-error @+1 {{'wami.global' op attribute 'alignment' failed to satisfy constraint}}
wami.global @bad_alignment size 4 align 3

// -----

// expected-error @+1 {{'wami.global' op attribute 'size' failed to satisfy constraint}}
wami.global @negative_size size -4 align 4

// -----

// expected-error @+1 {{'wami.global' op initializer has 3 bytes but 'size' is 4}}
wami.global @short_initializer size 4 align 4 initializer "abc"

// -----

// expected-error @+1 {{'wami.global' op initializer has 5 bytes but 'size' is 4}}
wami.global @long_initializer size 4 align 4 initializer "abcde"

// -----

// expected-error @+1 {{'wami.global' op symbol declaration cannot have public visibility}}
wami.global @public_declaration external

// -----

// expected-error @+1 {{'wami.global' op external declaration must not have size, alignment, section, initializer, relocations or retain}}
wami.global private @sized_declaration external size 4 align 4

// -----

// expected-error @+1 {{'wami.global' op external declaration must not have size, alignment, section, initializer, relocations or retain}}
wami.global private retain @retained_declaration external

// -----

// expected-error @+1 {{'wami.global' op private (local) definition cannot have weak binding}}
wami.global private weak @local_weak size 4 align 4

// -----

// expected-error @+1 {{'wami.global' op visibility must be public or private}}
"wami.global"() {sym_name = "nested_visibility", sym_visibility = "nested", size = 4 : i64, alignment = 4 : i64} : () -> ()

// -----

wami.global @target size 4 align 4
// expected-error @+1 {{'wami.global' op relocations require an initializer}}
wami.global @bss_with_relocation size 4 align 4
    relocations [#wami.relocation<offset = 0, kind = data, symbol = @target>]

// -----

wami.global @target size 4 align 4
// expected-error @+1 {{'wami.global' op relocation slot at offset 2 does not fit in 4 bytes}}
wami.global @slot_past_end size 4 align 4 initializer "\00\00\00\00"
    relocations [#wami.relocation<offset = 2, kind = data, symbol = @target>]

// -----

wami.global @target size 4 align 4
// expected-error @+1 {{'wami.global' op relocation slot at offset -1 does not fit in 4 bytes}}
wami.global @negative_offset size 4 align 4 initializer "\00\00\00\00"
    relocations [#wami.relocation<offset = -1, kind = data, symbol = @target>]

// -----

wami.global @target size 4 align 4
// expected-error @+1 {{'wami.global' op relocation slot at offset 0 does not fit in 2 bytes}}
wami.global @too_small_for_a_slot size 2 align 2 initializer "\00\00"
    relocations [#wami.relocation<offset = 0, kind = data, symbol = @target>]

// -----

wami.global @target size 4 align 4
// expected-error @+1 {{'wami.global' op relocation at offset 2 overlaps or precedes the previous relocation}}
wami.global @overlapping_slots size 8 align 4 initializer "\00\00\00\00\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = data, symbol = @target>,
                 #wami.relocation<offset = 2, kind = data, symbol = @target>]

// -----

wami.global @target size 4 align 4
// expected-error @+1 {{'wami.global' op relocation at offset 0 overlaps or precedes the previous relocation}}
wami.global @unsorted_slots size 8 align 4 initializer "\00\00\00\00\00\00\00\00"
    relocations [#wami.relocation<offset = 4, kind = data, symbol = @target>,
                 #wami.relocation<offset = 0, kind = data, symbol = @target>]

// -----

// expected-error @+1 {{'wami.global' op data relocation target @missing does not reference a wami.global}}
wami.global @unknown_target size 4 align 4 initializer "\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = data, symbol = @missing>]

// -----

func.func private @function()
// expected-error @+1 {{'wami.global' op data relocation target @function does not reference a wami.global}}
wami.global @data_kind_on_function size 4 align 4 initializer "\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = data, symbol = @function>]

// -----

wami.global @target size 4 align 4
// expected-error @+1 {{'wami.global' op function relocation target @target does not reference a function}}
wami.global @function_kind_on_data size 4 align 4 initializer "\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = function, symbol = @target>]

// -----

func.func private @function()
// expected-error @+1 {{'wami.global' op function relocation must have addend 0}}
wami.global @function_with_addend size 4 align 4 initializer "\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = function, symbol = @function, addend = 4>]

// -----

wami.global @target size 4 align 4
// expected-error @+1 {{'wami.global' op addend 4294967296 does not fit in 32 bits}}
wami.global @huge_addend size 4 align 4 initializer "\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = data, symbol = @target, addend = 4294967296>]

// -----

// expected-error @+1 {{'wami.global' op attribute 'relocations' failed to satisfy constraint: array of wami.global relocations}}
wami.global @not_a_relocation size 4 align 4 initializer "\00\00\00\00" relocations [42]

// -----

// expected-note @+1 {{see existing symbol definition here}}
wami.global @duplicate size 4 align 4
// expected-error @+1 {{redefinition of symbol named 'duplicate'}}
wami.global @duplicate size 4 align 4

// -----

wami.global @target size 4 align 4
// expected-error @+1 {{'wami.global' op alias must not have size, alignment, section, initializer, relocations or retain}}
wami.global @sized_alias alias @target size 4 align 4

// -----

wami.global @target size 4 align 4
// expected-error @+1 {{'wami.global' op alias must not be external}}
wami.global private @external_alias external alias @target

// -----

// expected-error @+1 {{'wami.global' op alias target @missing does not reference the definition of a wami.global}}
wami.global @alias_of_nothing alias @missing

// -----

wami.global private @declaration external
// expected-error @+1 {{'wami.global' op alias target @declaration does not reference the definition of a wami.global}}
wami.global @alias_of_declaration alias @declaration

// -----

wami.global @target size 4 align 4
wami.global @alias alias @target
// expected-error @+1 {{'wami.global' op alias target @alias does not reference the definition of a wami.global}}
wami.global @alias_of_alias alias @alias

// -----

// expected-error @+1 {{'wami.global' op section name must not be empty}}
wami.global @unnamed_section size 4 align 4 section ""

// -----

// expected-error @+1 {{'wami.global' op external declaration must not have size, alignment, section, initializer, relocations or retain}}
wami.global private @declaration_in_section external section "table"
