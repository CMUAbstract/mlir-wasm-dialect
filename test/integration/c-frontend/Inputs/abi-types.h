// The types that abi.c passes. The names say what each one is about for the
// WebAssembly C ABI, which passes a record with one scalar as that scalar,
// ignores empty records and passes all others in memory.

typedef __int128 Int128;
typedef unsigned __int128 UInt128;
typedef _Complex float ComplexFloat;
typedef _Complex double ComplexDouble;
typedef _Complex long double ComplexLongDouble;
typedef _Complex int ComplexInt;
typedef _Complex char ComplexChar;
typedef _Complex long long ComplexLongLong;
typedef const char *String;
typedef int (*Function)(int);
typedef enum { NEGATIVE = -7, POSITIVE = 7 } Enum;
typedef enum : unsigned char { SMALL_ENUM = 200 } SmallEnum;
typedef _BitInt(7) BitInt7;
typedef unsigned _BitInt(17) BitInt17;
typedef _BitInt(33) BitInt33;
typedef _BitInt(65) BitInt65;
typedef unsigned _BitInt(100) BitInt100;
typedef _BitInt(128) BitInt128;

// Records without contents.
typedef struct {
} Empty;
typedef struct {
  Empty first;
  Empty second;
} NestedEmpty;
typedef struct {
  int : 0;
} ZeroBitField;
typedef struct {
  int none[0];
} ZeroLengthArray;
typedef union {
} EmptyUnion;
typedef struct {
  _Alignas(16) Empty nothing;
} AlignedEmpty;

// Records with one scalar.
typedef struct {
  int value;
} SingleInt;
typedef struct {
  signed char value;
} SingleChar;
typedef struct {
  unsigned short value;
} SingleShort;
typedef struct {
  _Bool value;
} SingleBool;
typedef struct {
  long long value;
} SingleLongLong;
typedef struct {
  float value;
} SingleFloat;
typedef struct {
  double value;
} SingleDouble;
typedef struct {
  long double value;
} SingleLongDouble;
typedef struct {
  Int128 value;
} SingleInt128;
typedef struct {
  String value;
} SinglePointer;
typedef struct {
  Function value;
} SingleFunction;
typedef struct {
  Enum value;
} SingleEnum;
typedef struct {
  BitInt33 value;
} SingleBitInt33;
typedef struct {
  BitInt100 value;
} SingleBitInt100;
typedef struct {
  SingleFloat inner;
} NestedSingle;
typedef struct {
  double values[1];
} SingleArray;
typedef struct {
  struct {
    SingleShort values[1][1];
  } inner[1];
} DeeplyNestedSingle;
typedef struct {
  Empty before;
  float value;
  Empty after;
} SingleWithEmpty;
typedef struct {
  int value;
  Empty none[3];
} SingleWithEmptyArray;
typedef struct {
  int : 0;
  double value;
} SingleAfterZeroBitField;
typedef union {
  double value;
} SingleUnion;
typedef union {
  int value;
  Empty nothing;
} SingleUnionWithEmpty;
typedef struct {
  int value : 5;
} SingleBitField;
typedef struct {
  unsigned long long value : 40;
} SingleWideBitField;
typedef struct {
  _Bool value : 1;
} SingleBoolBitField;

// Records with one scalar and padding.
typedef struct {
  _Alignas(8) int value;
} PaddedInt;
typedef struct {
  _Alignas(16) double value;
} PaddedDouble;
typedef struct {
  _Alignas(64) char value;
} PaddedChar;
typedef struct {
  _Alignas(2) char value;
} PaddedToTwo;
typedef struct __attribute__((packed)) {
  double value;
} PackedSingle;

// Small and large records.
typedef struct {
  char bytes[3];
} ThreeBytes;
typedef struct {
  char first;
  short second;
} CharShort;
typedef struct {
  int first;
  int second;
} TwoInts;
typedef struct {
  float values[2];
} TwoFloats;
typedef struct {
  char letter;
  double number;
  char last;
} Mixed;
typedef struct __attribute__((packed)) {
  char letter;
  double number;
  short last;
} Packed;
typedef struct {
  int values[100];
} Large;
typedef struct {
  _Alignas(32) char letter;
  int number;
} OverAligned;
typedef struct __attribute__((aligned(128))) {
  long long values[3];
} VeryOverAligned;
typedef struct {
  char letter;
  long double number;
} WithLongDouble;
typedef struct {
  int number;
  Int128 wide;
} WithInt128;
typedef struct {
  char letter;
  BitInt65 number;
} WithBitInt65;
typedef struct {
  SingleInt first;
  Empty nothing;
  TwoFloats second;
  Packed third[2];
} Nested;
typedef struct {
  int number;
  int : 0;
  Empty nothing;
  char letter;
} WithIgnoredFields;

// Bit-fields.
typedef struct {
  int first : 3;
  unsigned second : 7;
  int third : 22;
} BitFields;
typedef struct {
  int number;
  int first : 5;
  int : 0;
  unsigned second : 9;
  long long third : 35;
} MixedBitFields;
typedef struct __attribute__((packed)) {
  char letter;
  int first : 11;
  long long second : 50;
} PackedBitFields;
typedef struct {
  int : 9;
  float value;
} UnnamedBitField;

// Flexible array members, whose elements are not part of the value.
typedef struct {
  int length;
  char elements[];
} FlexibleArray;
typedef struct {
  double number;
  char letter;
  short elements[];
} FlexibleArrayInPadding;
typedef struct {
  int length;
  long long elements[0];
} ZeroLengthTail;

// Unions.
typedef union {
  int integer;
  float number;
} SameSizeUnion;
typedef union {
  char letter;
  double number;
  int integers[3];
} Union;
typedef struct {
  int kind;
  union {
    long long integer;
    SinglePointer pointer;
  };
} TaggedUnion;

// Records with other kinds of members.
typedef struct {
  ComplexFloat value;
} SingleComplex;
typedef struct {
  ComplexDouble first;
  char letter;
} WithComplex;
typedef struct {
  _Atomic int value;
} SingleAtomic;
typedef struct {
  _Atomic(ThreeBytes) value;
} WithAtomicRecord;
typedef _Atomic(_Bool) AtomicBool;
typedef _Atomic(signed char) AtomicChar;
typedef _Atomic(long long) AtomicLongLong;
typedef _Atomic(float) AtomicFloat;
typedef _Atomic(long double) AtomicLongDouble;
typedef _Atomic(ThreeBytes) AtomicThreeBytes;
typedef _Atomic(SingleInt) AtomicSingleInt;
typedef _Atomic(TwoInts) AtomicTwoInts;

// Vectors.
typedef signed char Char2 __attribute__((vector_size(2)));
typedef signed char Char8 __attribute__((vector_size(8)));
typedef unsigned char Char16 __attribute__((vector_size(16)));
typedef short Short4 __attribute__((vector_size(8)));
typedef int Int1 __attribute__((vector_size(4)));
typedef int Int2 __attribute__((vector_size(8)));
typedef int Int3 __attribute__((ext_vector_type(3)));
typedef int Int4 __attribute__((vector_size(16)));
typedef int Int8 __attribute__((vector_size(32)));
typedef long long LongLong2 __attribute__((vector_size(16)));
typedef float Float2 __attribute__((vector_size(8)));
typedef float Float3 __attribute__((ext_vector_type(3)));
typedef float Float4 __attribute__((vector_size(16)));
typedef double Double2 __attribute__((vector_size(16)));
typedef double Double4 __attribute__((vector_size(32)));
typedef char Char3 __attribute__((ext_vector_type(3)));
typedef _Bool Bool4 __attribute__((ext_vector_type(4)));
typedef _Bool Bool8 __attribute__((ext_vector_type(8)));
typedef _Bool Bool13 __attribute__((ext_vector_type(13)));
typedef struct {
  Int4 value;
} SingleVector;
typedef struct {
  Float2 value;
} SingleSmallVector;
typedef struct {
  Int4 value;
  int number;
} WithVector;
typedef struct {
  Float3 value;
} SingleVector3;
