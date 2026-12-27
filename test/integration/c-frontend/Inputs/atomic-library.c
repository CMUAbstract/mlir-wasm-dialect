// The library functions for _Atomic objects without lock-free instructions,
// which wasi-sdk does not provide. The module has one thread, so nothing is
// locked. Clang does not allow definitions of its builtins, hence the other
// names.

#include <stdbool.h>
#include <string.h>

void library_load(size_t size, void *object, void *result,
                  int order) __asm__("__atomic_load");
void library_store(size_t size, void *object, void *value,
                   int order) __asm__("__atomic_store");
void library_exchange(size_t size, void *object, void *value, void *result,
                      int order) __asm__("__atomic_exchange");
bool library_compare_exchange(size_t size, void *object, void *expected,
                              void *desired, int success,
                              int failure) __asm__("__atomic_compare_exchange");

void library_load(size_t size, void *object, void *result, int order) {
  memcpy(result, object, size);
}

void library_store(size_t size, void *object, void *value, int order) {
  memcpy(object, value, size);
}

void library_exchange(size_t size, void *object, void *value, void *result,
                      int order) {
  memcpy(result, object, size);
  memcpy(object, value, size);
}

bool library_compare_exchange(size_t size, void *object, void *expected,
                              void *desired, int success, int failure) {
  if (memcmp(object, expected, size) == 0) {
    memcpy(object, desired, size);
    return true;
  }
  memcpy(expected, object, size);
  return false;
}
