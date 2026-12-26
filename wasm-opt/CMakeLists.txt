get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
set(LIBS
    ${dialect_libs}
    ${conversion_libs}
    MLIRArithDialect
    MLIRFuncInlinerExtension
    MLIROptLib
    MLIRRegisterAllPasses
    MLIRCoro
    MLIRLocalTransforms
    MLIRWAMI
    MLIRWAMIToolSupport
    MLIRWasmStack)
if(WAMI_ENABLE_CIR)
  list(APPEND LIBS MLIRCIRToCore MLIRCIRTransforms CIRRegisterAllDialects)
endif()
add_llvm_executable(wasm-opt wasm-opt.cpp)
if(WAMI_ENABLE_CIR)
  target_compile_definitions(wasm-opt PRIVATE WAMI_ENABLE_CIR)
endif()

llvm_update_compile_flags(wasm-opt)
target_link_libraries(wasm-opt PRIVATE ${LIBS})

mlir_check_all_link_libraries(wasm-opt)
