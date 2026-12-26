set(LLVM_TARGET_DEFINITIONS CIRToCorePasses.td)
mlir_tablegen(CIRToCorePasses.h.inc -gen-pass-decls -name CIRToCore)
add_public_tablegen_target(MLIRCIRToCorePassesIncGen)
add_dependencies(mlir-headers MLIRCIRToCorePassesIncGen)
