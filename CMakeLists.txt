cmake_minimum_required(VERSION 3.21)
project(scoria LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_HIP_STANDARD 20)
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES gfx1100)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(SCORIA_CUDA "Enable optional CUDA (RTX 5060M) prefill offload and vision library" OFF)

find_package(hip REQUIRED)

set(SCORIA_CORE_SRCS src/nano.cpp src/nano_cpu.cpp src/pack.cpp src/gguf_loader.cpp src/model.cpp src/glimmer_model.cpp src/glimmer_dflash2.cpp)
if(SCORIA_CUDA)
  list(APPEND SCORIA_CORE_SRCS src/cuda_stage.cpp src/dflash_5060m.cpp src/nano_5060m.cpp)
endif()

add_library(scoria_core STATIC ${SCORIA_CORE_SRCS})
set_target_properties(scoria_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
set_source_files_properties(src/nano.cpp src/pack.cpp src/gguf_loader.cpp src/model.cpp src/glimmer_model.cpp src/glimmer_dflash2.cpp PROPERTIES LANGUAGE HIP)
set_source_files_properties(src/nano_cpu.cpp PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-fopenmp")
if(SCORIA_CUDA)
  set_source_files_properties(src/nano_5060m.cpp PROPERTIES COMPILE_OPTIONS "-O3;-fopenmp")
endif()
set_source_files_properties(src/model.cpp PROPERTIES COMPILE_OPTIONS -munsafe-fp-atomics)
target_include_directories(scoria_core PUBLIC src third_party)
target_link_libraries(scoria_core PUBLIC hip::host gomp)
add_library(scoria_nano_vision_cpu SHARED src/nano_vision_cpu.cpp)
target_include_directories(scoria_nano_vision_cpu PRIVATE src)
target_compile_options(scoria_nano_vision_cpu PRIVATE -O3 -march=native -fopenmp)
target_link_libraries(scoria_nano_vision_cpu PRIVATE gomp)

if(SCORIA_CUDA)
  set(SCORIA_CUDA_ROOT "/usr/local/cuda" CACHE PATH "CUDA toolkit root")
  target_compile_definitions(scoria_core PUBLIC SCORIA_CUDA=1)
  target_include_directories(scoria_core PUBLIC ${SCORIA_CUDA_ROOT}/include)
  target_link_libraries(scoria_core PUBLIC
    ${SCORIA_CUDA_ROOT}/lib64/libcudart.so
    ${SCORIA_CUDA_ROOT}/lib64/libcublasLt.so
    ${SCORIA_CUDA_ROOT}/lib64/libnvrtc.so
    cuda)
  add_library(scoria_vision SHARED src/vision_5060m.cpp)
  target_include_directories(scoria_vision PRIVATE ${SCORIA_CUDA_ROOT}/include)
  target_link_libraries(scoria_vision PRIVATE
    ${SCORIA_CUDA_ROOT}/lib64/libcudart.so
    ${SCORIA_CUDA_ROOT}/lib64/libcublasLt.so
    ${SCORIA_CUDA_ROOT}/lib64/libnvrtc.so
    cuda)
  add_library(scoria_glimmer_vision_5060m SHARED src/glimmer_vision_5060m.cpp)
  target_include_directories(scoria_glimmer_vision_5060m PRIVATE src ${SCORIA_CUDA_ROOT}/include)
  target_link_libraries(scoria_glimmer_vision_5060m PRIVATE
    ${SCORIA_CUDA_ROOT}/lib64/libcudart.so
    ${SCORIA_CUDA_ROOT}/lib64/libcublasLt.so
    ${SCORIA_CUDA_ROOT}/lib64/libnvrtc.so
    cuda)
  add_library(scoria_nano_vision_5060m SHARED src/nano_vision_5060m.cpp)
  target_include_directories(scoria_nano_vision_5060m PRIVATE src ${SCORIA_CUDA_ROOT}/include)
  target_link_libraries(scoria_nano_vision_5060m PRIVATE
    ${SCORIA_CUDA_ROOT}/lib64/libcudart.so
    ${SCORIA_CUDA_ROOT}/lib64/libcublasLt.so
    ${SCORIA_CUDA_ROOT}/lib64/libnvrtc.so
    cuda)
endif()

add_executable(scoria-info src/scoria_info.cpp)
set_source_files_properties(src/scoria_info.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(scoria-info PRIVATE scoria_core)

add_executable(test_moe tests/test_moe.cpp)
set_source_files_properties(tests/test_moe.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_moe PRIVATE scoria_core)

add_executable(test_nano tests/test_nano.cpp)
set_source_files_properties(tests/test_nano.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_nano PRIVATE scoria_core)

add_executable(test_kq_repack tests/test_kq_repack.cpp)
set_source_files_properties(tests/test_kq_repack.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_kq_repack PRIVATE scoria_core)

add_executable(test_gdn tests/test_gdn.cpp)
set_source_files_properties(tests/test_gdn.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_gdn PRIVATE scoria_core)

add_executable(test_qsa tests/test_qsa.cpp)
set_source_files_properties(tests/test_qsa.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_qsa PRIVATE scoria_core)

add_executable(test_gemv tests/test_gemv.cpp)
set_source_files_properties(tests/test_gemv.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_gemv PRIVATE scoria_core)

add_executable(test_glimmer tests/test_glimmer.cpp)
set_source_files_properties(tests/test_glimmer.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_glimmer PRIVATE scoria_core)

add_executable(test_glimmer_vision_preproc tests/test_glimmer_vision_preproc.cpp)
target_include_directories(test_glimmer_vision_preproc PRIVATE src)

add_executable(test_nano_vision_preproc tests/test_nano_vision_preproc.cpp)
target_include_directories(test_nano_vision_preproc PRIVATE src)

add_executable(test_nano_vision_cpu tests/test_nano_vision_cpu.cpp)
target_include_directories(test_nano_vision_cpu PRIVATE src)
target_compile_options(test_nano_vision_cpu PRIVATE -O3 -march=native -fopenmp)
target_link_libraries(test_nano_vision_cpu PRIVATE ${CMAKE_DL_LIBS} gomp)

add_executable(test_hc tests/test_hc.cpp)
set_source_files_properties(tests/test_hc.cpp PROPERTIES LANGUAGE HIP)
target_compile_options(test_hc PRIVATE -munsafe-fp-atomics)
target_link_libraries(test_hc PRIVATE scoria_core)

add_executable(test_hc_f16 tests/test_hc_f16.cpp)
set_source_files_properties(tests/test_hc_f16.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_hc_f16 PRIVATE scoria_core)

add_executable(test_gemm_pf tests/test_gemm_pf.cpp)
set_source_files_properties(tests/test_gemm_pf.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_gemm_pf PRIVATE hip::host)
target_include_directories(test_gemm_pf PRIVATE src)

add_executable(test_gdn_pf tests/test_gdn_pf.cpp)
set_source_files_properties(tests/test_gdn_pf.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_gdn_pf PRIVATE hip::host)
target_include_directories(test_gdn_pf PRIVATE src)

add_executable(test_kv_stream tests/test_kv_stream.cpp)
set_source_files_properties(tests/test_kv_stream.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_kv_stream PRIVATE hip::host)
target_include_directories(test_kv_stream PRIVATE src)

add_executable(test_moe_pf tests/test_moe_pf.cpp)
set_source_files_properties(tests/test_moe_pf.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_moe_pf PRIVATE hip::host)
target_include_directories(test_moe_pf PRIVATE src)

add_executable(test_qsa_pf tests/test_qsa_pf.cpp)
set_source_files_properties(tests/test_qsa_pf.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_qsa_pf PRIVATE hip::host)
target_include_directories(test_qsa_pf PRIVATE src)

add_executable(test_kvbits tests/test_kvbits.cpp)
set_source_files_properties(tests/test_kvbits.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_kvbits PRIVATE hip::host)
target_include_directories(test_kvbits PRIVATE src)

add_executable(scoria-run src/scoria_run.cpp)
set_source_files_properties(src/scoria_run.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(scoria-run PRIVATE scoria_core)

add_executable(graph_overhead bench/graph_overhead.hip)
set_source_files_properties(bench/graph_overhead.hip PROPERTIES LANGUAGE HIP)
target_link_libraries(graph_overhead PRIVATE hip::host)

add_executable(moe_cold bench/moe_cold.cpp)
set_source_files_properties(bench/moe_cold.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(moe_cold PRIVATE scoria_core)

add_executable(moe2_cold bench/moe2_cold.cpp)
set_source_files_properties(bench/moe2_cold.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(moe2_cold PRIVATE scoria_core)
# The two A/B variants below build the bench with another SCORIA_IQ5_T16 than scoria_core (2). That is only safe while
# moe2_cold pulls in no object of scoria_core that instantiates the moe2 kernels (e.g. model.cpp.o).
add_executable(moe2_cold_pair bench/moe2_cold.cpp)   # the IQ5 pair-table variant, for A/B
target_compile_definitions(moe2_cold_pair PRIVATE SCORIA_IQ5_T16=0)
target_link_libraries(moe2_cold_pair PRIVATE scoria_core)
add_executable(moe2_cold_t16 bench/moe2_cold.cpp)   # the IQ5 64-entry table for gate/up only, for A/B
target_compile_definitions(moe2_cold_t16 PRIVATE SCORIA_IQ5_T16=1)
target_link_libraries(moe2_cold_t16 PRIVATE scoria_core)

add_executable(dense_cold bench/dense_cold.cpp)
set_source_files_properties(bench/dense_cold.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(dense_cold PRIVATE scoria_core)

add_executable(gemv_m_bench bench/gemv_m_bench.hip)
set_source_files_properties(bench/gemv_m_bench.hip PROPERTIES LANGUAGE HIP)
target_link_libraries(gemv_m_bench PRIVATE hip::host)

add_executable(scoria-serve src/scoria_serve.cpp)
set_source_files_properties(src/scoria_serve.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(scoria-serve PRIVATE scoria_core)

add_executable(mtp_resid bench/mtp_resid.cpp)
set_source_files_properties(bench/mtp_resid.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(mtp_resid PRIVATE scoria_core)

# Optional Glimmer vision adapter, independent of SCORIA_CUDA.
set(SCORIA_LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp" CACHE PATH "llama.cpp source with Glimmer mtmd support")
set(SCORIA_MTMD_LIB_DIR "${SCORIA_LLAMA_DIR}/build-vk/bin" CACHE PATH "Directory of built mtmd and llama shared libraries")
if(EXISTS "${SCORIA_MTMD_LIB_DIR}/libmtmd.so" AND EXISTS "${SCORIA_LLAMA_DIR}/tools/mtmd/mtmd.h")
  add_library(scoria_glimmer_vision SHARED src/glimmer_vision.cpp)
  target_include_directories(scoria_glimmer_vision PRIVATE
    ${SCORIA_LLAMA_DIR}/include ${SCORIA_LLAMA_DIR}/ggml/include ${SCORIA_LLAMA_DIR}/tools/mtmd)
  foreach(lib mtmd llama ggml ggml-base)
    target_link_libraries(scoria_glimmer_vision PRIVATE "${SCORIA_MTMD_LIB_DIR}/lib${lib}.so")
  endforeach()
endif()

option(SCORIA_VULKAN_VISION "Integrated GPU vision via Vulkan compute" OFF)
if(SCORIA_VULKAN_VISION)
  find_package(Vulkan REQUIRED)
  find_program(GLSLC glslc REQUIRED)
  add_custom_command(OUTPUT intel.inc
    COMMAND ${GLSLC} --target-env=vulkan1.3 -O -mfmt=c ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/intel.comp -o intel.inc
    DEPENDS src/vision/intel.comp)
  add_custom_command(OUTPUT attention.inc
    COMMAND ${GLSLC} --target-env=vulkan1.3 -O -mfmt=c ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/attention.comp -o attention.inc
    DEPENDS src/vision/attention.comp)
  add_custom_command(OUTPUT portable.inc
    COMMAND ${GLSLC} --target-env=vulkan1.1 -O -mfmt=c ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/portable.comp -o portable.inc
    DEPENDS src/vision/portable.comp)
  add_custom_command(OUTPUT nano_moe_intel.inc
    COMMAND ${GLSLC} --target-env=vulkan1.3 -DINTEL_SIMD8 -O -mfmt=c ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/nano_moe.comp -o nano_moe_intel.inc
    DEPENDS src/vision/nano_moe.comp)
  add_custom_command(OUTPUT nano_moe.inc
    COMMAND ${GLSLC} --target-env=vulkan1.1 -O -mfmt=c ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/nano_moe.comp -o nano_moe.inc
    DEPENDS src/vision/nano_moe.comp)
  target_link_libraries(scoria_core PRIVATE scoria_igpu_vision)
  set_property(SOURCE src/nano.cpp APPEND PROPERTY COMPILE_DEFINITIONS SCORIA_VULKAN_MOE)
  add_library(scoria_igpu_vision SHARED src/vision/vulkan.cpp nano_moe_intel.inc nano_moe.inc intel.inc portable.inc attention.inc)
  target_include_directories(scoria_igpu_vision PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  target_compile_features(scoria_igpu_vision PRIVATE cxx_std_20)
  target_compile_options(scoria_igpu_vision PRIVATE -O3 -march=native)
  target_link_libraries(scoria_igpu_vision PRIVATE Vulkan::Vulkan)
  add_library(scoria_nano_vision_igpu SHARED src/nano_vision_cpu.cpp)
  target_compile_definitions(scoria_nano_vision_igpu PRIVATE SCORIA_VULKAN_VISION)
  target_compile_options(scoria_nano_vision_igpu PRIVATE -O3 -march=native -fopenmp)
  target_link_libraries(scoria_nano_vision_igpu PRIVATE scoria_igpu_vision gomp)
  add_library(scoria_glimmer_vision_igpu SHARED src/vision/glimmer.cpp)
  target_compile_options(scoria_glimmer_vision_igpu PRIVATE -O3 -march=native -fopenmp -fno-math-errno)
  target_link_libraries(scoria_glimmer_vision_igpu PRIVATE scoria_igpu_vision gomp)
  add_executable(test_nano_igpu tests/test_nano_igpu.cpp src/nano_cpu.cpp)
  target_include_directories(test_nano_igpu PRIVATE src)
  target_link_libraries(test_nano_igpu PRIVATE scoria_igpu_vision gomp)
  add_executable(test_igpu tests/test_igpu.cpp)
  target_include_directories(test_igpu PRIVATE src)
  target_link_libraries(test_igpu PRIVATE scoria_igpu_vision)
endif()

# CPU-only preprocessing ABI for the isolated OpenVINO worker.
add_library(scoria_npu_preproc SHARED src/vision/npu_preproc.cpp)
