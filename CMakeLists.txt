cmake_minimum_required(VERSION 3.21)
project(scoria LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_ARCHITECTURES gfx1100)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(hip REQUIRED)

add_library(scoria_core STATIC src/pack.cpp src/model.cpp src/cuda_stage.cpp)
set_target_properties(scoria_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
set_source_files_properties(src/pack.cpp src/model.cpp PROPERTIES LANGUAGE HIP)
set_source_files_properties(src/model.cpp PROPERTIES COMPILE_OPTIONS -munsafe-fp-atomics)
target_include_directories(scoria_core PUBLIC src third_party /usr/local/cuda/include)
target_link_libraries(scoria_core PUBLIC hip::host /usr/local/cuda/lib64/libcudart.so /usr/local/cuda/lib64/libcublasLt.so /usr/local/cuda/lib64/libnvrtc.so cuda)

add_executable(scoria-info src/scoria_info.cpp)
set_source_files_properties(src/scoria_info.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(scoria-info PRIVATE scoria_core)

add_executable(test_moe tests/test_moe.cpp)
set_source_files_properties(tests/test_moe.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_moe PRIVATE scoria_core)

add_executable(test_gdn tests/test_gdn.cpp)
set_source_files_properties(tests/test_gdn.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_gdn PRIVATE scoria_core)

add_executable(test_qsa tests/test_qsa.cpp)
set_source_files_properties(tests/test_qsa.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_qsa PRIVATE scoria_core)

add_executable(test_gemv tests/test_gemv.cpp)
set_source_files_properties(tests/test_gemv.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(test_gemv PRIVATE scoria_core)

add_executable(test_hc tests/test_hc.cpp)
set_source_files_properties(tests/test_hc.cpp PROPERTIES LANGUAGE HIP)
target_compile_options(test_hc PRIVATE -munsafe-fp-atomics)
target_link_libraries(test_hc PRIVATE scoria_core)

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

add_executable(scoria-run src/scoria_run.cpp)
set_source_files_properties(src/scoria_run.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(scoria-run PRIVATE scoria_core)

add_executable(graph_overhead bench/graph_overhead.hip)
set_source_files_properties(bench/graph_overhead.hip PROPERTIES LANGUAGE HIP)
target_link_libraries(graph_overhead PRIVATE hip::host)

add_executable(moe_cold bench/moe_cold.cpp)
set_source_files_properties(bench/moe_cold.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(moe_cold PRIVATE scoria_core)

add_executable(dense_cold bench/dense_cold.cpp)
set_source_files_properties(bench/dense_cold.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(dense_cold PRIVATE scoria_core)

add_executable(gemv_m_bench bench/gemv_m_bench.hip)
set_source_files_properties(bench/gemv_m_bench.hip PROPERTIES LANGUAGE HIP)
target_link_libraries(gemv_m_bench PRIVATE hip::host)

add_executable(scoria-serve src/scoria_serve.cpp)
set_source_files_properties(src/scoria_serve.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(scoria-serve PRIVATE scoria_core)
