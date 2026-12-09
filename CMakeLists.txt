cmake_minimum_required(VERSION 3.21)
project(scoria LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_ARCHITECTURES gfx1100)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(hip REQUIRED)

add_library(scoria_core STATIC src/pack.cpp)
set_source_files_properties(src/pack.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(scoria_core PUBLIC src third_party)
target_link_libraries(scoria_core PUBLIC hip::host)

add_executable(scoria-info src/scoria_info.cpp)
set_source_files_properties(src/scoria_info.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(scoria-info PRIVATE scoria_core)
