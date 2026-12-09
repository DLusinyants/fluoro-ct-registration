cmake_minimum_required(VERSION 3.14)
project(drr_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)

add_library(drr_native SHARED drr_native.cpp)
target_link_libraries(drr_native PRIVATE Threads::Threads)
set_target_properties(drr_native PROPERTIES CXX_VISIBILITY_PRESET hidden)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(drr_native PRIVATE -O3 -Wall -Wextra)
endif()

# Put the library next to the Python package so drrreg finds it automatically
# (single- and multi-config generators, e.g. Make/Ninja and Visual Studio).
set(PKG_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../drrreg)
set_target_properties(drr_native PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${PKG_DIR}
  RUNTIME_OUTPUT_DIRECTORY ${PKG_DIR})
foreach(cfg Debug Release RelWithDebInfo MinSizeRel)
  string(TOUPPER ${cfg} CFG)
  set_target_properties(drr_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY_${CFG} ${PKG_DIR}
    RUNTIME_OUTPUT_DIRECTORY_${CFG} ${PKG_DIR})
endforeach()

enable_testing()
add_executable(test_drr_native test_drr_native.cpp)
target_link_libraries(test_drr_native PRIVATE drr_native)
add_test(NAME test_drr_native COMMAND test_drr_native WORKING_DIRECTORY ${PKG_DIR})
