# Nawat - a from-scratch LLM inference engine
# Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
# Licensed under the MIT License. See LICENSE in the project root.

cmake_minimum_required(VERSION 3.20)
project(nawat VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(NAWAT_AVX2 "Build the AVX2/FMA kernels (selected at run time)" ON)
option(NAWAT_NATIVE "Optimise the whole build for this machine (-march=native)" OFF)
option(NAWAT_TESTS "Build and register the tests" ON)

find_package(Threads REQUIRED)

add_library(nawat_core STATIC
  src/engine.cpp
  src/kernels.cpp
  src/model.cpp
  src/platform.cpp
  src/sampler.cpp
  src/threadpool.cpp
  src/tokenizer.cpp
)
target_include_directories(nawat_core PUBLIC src)
target_link_libraries(nawat_core PUBLIC Threads::Threads)

if(MSVC)
  target_compile_options(nawat_core PUBLIC /W4 /utf-8 /permissive-)
  target_compile_definitions(nawat_core PUBLIC _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(nawat_core PUBLIC -Wall -Wextra)
  if(NAWAT_NATIVE)
    target_compile_options(nawat_core PUBLIC -march=native)
  endif()
endif()
if(WIN32)
  target_link_libraries(nawat_core PUBLIC psapi shell32)
endif()

# The AVX2 kernels live in their own translation unit so only they are built
# with AVX2 enabled; everything else stays baseline x86-64.
if(NAWAT_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i.86|x86)$")
  target_sources(nawat_core PRIVATE src/kernels_avx2.cpp)
  target_compile_definitions(nawat_core PRIVATE NAWAT_HAVE_AVX2=1)
  if(MSVC)
    set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
  message(STATUS "nawat: AVX2 kernels enabled (run-time dispatch)")
else()
  message(STATUS "nawat: scalar kernels only")
endif()

add_executable(nawat src/main.cpp)
target_link_libraries(nawat PRIVATE nawat_core)

if(NAWAT_TESTS)
  enable_testing()
  add_executable(nawat_tests tests/test_main.cpp)
  target_link_libraries(nawat_tests PRIVATE nawat_core)
  add_test(NAME unit COMMAND nawat_tests)

  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_FOUND)
    add_test(NAME end_to_end
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/run_tests.py
              --nawat $<TARGET_FILE:nawat> --work-dir ${CMAKE_BINARY_DIR}/test-work)
    set_tests_properties(end_to_end PROPERTIES TIMEOUT 900)
  endif()
endif()
