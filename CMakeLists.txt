cmake_minimum_required(VERSION 3.21)
project(RadianceOpenCast VERSION 7.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type (Release required for static-stack HIP kernels)" FORCE)
endif()

option(OPENCAST_WITH_HIP "Build ROCm/HIP device kernels (gfx11/gfx12)" ON)
option(OPENCAST_BUILD_TAP "Build universal Protocol v4 OCRV GPU steering plugin (opencast_tap.so)" ON)
option(OPENCAST_BUILD_TESTS "Build standalone CTest unit tests" ON)
option(OPENCAST_BUILD_PROXY "Build standalone ocast-ttc-proxy sidecar binary" ON)
set(RADIANCE_SRC_DIR "" CACHE PATH "Path to Radiance source tree (fallback when find_package(radiance) is not used)")
set(OPENCAST_GPU_TARGETS "gfx1201" CACHE STRING "Semicolon-separated ROCm GPU targets (e.g. gfx1100;gfx1201)")

# 1. Locate Radiance ABI headers: prefer find_package(radiance), fall back to RADIANCE_SRC_DIR.
set(OPENCAST_USE_RAD_PLUGIN_MACRO OFF)
if(NOT RADIANCE_SRC_DIR)
  find_package(radiance QUIET)
  if(radiance_FOUND AND COMMAND rad_add_plugin)
    set(OPENCAST_USE_RAD_PLUGIN_MACRO ON)
  endif()
endif()

if(NOT OPENCAST_USE_RAD_PLUGIN_MACRO)
  if(NOT RADIANCE_SRC_DIR)
    message(FATAL_ERROR
      "RadianceOpenCast: pass -Dradiance_DIR=<installed radiance cmake dir> OR "
      "-DRADIANCE_SRC_DIR=<path to Radiance source tree or SDK root>.")
  endif()
  if(EXISTS "${RADIANCE_SRC_DIR}/abi/rad_abi.h")
    set(OPENCAST_ABI_INCLUDE_DIR "${RADIANCE_SRC_DIR}/abi")
  elseif(EXISTS "${RADIANCE_SRC_DIR}/include/radiance/rad_abi.h")
    set(OPENCAST_ABI_INCLUDE_DIR "${RADIANCE_SRC_DIR}/include/radiance")
  elseif(EXISTS "${RADIANCE_SRC_DIR}/rad_abi.h")
    set(OPENCAST_ABI_INCLUDE_DIR "${RADIANCE_SRC_DIR}")
  else()
    message(FATAL_ERROR
      "RadianceOpenCast: rad_abi.h not found under ${RADIANCE_SRC_DIR} "
      "(checked abi/, include/radiance/, and root).")
  endif()
endif()

# 2. Detect HIP toolchain when requested.
set(OPENCAST_HIP_ENABLED OFF)
if(OPENCAST_USE_RAD_PLUGIN_MACRO)
  if(RAD_HIP_FOUND AND OPENCAST_WITH_HIP)
    enable_language(HIP)
    rad_plugin_gpu_targets(OPENCAST_RAD_GPU_TARGETS "^gfx1[12]")
    if(OPENCAST_RAD_GPU_TARGETS)
      set(OPENCAST_HIP_ENABLED ON)
      set(OPENCAST_GPU_TARGETS "${OPENCAST_RAD_GPU_TARGETS}")
    endif()
  endif()
  rad_plugin_defaults()
elseif(OPENCAST_WITH_HIP)
  include(CheckLanguage)
  check_language(HIP)
  if(CMAKE_HIP_COMPILER)
    enable_language(HIP)
    set(OPENCAST_HIP_ENABLED ON)
  else()
    message(STATUS "RadianceOpenCast: HIP compiler not found -- building host-only plugin")
  endif()
endif()

set(OPENCAST_COMMON_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/src/ocast_loader.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/ocast_ttc_gateway.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/opencast_host.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/opencast_plugin.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/exports.cpp
)

# 3. Build the Radiance ABI-49 kernel plugin shared module `opencast.so`.
if(OPENCAST_USE_RAD_PLUGIN_MACRO)
  if(OPENCAST_HIP_ENABLED)
    string(JOIN "," OPENCAST_BUILD_TARGET ${OPENCAST_GPU_TARGETS})
    rad_add_plugin(opencast kernels
      SOURCES ${OPENCAST_COMMON_SOURCES}
      HIP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/opencast_hip.hip
      GPU_TARGETS ${OPENCAST_GPU_TARGETS})
    target_compile_definitions(opencast PRIVATE
      OCAST_WITH_HIP=1
      OPENCAST_HAVE_HIP=1
      OPENCAST_BUILD_TARGET="${OPENCAST_BUILD_TARGET}")
  else()
    rad_add_plugin(opencast kernels SOURCES ${OPENCAST_COMMON_SOURCES})
    target_compile_definitions(opencast PRIVATE OPENCAST_BUILD_TARGET="host")
  endif()
  target_include_directories(opencast PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(opencast PRIVATE Threads::Threads)
  target_compile_options(opencast PRIVATE -ffp-contract=off)
else()
  if(OPENCAST_HIP_ENABLED)
    add_library(opencast MODULE ${OPENCAST_COMMON_SOURCES} ${CMAKE_CURRENT_SOURCE_DIR}/src/opencast_hip.hip)
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/opencast_hip.hip PROPERTIES LANGUAGE HIP)
    set_target_properties(opencast PROPERTIES
      PREFIX ""
      POSITION_INDEPENDENT_CODE ON
      HIP_ARCHITECTURES "${OPENCAST_GPU_TARGETS}"
      HIP_STANDARD 17
      HIP_STANDARD_REQUIRED ON)
    string(JOIN "," OPENCAST_BUILD_TARGET ${OPENCAST_GPU_TARGETS})
    target_compile_definitions(opencast PRIVATE
      OCAST_WITH_HIP=1
      OPENCAST_HAVE_HIP=1
      OPENCAST_BUILD_TARGET="${OPENCAST_BUILD_TARGET}")
    if(NOT GPU_TARGETS)
      set(GPU_TARGETS "${OPENCAST_GPU_TARGETS}")
    endif()
    find_package(hip QUIET PATHS /opt/rocm /opt/rocm/lib/cmake/hip)
    if(TARGET hip::host)
      target_link_libraries(opencast PRIVATE hip::host)
    endif()
    # Stock Radiance 2.7.0 core/device/aql_code.cpp requires uncompressed HIP fat binaries.
    target_compile_options(opencast PRIVATE $<$<COMPILE_LANGUAGE:HIP>:--no-offload-compress>)
    target_link_options(opencast PRIVATE $<$<LINK_LANGUAGE:HIP>:--no-offload-compress>)
  else()
    add_library(opencast MODULE ${OPENCAST_COMMON_SOURCES})
    set_target_properties(opencast PROPERTIES
      PREFIX ""
      POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(opencast PRIVATE OPENCAST_BUILD_TARGET="host")
  endif()
  target_include_directories(opencast PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OPENCAST_ABI_INCLUDE_DIR})
  target_link_libraries(opencast PRIVATE Threads::Threads)
  target_compile_options(opencast PRIVATE -ffp-contract=off -Wall -Wextra)
endif()

# 3b. Build the Protocol v4 OCRV kernel-wrapping plugin `opencast_tap.so` (HIP).
if(OPENCAST_HIP_ENABLED AND OPENCAST_BUILD_TAP)
  if(NOT TARGET hip::host)
    find_package(hip QUIET PATHS /opt/rocm /opt/rocm/lib/cmake/hip)
  endif()
  add_library(opencast_tap MODULE ${CMAKE_CURRENT_SOURCE_DIR}/src/opencast_tap_v4.hip)
  set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/opencast_tap_v4.hip PROPERTIES LANGUAGE HIP)
  set_target_properties(opencast_tap PROPERTIES
    PREFIX ""
    POSITION_INDEPENDENT_CODE ON
    HIP_ARCHITECTURES "${OPENCAST_GPU_TARGETS}"
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON)
  if(OPENCAST_USE_RAD_PLUGIN_MACRO)
    target_link_libraries(opencast_tap PRIVATE rad_abi Threads::Threads ${CMAKE_DL_LIBS})
  else()
    target_include_directories(opencast_tap PRIVATE ${OPENCAST_ABI_INCLUDE_DIR})
    target_link_libraries(opencast_tap PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  endif()
  target_include_directories(opencast_tap PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  if(TARGET hip::host)
    target_link_libraries(opencast_tap PRIVATE hip::host)
  endif()
  target_compile_options(opencast_tap PRIVATE
    -ffp-contract=off
    $<$<COMPILE_LANGUAGE:HIP>:--no-offload-compress>)
  target_link_options(opencast_tap PRIVATE $<$<LINK_LANGUAGE:HIP>:--no-offload-compress>)
elseif(OPENCAST_BUILD_TAP)
  message(STATUS "RadianceOpenCast: skipping opencast_tap.so (requires ROCm/HIP compiler; building host opencast.so + ocast-ttc-proxy)")
endif()

# 4. Standalone sidecar Gateway binary `ocast-ttc-proxy` (v7 Live System-1 + Classic Multi-Stream TTC).
if(OPENCAST_BUILD_PROXY)
  add_executable(ocast-ttc-proxy
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/ocast_ttc_proxy.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ocast_loader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ocast_ttc_gateway.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ocast_v7_gateway.cpp
  )
  target_include_directories(ocast-ttc-proxy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(ocast-ttc-proxy PRIVATE Threads::Threads)
  target_compile_options(ocast-ttc-proxy PRIVATE -Wall -Wextra)
endif()

# 5. Standalone unit test binary (host-only + dlopen ABI-49/50 check on opencast.so).
if(OPENCAST_BUILD_TESTS)
  enable_testing()
  add_executable(ocast_plugin_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/ocast_plugin_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ocast_loader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ocast_ttc_gateway.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ocast_v7_gateway.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/opencast_host.cpp
  )
  target_include_directories(ocast_plugin_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  if(OPENCAST_USE_RAD_PLUGIN_MACRO)
    target_link_libraries(ocast_plugin_test PRIVATE rad_abi Threads::Threads ${CMAKE_DL_LIBS})
  else()
    target_include_directories(ocast_plugin_test PRIVATE ${OPENCAST_ABI_INCLUDE_DIR})
    target_link_libraries(ocast_plugin_test PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  endif()
  target_compile_definitions(ocast_plugin_test PRIVATE
    OPENCAST_PLUGIN_SO="$<TARGET_FILE:opencast>"
    OPENCAST_PLUGIN_HAS_HIP=$<BOOL:${OPENCAST_HIP_ENABLED}>)
  target_compile_options(ocast_plugin_test PRIVATE -ffp-contract=off)
  add_dependencies(ocast_plugin_test opencast)
  add_test(NAME ocast_plugin_test COMMAND ocast_plugin_test)

  add_executable(ocast_dynamic_heads_test tests/ocast_dynamic_heads_test.cpp)
  target_include_directories(ocast_dynamic_heads_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_options(ocast_dynamic_heads_test PRIVATE -ffp-contract=off -Wall -Wextra)
  add_test(NAME ocast_dynamic_heads_test COMMAND ocast_dynamic_heads_test)

  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(
      NAME ocast_cli_test
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ocast_cli.py -v
    )
  endif()
endif()
