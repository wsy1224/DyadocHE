cmake_minimum_required(VERSION 3.20)
project(DyadocHE VERSION 1.0.0 LANGUAGES C CXX ASM)

include(CheckCXXSourceCompiles)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# FFT backend selection
# ---------------------------------------------------------------------------
set(DYADOCHE_FFT_BACKEND "AUTO" CACHE STRING
    "SPQLIOS FFT backend: AUTO, AVX512, AVX2, ACCELERATE, or PORTABLE")
set_property(CACHE DYADOCHE_FFT_BACKEND PROPERTY STRINGS
             AUTO AVX512 AVX2 ACCELERATE PORTABLE)

# Backwards-compatible legacy switch. Only consulted when
# DYADOCHE_FFT_BACKEND is AUTO: ON -> AVX512, OFF -> AVX2 (x86-64 Linux).
set(DYADOCHE_AVX512 "AUTO" CACHE STRING "AVX-512 SPQLIOS backend: AUTO, ON, or OFF")
set_property(CACHE DYADOCHE_AVX512 PROPERTY STRINGS AUTO ON OFF)

set(DYADOCHE_USE_AVX512 OFF)
set(DYADOCHE_USE_AVX2 OFF)
set(DYADOCHE_USE_ACCELERATE OFF)
set(DYADOCHE_USE_PORTABLE_FFT OFF)

set(DYADOCHE_IS_LINUX_X86_64 OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  set(DYADOCHE_IS_LINUX_X86_64 ON)
endif()

string(TOUPPER "${DYADOCHE_FFT_BACKEND}" DYADOCHE_FFT_BACKEND_REQUEST)
if(NOT DYADOCHE_FFT_BACKEND_REQUEST MATCHES "^(AUTO|AVX512|AVX2|ACCELERATE|PORTABLE)$")
  message(FATAL_ERROR
          "DYADOCHE_FFT_BACKEND must be one of AUTO, AVX512, AVX2, ACCELERATE, PORTABLE "
          "(got '${DYADOCHE_FFT_BACKEND}')")
endif()

string(TOUPPER "${DYADOCHE_AVX512}" DYADOCHE_AVX512_LEGACY)
if(NOT DYADOCHE_AVX512_LEGACY MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR
          "DYADOCHE_AVX512 must be one of AUTO, ON, OFF (got '${DYADOCHE_AVX512}')")
endif()

# Legacy mapping, only when the new option leaves the choice to us.
if(DYADOCHE_FFT_BACKEND_REQUEST STREQUAL "AUTO" AND
   NOT DYADOCHE_AVX512_LEGACY STREQUAL "AUTO")
  if(DYADOCHE_AVX512_LEGACY STREQUAL "ON")
    if(NOT DYADOCHE_IS_LINUX_X86_64)
      message(FATAL_ERROR
              "DYADOCHE_AVX512=ON requires an x86-64 Linux host "
              "(CMAKE_SYSTEM_NAME=${CMAKE_SYSTEM_NAME}, "
              "CMAKE_SYSTEM_PROCESSOR=${CMAKE_SYSTEM_PROCESSOR}); "
              "use DYADOCHE_FFT_BACKEND=PORTABLE or ACCELERATE instead")
    endif()
    set(DYADOCHE_FFT_BACKEND_REQUEST "AVX512")
  else()
    if(NOT DYADOCHE_IS_LINUX_X86_64)
      message(FATAL_ERROR
              "DYADOCHE_AVX512=OFF (AVX2 backend) requires an x86-64 Linux host "
              "(CMAKE_SYSTEM_NAME=${CMAKE_SYSTEM_NAME}, "
              "CMAKE_SYSTEM_PROCESSOR=${CMAKE_SYSTEM_PROCESSOR}); "
              "use DYADOCHE_FFT_BACKEND=PORTABLE or ACCELERATE instead")
    endif()
    set(DYADOCHE_FFT_BACKEND_REQUEST "AVX2")
  endif()
endif()

# AUTO resolution.
if(DYADOCHE_FFT_BACKEND_REQUEST STREQUAL "AUTO")
  if(APPLE)
    set(DYADOCHE_FFT_BACKEND_REQUEST "ACCELERATE")
  elseif(DYADOCHE_IS_LINUX_X86_64 AND NOT CMAKE_CROSSCOMPILING)
    set(CMAKE_REQUIRED_FLAGS "-march=native")
    check_cxx_source_compiles("
      #if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__) && defined(__FMA__)
      int main() { return 0; }
      #else
      #error no avx512
      #endif
    " DYADOCHE_HOST_HAS_AVX512)
    unset(CMAKE_REQUIRED_FLAGS)

    if(DYADOCHE_HOST_HAS_AVX512)
      set(DYADOCHE_FFT_BACKEND_REQUEST "AVX512")
    else()
      set(CMAKE_REQUIRED_FLAGS "-march=native")
      check_cxx_source_compiles("
        #if defined(__AVX2__) && defined(__FMA__)
        int main() { return 0; }
        #else
        #error no avx2
        #endif
      " DYADOCHE_HOST_HAS_AVX2)
      unset(CMAKE_REQUIRED_FLAGS)
      if(DYADOCHE_HOST_HAS_AVX2)
        set(DYADOCHE_FFT_BACKEND_REQUEST "AVX2")
      else()
        set(DYADOCHE_FFT_BACKEND_REQUEST "PORTABLE")
      endif()
    endif()
  else()
    # Linux ARM64, cross-compiling without an explicit backend, and anything else.
    set(DYADOCHE_FFT_BACKEND_REQUEST "PORTABLE")
  endif()
endif()

# Explicit selections are validated against the host platform.
if(DYADOCHE_FFT_BACKEND_REQUEST STREQUAL "ACCELERATE")
  if(NOT APPLE)
    message(FATAL_ERROR
            "DYADOCHE_FFT_BACKEND=ACCELERATE requires macOS (APPLE); "
            "use PORTABLE on this platform")
  endif()
  set(DYADOCHE_USE_ACCELERATE ON)
  set(DYADOCHE_FFT_BACKEND_NAME "spqlios-accelerate")
elseif(DYADOCHE_FFT_BACKEND_REQUEST STREQUAL "AVX512")
  if(NOT DYADOCHE_IS_LINUX_X86_64)
    message(FATAL_ERROR
            "DYADOCHE_FFT_BACKEND=AVX512 requires an x86-64 Linux host "
            "(CMAKE_SYSTEM_NAME=${CMAKE_SYSTEM_NAME}, "
            "CMAKE_SYSTEM_PROCESSOR=${CMAKE_SYSTEM_PROCESSOR})")
  endif()
  set(DYADOCHE_USE_AVX512 ON)
  set(DYADOCHE_FFT_BACKEND_NAME "spqlios-avx512")
elseif(DYADOCHE_FFT_BACKEND_REQUEST STREQUAL "AVX2")
  if(NOT DYADOCHE_IS_LINUX_X86_64)
    message(FATAL_ERROR
            "DYADOCHE_FFT_BACKEND=AVX2 requires an x86-64 Linux host "
            "(CMAKE_SYSTEM_NAME=${CMAKE_SYSTEM_NAME}, "
            "CMAKE_SYSTEM_PROCESSOR=${CMAKE_SYSTEM_PROCESSOR})")
  endif()
  set(DYADOCHE_USE_AVX2 ON)
  set(DYADOCHE_FFT_BACKEND_NAME "spqlios-avx2")
else()
  set(DYADOCHE_USE_PORTABLE_FFT ON)
  set(DYADOCHE_FFT_BACKEND_NAME "spqlios-portable")
endif()

message(STATUS "DyadocHE FFT backend: ${DYADOCHE_FFT_BACKEND_NAME} "
               "(requested: ${DYADOCHE_FFT_BACKEND}, resolved: ${DYADOCHE_FFT_BACKEND_REQUEST})")

# ---------------------------------------------------------------------------
# SPQLIOS FFT vendor / platform library
# ---------------------------------------------------------------------------
if(DYADOCHE_USE_ACCELERATE)
  find_library(DYADOCHE_ACCELERATE_LIB Accelerate REQUIRED)
  add_library(dyadoche_spqlios STATIC src/fft/spqlios_accelerate.cpp)
  target_include_directories(dyadoche_spqlios PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/spqlios")
  target_compile_features(dyadoche_spqlios PRIVATE cxx_std_20)
  target_link_libraries(dyadoche_spqlios PUBLIC "${DYADOCHE_ACCELERATE_LIB}")
elseif(DYADOCHE_USE_AVX512)
  add_library(dyadoche_spqlios STATIC
      third_party/spqlios/spqlios-alloc.c
      third_party/spqlios/spqlios-fft-impl-avx512.c
      third_party/spqlios/spqlios-fft-avx512.s
      third_party/spqlios/spqlios-ifft-avx512.s)
  target_include_directories(dyadoche_spqlios PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/spqlios")
  # The .s sources carry preprocessor directives (#if !__APPLE__), so they must
  # be assembled as assembler-with-cpp.
  target_compile_options(dyadoche_spqlios PRIVATE
      "$<$<COMPILE_LANGUAGE:ASM>:-x;assembler-with-cpp>"
      "$<$<COMPILE_LANGUAGE:C>:-O3;-mavx512f;-mavx512dq;-mavx512vl;-mfma>")
  target_link_libraries(dyadoche_spqlios PUBLIC m)
elseif(DYADOCHE_USE_AVX2)
  add_library(dyadoche_spqlios STATIC
      third_party/spqlios/spqlios-alloc.c
      third_party/spqlios/spqlios-fft-impl.c
      third_party/spqlios/spqlios-fft-fma.s
      third_party/spqlios/spqlios-ifft-fma.s)
  target_include_directories(dyadoche_spqlios PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/spqlios")
  # spqlios-fft-fma.s / spqlios-ifft-fma.s also use "#if !__APPLE__", so the
  # ASM language needs assembler-with-cpp exactly like the AVX-512 target.
  target_compile_options(dyadoche_spqlios PRIVATE
      "$<$<COMPILE_LANGUAGE:ASM>:-x;assembler-with-cpp>"
      "$<$<COMPILE_LANGUAGE:C>:-O3;-mavx2;-mfma>")
  target_link_libraries(dyadoche_spqlios PUBLIC m)
else()
  add_library(dyadoche_spqlios STATIC src/fft/spqlios_portable.cpp)
  target_include_directories(dyadoche_spqlios PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/spqlios")
  target_compile_features(dyadoche_spqlios PRIVATE cxx_std_20)
  if(NOT APPLE)
    target_link_libraries(dyadoche_spqlios PUBLIC m)
  endif()
endif()

# ---------------------------------------------------------------------------
# Core unified library
# ---------------------------------------------------------------------------
add_library(dyadoche_core STATIC
    src/core/centered_decomposition.cpp
    src/fft/fft_backend.cpp
    src/algebra/polynomial_mod2k.cpp
    src/algebra/crt_plan.cpp
    src/crypto/noise.cpp
    src/crypto/rlwe.cpp
    src/crypto/lwe.cpp
    src/crypto/rgsw.cpp
    src/crypto/ntru.cpp
    src/crypto/fast_kernels.cpp
    src/crypto/input_prep.cpp
    src/bootstrap/stage_plans.cpp
    src/bootstrap/rlwe_bootstrap.cpp
    src/bootstrap/ntru_bootstrap.cpp
    src/params/locked_params.cpp
)
add_library(dyadoche::core ALIAS dyadoche_core)

target_include_directories(dyadoche_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(dyadoche_core PUBLIC dyadoche_spqlios)
target_compile_features(dyadoche_core PUBLIC cxx_std_20)
target_compile_options(dyadoche_core PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(dyadoche_core PUBLIC
    DYADOCHE_FFT_BACKEND="${DYADOCHE_FFT_BACKEND_NAME}")

if(DYADOCHE_USE_AVX512)
  set(DYADOCHE_SIMD_FLAGS -mavx512f -mavx512dq -mavx512vl -mfma)
  target_compile_options(dyadoche_core PRIVATE ${DYADOCHE_SIMD_FLAGS})
  target_compile_definitions(dyadoche_core PUBLIC DYADOCHE_SPQLIOS_AVX512=1)
elseif(DYADOCHE_USE_AVX2)
  set(DYADOCHE_SIMD_FLAGS -mavx2 -mfma)
  target_compile_options(dyadoche_core PRIVATE ${DYADOCHE_SIMD_FLAGS})
elseif(DYADOCHE_USE_PORTABLE_FFT)
  # Portable builds must not depend on x86 SIMD flags or runtime dispatch.
  target_compile_definitions(dyadoche_core PUBLIC DYADOCHE_PORTABLE_BUILD=1)
endif()

# ---------------------------------------------------------------------------
# Unified benchmark CLI (RLWE & NTRU)
# ---------------------------------------------------------------------------
add_executable(main_bench src/main_bench.cpp)
target_link_libraries(main_bench PRIVATE dyadoche::core)
target_compile_options(main_bench PRIVATE -Wall -Wextra -Wpedantic)
if(DEFINED DYADOCHE_SIMD_FLAGS)
  target_compile_options(main_bench PRIVATE ${DYADOCHE_SIMD_FLAGS})
endif()
