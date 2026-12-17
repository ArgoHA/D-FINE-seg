cmake_minimum_required(VERSION 3.22)
# CUDA architecture: a build for one arch does NOT run on an older one (the embedded PTX only
# JITs forward), so build for the GPU that will run it. Default: the GPU of the build machine
# (CMake >= 3.24 "native", else nvidia-smi or a Jetson's device tree). Override:
# -DCMAKE_CUDA_ARCHITECTURES=87 or CUDAARCHS=87 (Jetson Orin), 89 (Ada), 86 (Ampere), 120 (RTX 50xx).
if(NOT CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(CMAKE_CUDA_ARCHITECTURES native)
  else()
    execute_process(COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
      OUTPUT_VARIABLE _cc OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _rc ERROR_QUIET)
    string(REGEX MATCH "^[0-9]+\\.[0-9]+" _cc "${_cc}")
    if(_rc EQUAL 0 AND _cc)
      string(REPLACE "." "" _cc "${_cc}")
    elseif(EXISTS /proc/device-tree/compatible)  # Jetson without nvidia-smi
      file(STRINGS /proc/device-tree/compatible _dt)
      if(_dt MATCHES "tegra234")
        set(_cc 87)  # Orin
      elseif(_dt MATCHES "tegra194")
        set(_cc 72)  # Xavier
      else()
        set(_cc "")
      endif()
    else()
      set(_cc "")
    endif()
    if(NOT _cc)
      message(FATAL_ERROR "No GPU found to build for: pass -DCMAKE_CUDA_ARCHITECTURES=<arch>")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES ${_cc})
  endif()
endif()
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
  find_program(DFINE_SEG_NVCC nvcc)  # the one on the PATH wins
  if(NOT DFINE_SEG_NVCC AND EXISTS /usr/local/cuda/bin/nvcc)
    set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)  # JetPack does not put nvcc on the PATH
  endif()
endif()
project(dfine_seg VERSION 0.9.2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
# One shared cudart for the library and its users: streams and events cross the API.
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
option(DFINE_SEG_BUILD_VIDEO "Build the NVDEC/NVENC end-to-end video app (needs ffmpeg dev libs)" OFF)
option(DFINE_SEG_BUILD_EXAMPLES "Build the example consumers" ON)
set(DFINE_SEG_LINUX FALSE)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(DFINE_SEG_LINUX TRUE)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# TensorRT runtime: the repo venv's wheel, so the binary runs the exact version that built the
# engines, else the system install (JetPack). The wheel ships no headers, so the first configure
# downloads that version's from its NVIDIA/TensorRT tag into the build dir; with a system
# runtime, the system package's. -DTRT_INCLUDE_DIR / -DTRT_LIB_DIR override both (README).
set(TRT_SITE ${CMAKE_CURRENT_SOURCE_DIR}/../.venv/lib/python3.*/site-packages)
file(GLOB TRT_VENV_DIRS ${TRT_SITE}/tensorrt_libs)
file(GLOB TRT_VENV_LIB ${TRT_SITE}/tensorrt_libs/libnvinfer.so.*)
if(NOT TRT_INCLUDE_DIR)
  if(TRT_VENV_LIB AND NOT TRT_LIB_DIR)
    file(GLOB TRT_VENV_DIST ${TRT_SITE}/tensorrt_cu*_libs-*.dist-info)
    if(NOT TRT_VENV_DIST MATCHES "_libs-([0-9]+)\\.([0-9]+)\\.")
      message(FATAL_ERROR "No TensorRT version in ${TRT_SITE}: pass -DTRT_INCLUDE_DIR=<dir>.")
    endif()
    set(TRT_TAG v${CMAKE_MATCH_1}.${CMAKE_MATCH_2})  # 11.5.0.63 -> v11.5
    set(TRT_INCLUDE_DIR ${CMAKE_BINARY_DIR}/tensorrt-${TRT_TAG}/include)
    # NvInfer.h and the headers it includes: the core only loads engines
    foreach(h NvInfer NvInferImpl NvInferLegacyDims NvInferPluginBase NvInferRuntime
        NvInferRuntimeBase NvInferRuntimeCommon NvInferRuntimePlugin NvInferVersion)
      set(url https://raw.githubusercontent.com/NVIDIA/TensorRT/${TRT_TAG}/include/${h}.h)
      if(NOT EXISTS ${TRT_INCLUDE_DIR}/${h}.h)
        file(DOWNLOAD ${url} ${TRT_INCLUDE_DIR}/${h}.h.part STATUS status TLS_VERIFY ON)
        list(GET status 0 code)
        list(GET status 1 err)
        if(code)
          message(FATAL_ERROR "Could not download ${url}: ${err}. Offline? Pass that "
            "version's headers: -DTRT_INCLUDE_DIR=<dir> (cpp/README.md).")
        endif()
        file(RENAME ${TRT_INCLUDE_DIR}/${h}.h.part ${TRT_INCLUDE_DIR}/${h}.h)
      endif()
    endforeach()
  else()
    find_path(TRT_INCLUDE_DIR NvInfer.h
      PATHS /usr/include/x86_64-linux-gnu /usr/include/aarch64-linux-gnu /usr/include REQUIRED)
  endif()
endif()
# TRT_MAJOR_ENTERPRISE since 10.11, NV_TENSORRT_MAJOR before (JetPack 6 ships 10.3)
file(STRINGS ${TRT_INCLUDE_DIR}/NvInferVersion.h TRT_MAJOR
  REGEX "#define (TRT_MAJOR_ENTERPRISE|NV_TENSORRT_MAJOR) +[0-9]+")
string(REGEX MATCH "[0-9]+" TRT_MAJOR "${TRT_MAJOR}")
if(NOT TRT_MAJOR)
  message(FATAL_ERROR "No TensorRT major version in ${TRT_INCLUDE_DIR}/NvInferVersion.h")
endif()
if(TRT_VENV_LIB AND NOT TRT_LIB_DIR AND NOT TRT_VENV_LIB MATCHES "libnvinfer\\.so\\.${TRT_MAJOR}$")
  # else a system runtime of the headers' version links fine and then rejects the venv's engines
  message(FATAL_ERROR "${TRT_INCLUDE_DIR} has TensorRT ${TRT_MAJOR} headers, the venv has "
    "${TRT_VENV_LIB}. Delete cpp/build if it was configured for another TensorRT, else pass "
    "that version's headers: -DTRT_INCLUDE_DIR=<dir> (cpp/README.md).")
endif()
find_library(TRT_LIB NAMES libnvinfer.so.${TRT_MAJOR} HINTS ${TRT_LIB_DIR} ${TRT_VENV_DIRS} REQUIRED)
message(STATUS "TensorRT ${TRT_MAJOR}: ${TRT_INCLUDE_DIR}, ${TRT_LIB}")
get_filename_component(TRT_LIB_DIR_RESOLVED ${TRT_LIB} DIRECTORY)

# ---- core: engine + task kernels. No video codecs, no drawing. -------------------------------
add_library(dfine_seg SHARED
  src/core/api.cpp src/core/engine.cpp src/core/kernels_core.cu)
add_library(dfine_seg::dfine_seg ALIAS dfine_seg)
target_include_directories(dfine_seg
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
  PRIVATE src/core)
target_include_directories(dfine_seg SYSTEM PRIVATE ${TRT_INCLUDE_DIR})
# TensorRT stays private: dfine_seg.h needs only the CUDA runtime.
target_link_libraries(dfine_seg PUBLIC CUDA::cudart PRIVATE ${TRT_LIB})
target_compile_options(dfine_seg PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O2>
  # no fast-math, no other contraction flags: the kernels are bit-exact with torch / OpenCV
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>)
set_target_properties(dfine_seg PROPERTIES
  BUILD_RPATH "${TRT_LIB_DIR_RESOLVED};${CUDAToolkit_LIBRARY_DIR}"
  INSTALL_RPATH "$ORIGIN;${TRT_LIB_DIR_RESOLVED};${CUDAToolkit_LIBRARY_DIR}"
  VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})
set(DFINE_SEG_TARGETS dfine_seg)

# ---- capture: V4L2 YUYV into caller buffers (Linux; no CUDA) ------------------------------------
if(DFINE_SEG_LINUX)
  add_library(dfine_seg_v4l2 SHARED src/capture/v4l2_camera.cpp)
  add_library(dfine_seg::v4l2 ALIAS dfine_seg_v4l2)
  target_include_directories(dfine_seg_v4l2
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
  target_compile_options(dfine_seg_v4l2 PRIVATE -Wall -Wextra -O2)
  set_target_properties(dfine_seg_v4l2 PROPERTIES EXPORT_NAME v4l2)
  list(APPEND DFINE_SEG_TARGETS dfine_seg_v4l2)

  # camera -> models, end to end: the reference consumer (README "dfine_seg_cam")
  add_executable(dfine_seg_cam apps/dfine_seg_cam.cpp)
  target_link_libraries(dfine_seg_cam PRIVATE dfine_seg dfine_seg_v4l2)
  target_compile_options(dfine_seg_cam PRIVATE -Wall -Wextra -O2)
  set_target_properties(dfine_seg_cam PROPERTIES
    BUILD_RPATH "${TRT_LIB_DIR_RESOLVED};${CUDAToolkit_LIBRARY_DIR}"
    INSTALL_RPATH "$ORIGIN/../lib;${TRT_LIB_DIR_RESOLVED};${CUDAToolkit_LIBRARY_DIR}")
  list(APPEND DFINE_SEG_TARGETS dfine_seg_cam)
endif()

# ---- video: NVDEC -> core -> overlay -> NVENC. NVENC is absent on some Jetsons (Orin Nano),
# which is why this is a separate, optional target rather than the only way to use the model.
if(DFINE_SEG_BUILD_VIDEO)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(AV REQUIRED IMPORTED_TARGET libavformat libavcodec libavutil)
  # A consumer of the public API (dfine_seg.h / dfine_seg.hpp) like dfine_seg_cam: no core sources,
  # no TensorRT. CUDA::cuda_driver is for its own NVDEC / NVENC contexts.
  add_executable(dfine_seg_e2e
    src/video/main.cpp src/video/nvdec.cpp src/video/nvenc.cpp src/video/kernels_video.cu)
  target_include_directories(dfine_seg_e2e PRIVATE src/video)
  target_include_directories(dfine_seg_e2e SYSTEM PRIVATE third_party)
  target_link_libraries(dfine_seg_e2e PRIVATE
    dfine_seg CUDA::cudart CUDA::cuda_driver PkgConfig::AV Threads::Threads ${CMAKE_DL_LIBS})
  target_compile_options(dfine_seg_e2e PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O2>)
  set_target_properties(dfine_seg_e2e PROPERTIES
    BUILD_RPATH "${TRT_LIB_DIR_RESOLVED};${CUDAToolkit_LIBRARY_DIR}")
endif()

if(DFINE_SEG_BUILD_EXAMPLES)
  foreach(ex detect bench)
    add_executable(dfine_seg_${ex} examples/${ex}.cpp)
    target_link_libraries(dfine_seg_${ex} PRIVATE dfine_seg Threads::Threads)
    set_target_properties(dfine_seg_${ex} PROPERTIES
      BUILD_RPATH "${TRT_LIB_DIR_RESOLVED};${CUDAToolkit_LIBRARY_DIR}")
  endforeach()
  set_target_properties(dfine_seg_detect PROPERTIES OUTPUT_NAME dfine_seg_example)
endif()


# ---- install: find_package(dfine_seg) gives dfine_seg::dfine_seg (+ dfine_seg::v4l2 on Linux) --
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
install(TARGETS ${DFINE_SEG_TARGETS} EXPORT dfine_segTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/dfine_seg.h include/dfine_seg.hpp include/dfine_seg_v4l2.hpp
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT dfine_segTargets NAMESPACE dfine_seg:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dfine_seg)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/dfine_segConfig.cmake.in [=[
@PACKAGE_INIT@
include(CMakeFindDependencyMacro)
find_dependency(CUDAToolkit)
include("${CMAKE_CURRENT_LIST_DIR}/dfine_segTargets.cmake")
]=])
configure_package_config_file(${CMAKE_CURRENT_BINARY_DIR}/dfine_segConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/dfine_segConfig.cmake INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dfine_seg)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/dfine_segConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/dfine_segConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/dfine_segConfigVersion.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dfine_seg)
