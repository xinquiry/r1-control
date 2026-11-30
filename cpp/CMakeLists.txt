cmake_minimum_required(VERSION 3.16)
project(r1_control_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(NOT DEFINED R1_SDK_DIR OR R1_SDK_DIR STREQUAL "")
  if(DEFINED ENV{R1_SDK_DIR})
    set(R1_SDK_DIR "$ENV{R1_SDK_DIR}")
  else()
    get_filename_component(R1_SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/r1-7a_sdk" ABSOLUTE)
  endif()
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  set(R1_ARCH "aarch64")
else()
  set(R1_ARCH "x86")
endif()

set(MOTOR_CONTROLLER_INCLUDE_DIR "${R1_SDK_DIR}/thirdparty/motor_controller/include")
set(MOTOR_CONTROLLER_LIB_DIR "${R1_SDK_DIR}/thirdparty/motor_controller/lib/${R1_ARCH}")

find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

find_library(MOTOR_CONTROLLER_LIB
  NAMES motor_controller
  PATHS "${MOTOR_CONTROLLER_LIB_DIR}"
  NO_DEFAULT_PATH
  REQUIRED
)

pybind11_add_module(_native MODULE bindings.cpp)

target_include_directories(_native PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${MOTOR_CONTROLLER_INCLUDE_DIR}"
)

target_link_libraries(_native PRIVATE
  "${MOTOR_CONTROLLER_LIB}"
  Threads::Threads
)

set_target_properties(_native PROPERTIES
  BUILD_RPATH "${MOTOR_CONTROLLER_LIB_DIR}"
  INSTALL_RPATH "${MOTOR_CONTROLLER_LIB_DIR}"
  BUILD_WITH_INSTALL_RPATH ON
)
