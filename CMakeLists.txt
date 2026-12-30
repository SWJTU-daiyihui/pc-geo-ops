cmake_minimum_required(VERSION 3.18)

if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
    cmake_policy(SET CMP0135 NEW)
endif()

project(pc_geo_ops VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(PC_GEO_OPS_BUILD_PYTHON "Build PyBind11 Python extension module" ON)
option(PC_GEO_OPS_BUILD_TESTS "Build C++17 GoogleTest unit test suite" OFF)
option(PC_GEO_OPS_REQUIRE_OPENMP "Require OpenMP multi-threading support" ON)
option(PC_GEO_OPS_MARCH_NATIVE "Enable -march=native on GCC/Clang for local benchmark builds" OFF)

# ------------------------------------------------------------------------------
# Dependencies (Zero PCL; strictly Eigen3 + OpenMP + optional PyBind11 / GTest)
# ------------------------------------------------------------------------------
if(PC_GEO_OPS_REQUIRE_OPENMP)
    find_package(OpenMP REQUIRED)
else()
    find_package(OpenMP QUIET)
endif()

find_package(Eigen3 3.3 QUIET NO_MODULE)

if(NOT TARGET Eigen3::Eigen)
    set(_pc_geo_ops_eigen_hints "")
    if(DEFINED ENV{EIGEN3_INCLUDE_DIR} AND NOT "$ENV{EIGEN3_INCLUDE_DIR}" STREQUAL "")
        list(APPEND _pc_geo_ops_eigen_hints "$ENV{EIGEN3_INCLUDE_DIR}")
    endif()
    list(APPEND _pc_geo_ops_eigen_hints
        "/usr/include/eigen3"
        "/usr/local/include/eigen3"
    )
    foreach(_hint IN LISTS _pc_geo_ops_eigen_hints)
        if(EXISTS "${_hint}/Eigen/Core")
            message(STATUS "Found Eigen3 headers at ${_hint}")
            add_library(Eigen3::Eigen INTERFACE IMPORTED)
            set_target_properties(Eigen3::Eigen PROPERTIES
                INTERFACE_INCLUDE_DIRECTORIES "${_hint}"
            )
            break()
        endif()
    endforeach()
endif()

if(NOT TARGET Eigen3::Eigen)
    message(STATUS "Eigen3 not found locally; fetching Eigen 3.4.0 via FetchContent...")
    include(FetchContent)
    set(_saved_build_testing "${BUILD_TESTING}")
    set(BUILD_TESTING OFF CACHE BOOL "Disable Eigen tests" FORCE)
    set(EIGEN_BUILD_DOC OFF CACHE BOOL "Disable Eigen docs" FORCE)
    set(EIGEN_BUILD_TESTING OFF CACHE BOOL "Disable Eigen testing" FORCE)
    set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "Disable Eigen pkg-config" FORCE)

    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.28")
        FetchContent_Declare(
            eigen3_fetch
            URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
            EXCLUDE_FROM_ALL
        )
        FetchContent_MakeAvailable(eigen3_fetch)
    else()
        FetchContent_Declare(
            eigen3_fetch
            URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
        )
        FetchContent_GetProperties(eigen3_fetch)
        if(NOT eigen3_fetch_POPULATED)
            FetchContent_Populate(eigen3_fetch)
            add_subdirectory(${eigen3_fetch_SOURCE_DIR} ${eigen3_fetch_BINARY_DIR} EXCLUDE_FROM_ALL)
        endif()
    endif()

    if(NOT TARGET Eigen3::Eigen)
        add_library(Eigen3::Eigen INTERFACE IMPORTED)
        set_target_properties(Eigen3::Eigen PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${eigen3_fetch_SOURCE_DIR}"
        )
    endif()

    set(BUILD_TESTING "${_saved_build_testing}" CACHE BOOL "Build testing" FORCE)
endif()

# ------------------------------------------------------------------------------
# Core C++17 Static Library
# ------------------------------------------------------------------------------
add_library(pc_geo_ops_core STATIC
    src/voxel_hash.cpp
    src/neighborhood.cpp
    src/csf_dem.cpp
    src/icp.cpp
)

target_include_directories(pc_geo_ops_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(pc_geo_ops_core PUBLIC Eigen3::Eigen)
if(OpenMP_CXX_FOUND)
    target_link_libraries(pc_geo_ops_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if(MSVC)
    target_compile_options(pc_geo_ops_core PUBLIC
        /EHsc
        /bigobj
        $<$<NOT:$<CONFIG:Debug>>:/O2>
        $<$<NOT:$<CONFIG:Debug>>:/DNDEBUG>
    )
else()
    target_compile_options(pc_geo_ops_core PUBLIC
        $<$<NOT:$<CONFIG:Debug>>:-O3>
        $<$<NOT:$<CONFIG:Debug>>:-DNDEBUG>
    )
    if(PC_GEO_OPS_MARCH_NATIVE)
        target_compile_options(pc_geo_ops_core PUBLIC -march=native)
    endif()
endif()

# ------------------------------------------------------------------------------
# PyBind11 Zero-Copy NumPy Extension Module
# ------------------------------------------------------------------------------
if(PC_GEO_OPS_BUILD_PYTHON)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_pc_geo_ops MODULE python/bindings.cpp)
    target_link_libraries(_pc_geo_ops PRIVATE pc_geo_ops_core)

    install(TARGETS _pc_geo_ops
        LIBRARY DESTINATION pc_geo_ops
        RUNTIME DESTINATION pc_geo_ops
    )
endif()

# ------------------------------------------------------------------------------
# C++17 GoogleTest Suite
# ------------------------------------------------------------------------------
if(PC_GEO_OPS_BUILD_TESTS)
    enable_testing()
    find_package(GTest QUIET)

    if(NOT TARGET GTest::gtest_main)
        message(STATUS "GTest::gtest_main not found locally; fetching GoogleTest v1.14.0...")
        include(FetchContent)
        set(gtest_force_shared_crt ON CACHE BOOL "Use shared (DLL) run-time lib on Windows" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "Disable installation of googletest" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "Disable building gmock" FORCE)

        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.28")
            FetchContent_Declare(
                googletest
                URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
                EXCLUDE_FROM_ALL
            )
            FetchContent_MakeAvailable(googletest)
        else()
            FetchContent_Declare(
                googletest
                URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
            )
            FetchContent_GetProperties(googletest)
            if(NOT googletest_POPULATED)
                FetchContent_Populate(googletest)
                add_subdirectory(${googletest_SOURCE_DIR} ${googletest_BINARY_DIR} EXCLUDE_FROM_ALL)
            endif()
        endif()
    endif()

    add_executable(test_pc_geo_ops_cpp tests/cpp/test_ops.cpp)
    target_link_libraries(test_pc_geo_ops_cpp PRIVATE
        pc_geo_ops_core
        GTest::gtest_main
        GTest::gtest
    )
    add_test(NAME test_pc_geo_ops_cpp COMMAND test_pc_geo_ops_cpp)
endif()
