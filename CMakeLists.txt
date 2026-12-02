cmake_minimum_required(VERSION 3.24)

project(nnexec LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(nnexec src/main.cpp)

enable_testing()

include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.17.0
    GIT_SHALLOW TRUE
)

set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(googletest)

add_executable(nnexec_tests
    tests/unit/test_environment.cpp
)

target_link_libraries(nnexec_tests PRIVATE GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(nnexec_tests)