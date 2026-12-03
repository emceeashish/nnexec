cmake_minimum_required(VERSION 3.24)

project(nnexec LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(nnexec_core STATIC
    src/tensor.cpp
    src/tensor_io.cpp
    src/parser.cpp
    src/graph.cpp
    src/shape.cpp
    src/elementwise.cpp
    src/matmul.cpp
    src/softmax.cpp
    src/conv.cpp
    src/executor.cpp
)

target_include_directories(nnexec_core PUBLIC src)

if(MSVC)
    target_compile_options(nnexec_core PRIVATE /W4)
else()
    target_compile_options(nnexec_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(FetchContent)

FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
)

FetchContent_MakeAvailable(nlohmann_json)
target_link_libraries(nnexec_core PRIVATE nlohmann_json::nlohmann_json)

add_executable(nnexec src/main.cpp)
target_link_libraries(nnexec PRIVATE nnexec_core)

enable_testing()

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
    tests/unit/test_tensor.cpp
    tests/unit/test_tensor_io.cpp
    tests/unit/test_parser.cpp
    tests/unit/test_graph.cpp
    tests/unit/test_shape.cpp
    tests/unit/test_elementwise.cpp
    tests/unit/test_matmul.cpp
    tests/unit/test_softmax.cpp
    tests/unit/test_conv.cpp
)

target_link_libraries(nnexec_tests PRIVATE nnexec_core GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(nnexec_tests)

add_test(
    NAME ValidateCLI
    COMMAND "${CMAKE_COMMAND}"
            "-DNNEXEC=$<TARGET_FILE:nnexec>"
            "-DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/validate_cli_test"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/validate_cli.cmake"
)


add_test(
    NAME RunCLI
    COMMAND "${CMAKE_COMMAND}"
            "-DNNEXEC=$<TARGET_FILE:nnexec>"
            "-DFIXTURE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/matmul_small"
            "-DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/run_cli_test"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_cli.cmake"
)


add_executable(compare_tensors tests/compare_tensors.cpp)

function(add_model_test name expected_error)
    add_test(
        NAME "Model.${name}"
        COMMAND "${CMAKE_COMMAND}"
                "-DNNEXEC=$<TARGET_FILE:nnexec>"
                "-DCOMPARE=$<TARGET_FILE:compare_tensors>"
                "-DMODEL_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/${name}"
                "-DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/fixture_results/${name}"
                "-DEXPECTED_ERROR=${expected_error}"
                "-DOUTPUT_NAMES=${ARGN}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/model_fixture.cmake"
    )
endfunction()

add_model_test(branch_broadcast "" shifted y)
add_model_test(softmax_axis0 "" y)
add_model_test(conv_padded "" y)
add_model_test(invalid_cycle "blocked by a cycle")
add_model_test(invalid_shape "inner dimensions differ")