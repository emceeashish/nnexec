set(model "${MODEL_DIR}/model.json")

if(NOT "${EXPECTED_ERROR}" STREQUAL "")
    execute_process(
        COMMAND "${NNEXEC}" validate
                --model "${model}"
                --data-dir "${MODEL_DIR}"
        RESULT_VARIABLE result
        OUTPUT_VARIABLE output
        ERROR_VARIABLE diagnostic
    )

    if(NOT "${result}" STREQUAL "2")
        message(FATAL_ERROR "Expected exit 2, got ${result}: ${diagnostic}")
    endif()

    if(NOT "${output}" STREQUAL "")
        message(FATAL_ERROR "Unexpected stdout: ${output}")
    endif()

    string(REGEX REPLACE "\r?\n$" "" diagnostic "${diagnostic}")
    string(FIND "${diagnostic}" "${EXPECTED_ERROR}" position)

    if(position EQUAL -1 OR diagnostic MATCHES "[\r\n]")
        message(FATAL_ERROR "Unexpected diagnostic: ${diagnostic}")
    endif()

    return()
endif()

file(MAKE_DIRECTORY "${TEST_DIR}")

set(bindings)
foreach(name IN LISTS OUTPUT_NAMES)
    set(actual "${TEST_DIR}/${name}.bin")
    file(REMOVE "${actual}")
    list(APPEND bindings --output "${name}=${actual}")
endforeach()

execute_process(
    COMMAND "${NNEXEC}" run
            --model "${model}"
            --data-dir "${MODEL_DIR}"
            --input "x=${MODEL_DIR}/x.bin"
            ${bindings}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE diagnostic
)

if(NOT "${result}" STREQUAL "0")
    message(FATAL_ERROR "Run failed with ${result}: ${diagnostic}")
endif()

if(NOT "${output}" STREQUAL "")
    message(FATAL_ERROR "Unexpected stdout: ${output}")
endif()

foreach(name IN LISTS OUTPUT_NAMES)
    execute_process(
        COMMAND "${COMPARE}"
                "${TEST_DIR}/${name}.bin"
                "${MODEL_DIR}/expected_${name}.bin"
        RESULT_VARIABLE result
        ERROR_VARIABLE diagnostic
    )

    if(NOT "${result}" STREQUAL "0")
        message(FATAL_ERROR "Output ${name}: ${diagnostic}")
    endif()
endforeach()