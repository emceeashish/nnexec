if(NOT DEFINED TEST_DIR OR TEST_DIR STREQUAL "")
    message(FATAL_ERROR "Pass -DTEST_DIR=<test-directory>")
endif()

file(MAKE_DIRECTORY "${TEST_DIR}")

set(model "${FIXTURE_DIR}/model.json")
set(input "${FIXTURE_DIR}/x.bin")
set(expected "${FIXTURE_DIR}/expected_y.bin")
set(actual "${TEST_DIR}/actual_y.bin")

function(check_run expected_code expected_text)
    execute_process(
        COMMAND "${NNEXEC}" run --model "${model}" ${ARGN}
        RESULT_VARIABLE code
        OUTPUT_VARIABLE output
        ERROR_VARIABLE diagnostic
    )

    if(NOT "${code}" STREQUAL "${expected_code}")
        message(FATAL_ERROR
            "Expected exit ${expected_code}, got ${code}. stderr: ${diagnostic}")
    endif()

    if(NOT "${output}" STREQUAL "")
        message(FATAL_ERROR "Unexpected stdout: ${output}")
    endif()

    if(NOT "${expected_text}" STREQUAL "")
        string(FIND "${diagnostic}" "${expected_text}" position)

        if(position EQUAL -1)
            message(FATAL_ERROR
                "Missing '${expected_text}' in stderr: ${diagnostic}")
        endif()
    endif()
endfunction()

file(REMOVE "${actual}")

check_run(0 ""
    --data-dir "${FIXTURE_DIR}"
    --input "x=${input}"
    --output "y=${actual}"
)

execute_process(
    COMMAND "${CMAKE_COMMAND}" -E compare_files "${actual}" "${expected}"
    RESULT_VARIABLE different
)

if(NOT "${different}" STREQUAL "0")
    message(FATAL_ERROR "MatMul output differs from expected_y.bin")
endif()

check_run(2 "missing --data-dir"
    --input "x=${input}"
    --output "y=${actual}"
)

check_run(2 "missing input"
    --data-dir "${FIXTURE_DIR}"
    --output "y=${actual}"
)

check_run(2 "missing output"
    --data-dir "${FIXTURE_DIR}"
    --input "x=${input}"
)

check_run(2 "duplicate input"
    --data-dir "${FIXTURE_DIR}"
    --input "x=${input}"
    --input "x=${input}"
    --output "y=${actual}"
)

check_run(2 "duplicate output"
    --data-dir "${FIXTURE_DIR}"
    --input "x=${input}"
    --output "y=${actual}"
    --output "y=${actual}"
)

check_run(2 "unknown input"
    --data-dir "${FIXTURE_DIR}"
    --input "wrong=${input}"
    --output "y=${actual}"
)

check_run(2 "unknown output"
    --data-dir "${FIXTURE_DIR}"
    --input "x=${input}"
    --output "wrong=${actual}"
)

file(WRITE "${TEST_DIR}/short.bin" "1234")

check_run(2 "short.bin"
    --data-dir "${FIXTURE_DIR}"
    --input "x=${TEST_DIR}/short.bin"
    --output "y=${actual}"
)

file(REMOVE "${TEST_DIR}/missing.bin")

check_run(1 "missing.bin"
    --data-dir "${FIXTURE_DIR}"
    --input "x=${TEST_DIR}/missing.bin"
    --output "y=${actual}"
)