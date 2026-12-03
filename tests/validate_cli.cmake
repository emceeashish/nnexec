if(NOT DEFINED TEST_DIR OR TEST_DIR STREQUAL "")
    message(FATAL_ERROR "Pass -DTEST_DIR=<test-directory>")
endif()

file(MAKE_DIRECTORY "${TEST_DIR}")

set(model "${TEST_DIR}/model.json")
set(weight "${TEST_DIR}/W.bin")

file(WRITE "${model}" [=[
{
    "format_version": 1,
    "inputs": [
        {"name":"x","dtype":"float32","shape":[1,1]}
    ],
    "initializers": [
        {"name":"W","dtype":"float32","shape":[1,1],"data_file":"W.bin"}
    ],
    "outputs": [
        {"name":"probs"}
    ],
    "nodes": [
        {"name":"sm","op":"Softmax","inputs":["h"],"outputs":["probs"],"attrs":{}},
        {"name":"fc","op":"MatMul","inputs":["x","W"],"outputs":["h"],"attrs":{}}
    ]
}
]=])

function(check_validate expected_code expected_text)
    execute_process(
        COMMAND "${NNEXEC}" validate --model "${model}" ${ARGN}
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

file(REMOVE "${weight}")

check_validate(0 "")
check_validate(1 "W.bin" --data-dir "${TEST_DIR}")

file(WRITE "${weight}" "1234")
check_validate(0 "" --data-dir "${TEST_DIR}")

file(WRITE "${weight}" "12345")
check_validate(2 "W.bin" --data-dir "${TEST_DIR}")