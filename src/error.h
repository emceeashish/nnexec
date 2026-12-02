#pragma once

#include <stdexcept>
#include <string>

using namespace std;

enum class ErrorKind {
    Environment = 1,
    InvalidModel = 2
};

struct Error : runtime_error {
    ErrorKind kind;

    Error(ErrorKind error_kind, const string& message)
        : runtime_error(message), kind(error_kind) {}
};
