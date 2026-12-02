#include "tensor_io.h"
#include "error.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <system_error>

using namespace std;
namespace fs = filesystem;

static long long checked_count(const Shape& shape, const fs::path& path) {
    try {
        return element_count(shape);
    } catch (const invalid_argument& error) {
        throw Error(ErrorKind::InvalidModel,
                    path.string() + ": " + error.what());
    } catch (const overflow_error& error) {
        throw Error(ErrorKind::InvalidModel,
                    path.string() + ": " + error.what());
    }
}

static long long byte_count(long long count, const fs::path& path) {
    constexpr long long float_size = sizeof(float);

    if (count > LLONG_MAX / float_size) {
        throw Error(ErrorKind::InvalidModel,
                    path.string() + ": tensor too large");
    }

    return count * float_size;
}

long long validate_tensor_file(const fs::path& path, const Shape& shape) {
    const long long count = checked_count(shape, path);
    const long long expected = byte_count(count, path);

    error_code error;
    const auto actual = fs::file_size(path, error);

    if (error) {
        throw Error(ErrorKind::Environment,
                    path.string() + ": cannot get file size");
    }

    if (actual != static_cast<uintmax_t>(expected)) {
        throw Error(ErrorKind::InvalidModel,
                    path.string() + ": wrong file size");
    }

    return expected;
}

Tensor read_tensor(const fs::path& path, const Shape& shape) {
    const long long bytes = validate_tensor_file(path, shape);

    ifstream input(path, ios::binary);
    if (!input) {
        throw Error(ErrorKind::Environment,
                    path.string() + ": cannot open input");
    }

    Tensor tensor(shape);

    if (bytes > 0) {
        char* buffer = reinterpret_cast<char*>(tensor.data.data());
        input.read(buffer, bytes);

        if (!input) {
            throw Error(ErrorKind::Environment,
                        path.string() + ": read failed");
        }
    }

    return tensor;
}

void write_tensor(const fs::path& path, const Tensor& tensor) {
    const long long count = checked_count(tensor.shape, path);
    const long long bytes = byte_count(count, path);

    if (tensor.data.size() != static_cast<size_t>(count)) {
        throw Error(ErrorKind::InvalidModel,
                    path.string() + ": shape and data disagree");
    }

    ofstream output(path, ios::binary);
    if (!output) {
        throw Error(ErrorKind::Environment,
                    path.string() + ": cannot open output");
    }

    if (bytes > 0) {
        const char* buffer = reinterpret_cast<const char*>(tensor.data.data());
        output.write(buffer, bytes);
    }

    output.close();

    if (!output) {
        throw Error(ErrorKind::Environment,
                    path.string() + ": write failed");
    }
}
