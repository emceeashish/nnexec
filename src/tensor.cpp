#include "tensor.h"

#include <climits>
#include <cstddef>
#include <stdexcept>

using namespace std;

long long element_count(const Shape& shape) {
    bool has_zero = false;

    for (long long dim : shape) {
        if (dim < 0) {
            throw invalid_argument("negative tensor dimension");
        }

        if (dim == 0) {
            has_zero = true;
        }
    }

    if (has_zero) {
        return 0;
    }

    long long count = 1;

    for (long long dim : shape) {
        if (count > LLONG_MAX / dim) {
            throw overflow_error("tensor element count too large");
        }

        count *= dim;
    }

    return count;
}

Tensor::Tensor(const Shape& dimensions) : shape(dimensions) {
    const long long count = element_count(shape);
    data.resize(static_cast<size_t>(count));
}