#include "kernels.h"

#include <stdexcept>

using namespace std;

static Shape broadcast_strides(const Shape& input, const Shape& output) {
    Shape strides(output.size(), 0);

    auto i = input.size();
    auto j = output.size();
    long long stride = 1;

    while (i > 0) {
        --i;
        --j;

        if (input[i] != 1) {
            strides[j] = stride;
        }

        stride *= input[i];
    }

    return strides;
}

void elementwise(Op op, const Tensor& a, const Tensor& b, Tensor& output) {
    if (output.data.empty()) {
        return;
    }

    const Shape a_strides = broadcast_strides(a.shape, output.shape);
    const Shape b_strides = broadcast_strides(b.shape, output.shape);
    const long long count = element_count(output.shape);

    for (long long i = 0; i < count; ++i) {
        long long remaining = i;
        long long a_index = 0;
        long long b_index = 0;

        auto axis = output.shape.size();

        while (axis > 0) {
            --axis;

            const long long coordinate = remaining % output.shape[axis];
            remaining /= output.shape[axis];

            a_index += coordinate * a_strides[axis];
            b_index += coordinate * b_strides[axis];
        }

        const float left = a.data[a_index];
        const float right = b.data[b_index];

        switch (op) {
            case Op::Add:
                output.data[i] = left + right;
                break;

            case Op::Sub:
                output.data[i] = left - right;
                break;

            case Op::Mul:
                output.data[i] = left * right;
                break;

            default:
                throw logic_error("expected Add, Sub, or Mul");
        }
    }
}