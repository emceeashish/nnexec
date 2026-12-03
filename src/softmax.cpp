#include "kernels.h"

#include <algorithm>
#include <cmath>

using namespace std;

void softmax(const Tensor& input, long long axis, Tensor& output) {
    if (output.data.empty()) {
        return;
    }

    const long long rank = static_cast<long long>(input.shape.size());

    if (axis < 0) {
        axis += rank;
    }

    const long long length = input.shape[axis];

    long long inner = 1;
    for (long long i = axis + 1; i < rank; ++i) {
        inner *= input.shape[i];
    }

    const long long slice_block = length * inner;
    const long long count = element_count(input.shape);

    for (long long block = 0; block < count; block += slice_block) {
        for (long long offset = 0; offset < inner; ++offset) {
            const long long start = block + offset;
            float maximum = input.data[start];

            for (long long i = 1; i < length; ++i) {
                maximum = max(maximum, input.data[start + i * inner]);
            }

            double sum = 0;

            for (long long i = 0; i < length; ++i) {
                const long long index = start + i * inner;
                const double value = exp(static_cast<double>(input.data[index]) - maximum);

                output.data[index] = static_cast<float>(value);
                sum += value;
            }

            for (long long i = 0; i < length; ++i) {
                const long long index = start + i * inner;
                output.data[index] = static_cast<float>(output.data[index] / sum);
            }
        }
    }
}