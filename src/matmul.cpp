#include "kernels.h"

using namespace std;

void matmul(const Tensor& a, const Tensor& b, Tensor& output) {
    if (output.data.empty()) {
        return;
    }

    const long long batches = a.shape.size() == 3 ? a.shape[0] : 1;
    const long long rows = a.shape[a.shape.size() - 2];
    const long long inner = a.shape.back();
    const long long cols = b.shape.back();

    for (long long batch = 0; batch < batches; ++batch) {
        const long long a_start = batch * (rows * inner);
        const long long b_start = b.shape.size() == 3 ? batch * (inner * cols) : 0;
        const long long out_start = batch * (rows * cols);

        for (long long row = 0; row < rows; ++row) {
            for (long long col = 0; col < cols; ++col) {
                double sum = 0;

                for (long long k = 0; k < inner; ++k) {
                    const float left = a.data[a_start + row * inner + k];
                    const float right = b.data[b_start + k * cols + col];

                    sum += static_cast<double>(left) * right;
                }

                output.data[out_start + row * cols + col] = static_cast<float>(sum);
            }
        }
    }
}