#include "kernels.h"

using namespace std;

void conv2d(const Tensor& input, const Tensor& weights, const Tensor* bias,
            const ConvAttributes& attrs, Tensor& output) {
    if (output.data.empty()) {
        return;
    }

    const long long batches = input.shape[0];
    const long long channels = input.shape[1];
    const long long height = input.shape[2];
    const long long width = input.shape[3];

    const long long filters = weights.shape[0];
    const long long kernel_h = weights.shape[2];
    const long long kernel_w = weights.shape[3];

    const long long out_h = output.shape[2];
    const long long out_w = output.shape[3];

    long long out_index = 0;

    for (long long n = 0; n < batches; ++n) {
        for (long long m = 0; m < filters; ++m) {
            for (long long row = 0; row < out_h; ++row) {
                for (long long col = 0; col < out_w; ++col) {
                    double sum = bias ? bias->data[m] : 0.0;

                    const long long top = row * attrs.strides[0] - attrs.pads[0];
                    const long long left = col * attrs.strides[1] - attrs.pads[1];

                    for (long long c = 0; c < channels; ++c) {
                        for (long long kh = 0; kh < kernel_h; ++kh) {
                            const long long y = top + kh * attrs.dilations[0];

                            if (y < 0 || y >= height) {
                                continue;
                            }

                            for (long long kw = 0; kw < kernel_w; ++kw) {
                                const long long x = left + kw * attrs.dilations[1];

                                if (x < 0 || x >= width) {
                                    continue;
                                }

                                const long long pixel = ((n * channels + c) * height + y) * width + x;
                                const long long weight = ((m * channels + c) * kernel_h + kh) * kernel_w + kw;

                                sum += static_cast<double>(input.data[pixel]) * weights.data[weight];
                            }
                        }
                    }

                    output.data[out_index] = static_cast<float>(sum);
                    ++out_index;
                }
            }
        }
    }
}