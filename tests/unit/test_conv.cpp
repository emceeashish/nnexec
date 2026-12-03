#include <gtest/gtest.h>

#include "kernels.h"

#include <vector>

using namespace std;

TEST(ConvTest, RunsOneByOneKernelWithChannelsAndBias) {
    Tensor input({1, 2, 1, 2});
    input.data = {1, 2,
                  3, 4};

    Tensor weights({2, 2, 1, 1});
    weights.data = {2, 1,
                    0, 3};

    Tensor bias({2});
    bias.data = {1, -1};

    Tensor output({1, 2, 1, 2});
    ConvAttributes attrs;

    conv2d(input, weights, &bias, attrs, output);

    vector<float> expected = {6, 9, 8, 11};
    EXPECT_EQ(output.data, expected);
}

TEST(ConvTest, AppliesSpatialWeightsWithoutFlippingThem) {
    Tensor input({1, 1, 3, 3});
    input.data = {1, 2, 3,
                  4, 5, 6,
                  7, 8, 9};

    Tensor weights({1, 1, 2, 2});
    weights.data = {1, 2,
                    3, 4};

    Tensor output({1, 1, 2, 2});
    ConvAttributes attrs;

    conv2d(input, weights, nullptr, attrs, output);

    vector<float> expected = {37, 47, 67, 77};
    EXPECT_EQ(output.data, expected);
}

TEST(ConvTest, HandlesStrideDilationAndAsymmetricPadding) {
    Tensor input({1, 1, 1, 4});
    input.data = {1, 2, 3, 4};

    Tensor weights({1, 1, 1, 2});
    weights.data = {1, 10};

    ConvAttributes attrs;
    attrs.strides = {1, 2};
    attrs.dilations = {1, 2};
    attrs.pads = {0, 1, 0, 2};

    Tensor output({1, 1, 1, 3});
    conv2d(input, weights, nullptr, attrs, output);

    vector<float> expected = {20, 42, 4};
    EXPECT_EQ(output.data, expected);
}

TEST(ConvTest, UsesCorrectInputForEachBatch) {
    Tensor input({2, 1, 1, 2});
    input.data = {1, 2, 3, 4};

    Tensor weights({1, 1, 1, 1});
    weights.data = {2};

    Tensor output({2, 1, 1, 2});
    ConvAttributes attrs;

    conv2d(input, weights, nullptr, attrs, output);

    vector<float> expected = {2, 4, 6, 8};
    EXPECT_EQ(output.data, expected);
}