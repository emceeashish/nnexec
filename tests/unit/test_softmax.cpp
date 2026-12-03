#include <gtest/gtest.h>

#include "kernels.h"

using namespace std;

TEST(SoftmaxTest, NormalizesEachColumnOnAxisZero) {
    Tensor input({2, 2});
    input.data = {0, 2,
                  0, 3};

    Tensor output({2, 2});
    softmax(input, 0, output);

    EXPECT_NEAR(output.data[0], 0.5,       1e-6);
    EXPECT_NEAR(output.data[1], 0.2689414, 1e-6);
    EXPECT_NEAR(output.data[2], 0.5,       1e-6);
    EXPECT_NEAR(output.data[3], 0.7310586, 1e-6);
}

TEST(SoftmaxTest, HandlesLargeValuesAndNegativeAxis) {
    Tensor input({2, 2});
    input.data = {10000, 10001,
                 -10000, -10000};

    Tensor output({2, 2});
    softmax(input, -1, output);

    EXPECT_NEAR(output.data[0], 0.2689414, 1e-6);
    EXPECT_NEAR(output.data[1], 0.7310586, 1e-6);
    EXPECT_NEAR(output.data[2], 0.5,       1e-6);
    EXPECT_NEAR(output.data[3], 0.5,       1e-6);
}

TEST(SoftmaxTest, HandlesMiddleAxisWithMultipleGroups) {
    Tensor input({2, 2, 2});
    input.data = {0, 2, 0, 3,
                  3, 0, 2, 0};

    Tensor output({2, 2, 2});
    softmax(input, 1, output);

    const double expected[] = {
        0.5,       0.2689414, 0.5,       0.7310586,
        0.7310586, 0.5,       0.2689414, 0.5
    };

    for (int i = 0; i < 8; ++i) {
        EXPECT_NEAR(output.data[i], expected[i], 1e-6);
    }
}