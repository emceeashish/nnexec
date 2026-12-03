#include <gtest/gtest.h>

#include "kernels.h"

#include <vector>

using namespace std;

TEST(ElementwiseTest, AddsRowToEveryRow) {
    Tensor a({2, 3});
    a.data = {1, 2, 3, 4, 5, 6};

    Tensor b({3});
    b.data = {10, 20, 30};

    Tensor output({2, 3});
    elementwise(Op::Add, a, b, output);

    vector<float> expected = {11, 22, 33, 14, 25, 36};
    EXPECT_EQ(output.data, expected);
}

TEST(ElementwiseTest, SubtractsWithBroadcastingOnBothSides) {
    Tensor a({2, 1});
    a.data = {10, 20};

    Tensor b({1, 3});
    b.data = {1, 2, 3};

    Tensor output({2, 3});
    elementwise(Op::Sub, a, b, output);

    vector<float> expected = {9, 8, 7, 19, 18, 17};
    EXPECT_EQ(output.data, expected);
}

TEST(ElementwiseTest, MultipliesByScalar) {
    Tensor a({3});
    a.data = {-2, 0, 4};

    Tensor b({});
    b.data = {3};

    Tensor output({3});
    elementwise(Op::Mul, a, b, output);

    vector<float> expected = {-6, 0, 12};
    EXPECT_EQ(output.data, expected);
}

TEST(ElementwiseTest, HandlesEmptyOutput) {
    Tensor a({0, 3});
    Tensor b({1, 3});
    Tensor output({0, 3});

    elementwise(Op::Add, a, b, output);

    EXPECT_TRUE(output.data.empty());
}