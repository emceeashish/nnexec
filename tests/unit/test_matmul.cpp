#include <gtest/gtest.h>

#include "kernels.h"

#include <vector>

using namespace std;

TEST(MatMulTest, MultipliesTwoMatrices) {
    Tensor a({2, 3});
    a.data = {1, 2, 3,
              4, 5, 6};

    Tensor b({3, 2});
    b.data = {7,  8,
              9, 10,
             11, 12};

    Tensor output({2, 2});
    matmul(a, b, output);

    vector<float> expected = {58, 64, 139, 154};
    EXPECT_EQ(output.data, expected);
}

TEST(MatMulTest, HandlesInnerDimensionOne) {
    Tensor a({2, 1});
    a.data = {2, 3};

    Tensor b({1, 2});
    b.data = {4, 5};

    Tensor output({2, 2});
    matmul(a, b, output);

    vector<float> expected = {8, 10, 12, 15};
    EXPECT_EQ(output.data, expected);
}

TEST(MatMulTest, SharesRightMatrixAcrossBatches) {
    Tensor a({2, 1, 2});
    a.data = {1, 2, 3, 4};

    Tensor b({2, 1});
    b.data = {10, 20};

    Tensor output({2, 1, 1});
    matmul(a, b, output);

    vector<float> expected = {50, 110};
    EXPECT_EQ(output.data, expected);
}

TEST(MatMulTest, UsesSeparateRightMatrixForEachBatch) {
    Tensor a({2, 1, 2});
    a.data = {1, 2, 3, 4};

    Tensor b({2, 2, 1});
    b.data = {10, 20, 1, 2};

    Tensor output({2, 1, 1});
    matmul(a, b, output);

    vector<float> expected = {50, 11};
    EXPECT_EQ(output.data, expected);
}