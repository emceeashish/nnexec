#include "tensor.h"

#include <gtest/gtest.h>

#include <climits>
#include <stdexcept>

using namespace std;

TEST(TensorTest, CountsElements) {
    EXPECT_EQ(element_count({2, 3}), 6);
    EXPECT_EQ(element_count({2, 3, 4}), 24);
}

TEST(TensorTest, HandlesScalarAndEmptyShapes) {
    EXPECT_EQ(element_count({}), 1);
    EXPECT_EQ(element_count({2, 0, 3}), 0);
    EXPECT_EQ(element_count({LLONG_MAX, 2, 0}), 0);
}

TEST(TensorTest, AllocatesOneFloatPerElement) {
    Tensor tensor({2, 3});
    Shape expected_shape = {2, 3};

    EXPECT_EQ(tensor.shape, expected_shape);
    EXPECT_EQ(tensor.data.size(), 6u);
}

TEST(TensorTest, RejectsNegativeDimensions) {
    EXPECT_THROW(element_count({2, -1}), invalid_argument);
    EXPECT_THROW(element_count({0, -1}), invalid_argument);
}

TEST(TensorTest, RejectsOverflow) {
    EXPECT_THROW(element_count({LLONG_MAX, 2}), overflow_error);
}