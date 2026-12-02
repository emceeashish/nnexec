#include <gtest/gtest.h>
#include <limits>

using namespace std;

TEST(EnvironmentTest, Float32Size) {
    EXPECT_EQ(sizeof(float), 4);
}

TEST(EnvironmentTest, FloatingPointFormat) {
    EXPECT_TRUE(numeric_limits<float>::is_iec559);
}