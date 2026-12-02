#include <gtest/gtest.h>

#include <limits>

using namespace std;

TEST(EnvironmentTest, Float32Size) {
    EXPECT_EQ(sizeof(float), 4u);
}

TEST(EnvironmentTest, FloatingPointFormat) {
    EXPECT_TRUE(numeric_limits<float>::is_iec559);
}

TEST(EnvironmentTest, LittleEndian) {
    unsigned int value = 1;
    const auto* bytes = reinterpret_cast<const unsigned char*>(&value);

    EXPECT_EQ(bytes[0], 1);
}
