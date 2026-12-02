#include "tensor_io.h"
#include "error.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace std;
namespace fs = filesystem;

TEST(TensorIOTest, ReadsKnownBytes) {
    const auto path = fs::temp_directory_path() / "nnexec_phase2_read.bin";
    const unsigned char bytes[] = {0, 0, 128, 63, 0, 0, 0, 64};

    {
        ofstream file(path, ios::binary);
        ASSERT_TRUE(file);

        for (unsigned char byte : bytes) {
            file.put(static_cast<char>(byte));
        }

        file.close();
        ASSERT_TRUE(file);
    }

    Tensor tensor = read_tensor(path, {2});
    vector<float> expected = {1.0f, 2.0f};

    EXPECT_EQ(tensor.data, expected);

    fs::remove(path);
}

TEST(TensorIOTest, WritesKnownBytes) {
    const auto path = fs::temp_directory_path() / "nnexec_phase2_write.bin";

    Tensor tensor({2});
    tensor.data = {1.0f, 2.0f};

    write_tensor(path, tensor);

    const int expected[] = {0, 0, 128, 63, 0, 0, 0, 64};

    {
        ifstream file(path, ios::binary);
        ASSERT_TRUE(file);

        for (int byte : expected) {
            EXPECT_EQ(file.get(), byte);
        }

        EXPECT_EQ(file.get(), char_traits<char>::eof());
    }

    fs::remove(path);
}

TEST(TensorIOTest, RejectsWrongFileSize) {
    const auto path = fs::temp_directory_path() / "nnexec_phase2_size.bin";

    write_tensor(path, Tensor({2}));
    EXPECT_EQ(validate_tensor_file(path, {2}), 8);

    try {
        validate_tensor_file(path, {3});
        ADD_FAILURE() << "Accepted 8 bytes when 12 were expected";
    } catch (const Error& error) {
        EXPECT_EQ(error.kind, ErrorKind::InvalidModel);
    }

    {
        ofstream file(path, ios::binary | ios::app);
        ASSERT_TRUE(file);

        file.put('x');
        file.close();
        ASSERT_TRUE(file);
    }

    try {
        read_tensor(path, {2});
        ADD_FAILURE() << "Accepted 9 bytes when 8 were expected";
    } catch (const Error& error) {
        EXPECT_EQ(error.kind, ErrorKind::InvalidModel);
    }

    fs::remove(path);
}

TEST(TensorIOTest, ReportsMissingInput) {
    const auto path = fs::temp_directory_path()
                    / "nnexec_phase2_missing_dir" / "input.bin";

    try {
        read_tensor(path, {2});
        FAIL() << "Expected a missing input error";
    } catch (const Error& error) {
        EXPECT_EQ(error.kind, ErrorKind::Environment);
    }
}

TEST(TensorIOTest, RejectsShapeDataMismatch) {
    const auto path = fs::temp_directory_path() / "nnexec_phase2_mismatch.bin";

    Tensor tensor({2});
    tensor.data.push_back(3.0f);

    try {
        write_tensor(path, tensor);
        FAIL() << "Expected a shape and data mismatch";
    } catch (const Error& error) {
        EXPECT_EQ(error.kind, ErrorKind::InvalidModel);
    }
}

TEST(TensorIOTest, ReportsBadOutputPath) {
    const auto path = fs::temp_directory_path()
                    / "nnexec_phase2_missing_dir" / "output.bin";

    try {
        write_tensor(path, Tensor({2}));
        FAIL() << "Expected an output file error";
    } catch (const Error& error) {
        EXPECT_EQ(error.kind, ErrorKind::Environment);
    }
}
