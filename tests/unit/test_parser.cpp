#include <gtest/gtest.h>

#include "parser.h"
#include "error.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
namespace fs = filesystem;

static fs::path write_model(const string& filename, const string& text) {
    const auto path = fs::temp_directory_path() / filename;

    ofstream file(path);
    file << text;
    file.close();

    if (!file) {
        throw runtime_error("could not write test model " + path.string());
    }

    return path;
}

static string model_with_node(const string& node) {
    const string start = R"({
        "format_version": 1,
        "inputs": [{"name":"x","dtype":"float32","shape":[1,2]}],
        "initializers": [],
        "outputs": [{"name":"y"}],
        "nodes": [
    )";

    return start + node + "]}";
}

static void expect_invalid(const string& filename, const string& text,
                           const string& expected_message) {
    const auto path = write_model(filename, text);

    try {
        read_model(path);
        ADD_FAILURE() << "Accepted invalid model";
    } catch (const Error& error) {
        EXPECT_EQ(error.kind, ErrorKind::InvalidModel);

        const string message = error.what();
        EXPECT_NE(message.find(expected_message), string::npos) << message;
    }

    fs::remove(path);
}

TEST(ParserTest, ReadsMatMulWithoutLoadingWeights) {
    const string text = R"({
        "format_version": 1,
        "inputs": [
            {"name":"x","dtype":"float32","shape":[1,2]}
        ],
        "initializers": [
            {"name":"W","dtype":"float32","shape":[2,3],"data_file":"W.bin"}
        ],
        "nodes": [
            {"name":"fc","op":"MatMul","inputs":["x","W"],"outputs":["y"],"attrs":{}}
        ],
        "outputs": [{"name":"y"}]
    })";

    const auto path = write_model("nnexec_parser_matmul.json", text);
    Model model = read_model(path);
    fs::remove(path);

    ASSERT_EQ(model.inputs.size(), 1u);
    EXPECT_EQ(model.inputs[0].name, "x");
    EXPECT_EQ(model.inputs[0].shape, (Shape{1, 2}));

    ASSERT_EQ(model.initializers.size(), 1u);
    EXPECT_EQ(model.initializers[0].tensor.name, "W");
    EXPECT_EQ(model.initializers[0].tensor.shape, (Shape{2, 3}));
    EXPECT_EQ(model.initializers[0].data_file, fs::path("W.bin"));

    ASSERT_EQ(model.nodes.size(), 1u);
    EXPECT_EQ(model.nodes[0].name, "fc");
    EXPECT_EQ(model.nodes[0].op, Op::MatMul);
    EXPECT_EQ(model.nodes[0].inputs, (vector<string>{"x", "W"}));
    EXPECT_EQ(model.nodes[0].output, "y");
    EXPECT_EQ(model.outputs, (vector<string>{"y"}));
}

TEST(ParserTest, UsesSoftmaxDefaultAxis) {
    const string node = R"({
        "name":"sm", "op":"Softmax", "inputs":["x"], "outputs":["y"], "attrs":{}
    })";

    const auto path = write_model("nnexec_parser_softmax.json", model_with_node(node));
    Model model = read_model(path);
    fs::remove(path);

    ASSERT_EQ(model.nodes.size(), 1u);
    EXPECT_EQ(model.nodes[0].axis, -1);
}

TEST(ParserTest, ReadsConvPaddingAndDefaults) {
    const string node = R"({
        "name":"conv", "op":"Conv", "inputs":["x","W"], "outputs":["y"],
        "attrs":{"pads":[1,2,3,4],"group":1}
    })";

    const auto path = write_model("nnexec_parser_conv.json", model_with_node(node));
    Model model = read_model(path);
    fs::remove(path);

    ASSERT_EQ(model.nodes.size(), 1u);
    const auto& conv = model.nodes[0].conv;

    EXPECT_EQ(conv.pads, (array<long long, 4>{1, 2, 3, 4}));
    EXPECT_EQ(conv.strides, (array<long long, 2>{1, 1}));
    EXPECT_EQ(conv.dilations, (array<long long, 2>{1, 1}));
}

TEST(ParserTest, RejectsMalformedJsonAndInvalidRoot) {
    expect_invalid("nnexec_parser_bad_json.json", "{", "nnexec_parser_bad_json.json");
    expect_invalid("nnexec_parser_bad_root.json", "[]", "JSON object");
}

TEST(ParserTest, RejectsWrongVersionAndDtype) {
    expect_invalid("nnexec_parser_version.json", R"({"format_version":2})",
                   "format_version");

    const string text = R"({
        "format_version": 1,
        "inputs": [{"name":"x","dtype":"float64","shape":[2]}],
        "initializers": [],
        "nodes": [],
        "outputs": []
    })";

    expect_invalid("nnexec_parser_dtype.json", text, "tensor \"x\"");
}

TEST(ParserTest, RejectsUnsupportedOpAndUnknownAttribute) {
    const string pool = R"({
        "name":"pool", "op":"MaxPool", "inputs":["x"], "outputs":["y"]
    })";

    const string add = R"({
        "name":"add", "op":"Add", "inputs":["x","x"], "outputs":["y"],
        "attrs":{"axis":0}
    })";

    expect_invalid("nnexec_parser_bad_op.json", model_with_node(pool), "MaxPool");
    expect_invalid("nnexec_parser_bad_attr.json", model_with_node(add),
                   "unknown attribute axis");
}

TEST(ParserTest, RejectsInvalidAttributeValues) {
    const string bad_group = R"({
        "name":"conv", "op":"Conv", "inputs":["x","W"], "outputs":["y"],
        "attrs":{"group":2}
    })";

    const string bad_stride = R"({
        "name":"conv", "op":"Conv", "inputs":["x","W"], "outputs":["y"],
        "attrs":{"strides":[0,1]}
    })";

    const string bad_axis = R"({
        "name":"sm", "op":"Softmax", "inputs":["x"], "outputs":["y"],
        "attrs":{"axis":1.5}
    })";

    expect_invalid("nnexec_parser_bad_group.json", model_with_node(bad_group), "group");
    expect_invalid("nnexec_parser_bad_stride.json", model_with_node(bad_stride), "strides");
    expect_invalid("nnexec_parser_bad_axis.json", model_with_node(bad_axis), "integer");
}

TEST(ParserTest, ReportsMissingFileAsEnvironmentError) {
    const auto path = fs::temp_directory_path()
                    / "nnexec_phase3_missing_dir" / "model.json";

    try {
        read_model(path);
        FAIL() << "Expected a missing model error";
    } catch (const Error& error) {
        EXPECT_EQ(error.kind, ErrorKind::Environment);
    }
}