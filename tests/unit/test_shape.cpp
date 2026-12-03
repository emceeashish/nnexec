#include <gtest/gtest.h>

#include "error.h"
#include "shape.h"

using namespace std;

static Model binary_model(Op op, const Shape& a, const Shape& b) {
    Model model;
    model.inputs = {{"a", a}, {"b", b}};

    Node node;
    node.name = "test";
    node.op = op;
    node.inputs = {"a", "b"};
    node.output = "y";

    model.nodes = {node};
    model.outputs = {"y"};

    return model;
}

TEST(ShapeTest, BroadcastsTrailingDimensions) {
    for (Op op : {Op::Add, Op::Sub, Op::Mul}) {
        Model model = binary_model(op, {2, 1, 3}, {4, 1});
        ExecutionPlan plan = prepare_model(model);

        EXPECT_EQ(plan.shapes.at("y"), (Shape{2, 4, 3}));
    }
}

TEST(ShapeTest, HandlesScalarAndZeroExtentBroadcasts) {
    Model scalar = binary_model(Op::Add, {}, {2, 3});
    Model empty = binary_model(Op::Add, {0, 3}, {1, 3});

    EXPECT_EQ(prepare_model(scalar).shapes.at("y"), (Shape{2, 3}));
    EXPECT_EQ(prepare_model(empty).shapes.at("y"), (Shape{0, 3}));
}

TEST(ShapeTest, RejectsIncompatibleBroadcast) {
    Model model = binary_model(Op::Add, {2, 3}, {2, 4});

    EXPECT_THROW(prepare_model(model), Error);
}

TEST(ShapeTest, SupportsAllThreeMatMulForms) {
    Model matrix = binary_model(Op::MatMul, {2, 3}, {3, 4});
    Model shared = binary_model(Op::MatMul, {5, 2, 3}, {3, 4});
    Model batched = binary_model(Op::MatMul, {5, 2, 3}, {5, 3, 4});

    EXPECT_EQ(prepare_model(matrix).shapes.at("y"), (Shape{2, 4}));
    EXPECT_EQ(prepare_model(shared).shapes.at("y"), (Shape{5, 2, 4}));
    EXPECT_EQ(prepare_model(batched).shapes.at("y"), (Shape{5, 2, 4}));
}

TEST(ShapeTest, RejectsInvalidMatMulShapes) {
    Model ranks = binary_model(Op::MatMul, {2, 3}, {5, 3, 4});
    Model inner = binary_model(Op::MatMul, {2, 3}, {2, 4});
    Model batch = binary_model(Op::MatMul, {5, 2, 3}, {1, 3, 4});

    EXPECT_THROW(prepare_model(ranks), Error);
    EXPECT_THROW(prepare_model(inner), Error);
    EXPECT_THROW(prepare_model(batch), Error);
}

TEST(ShapeTest, PropagatesShapeToSoftmaxInReversedGraph) {
    Model model = binary_model(Op::MatMul, {2, 3}, {3, 4});

    Node softmax;
    softmax.name = "sm";
    softmax.op = Op::Softmax;
    softmax.inputs = {"y"};
    softmax.output = "probs";
    softmax.axis = -2;

    model.nodes.insert(model.nodes.begin(), softmax);
    model.outputs = {"probs"};

    EXPECT_EQ(prepare_model(model).shapes.at("probs"), (Shape{2, 4}));

    model.nodes[0].axis = 2;
    EXPECT_THROW(prepare_model(model), Error);

    model.nodes[0].axis = -3;
    EXPECT_THROW(prepare_model(model), Error);
}

TEST(ShapeTest, ComputesConvWithAsymmetricPadsAndDilation) {
    Model model = binary_model(Op::Conv, {1, 2, 5, 6}, {4, 2, 3, 2});

    model.nodes[0].conv.pads = {1, 2, 0, 1};
    model.nodes[0].conv.strides = {2, 2};
    model.nodes[0].conv.dilations = {2, 1};

    EXPECT_EQ(prepare_model(model).shapes.at("y"), (Shape{1, 4, 1, 4}));
}

TEST(ShapeTest, ChecksConvChannelsBiasAndOutputSize) {
    Model channels = binary_model(Op::Conv, {1, 2, 4, 4}, {3, 1, 1, 1});
    EXPECT_THROW(prepare_model(channels), Error);

    Model bias = binary_model(Op::Conv, {1, 2, 4, 4}, {3, 2, 1, 1});
    bias.inputs.push_back({"bias", {3}});
    bias.nodes[0].inputs.push_back("bias");

    EXPECT_EQ(prepare_model(bias).shapes.at("y"), (Shape{1, 3, 4, 4}));

    bias.inputs.back().shape = {2};
    EXPECT_THROW(prepare_model(bias), Error);

    Model small = binary_model(Op::Conv, {1, 1, 2, 2}, {1, 1, 3, 3});
    small.nodes[0].conv.strides = {2, 2};

    EXPECT_THROW(prepare_model(small), Error);
}