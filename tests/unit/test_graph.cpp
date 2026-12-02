#include <gtest/gtest.h>

#include "error.h"
#include "graph.h"

#include <string>
#include <vector>

using namespace std;

static Node add_node(const string& name, const string& left,
                     const string& right, const string& output) {
    Node node;
    node.name = name;
    node.op = Op::Add;
    node.inputs = {left, right};
    node.output = output;
    return node;
}

TEST(GraphTest, OrdersReversedNodesAndRepeatedOperands) {
    Model model;
    model.inputs = {{"x", {2}}};
    model.nodes = {
        add_node("second", "h", "h", "y"),
        add_node("first", "x", "x", "h")
    };
    model.outputs = {"y"};

    vector<int> expected = {1, 0};

    EXPECT_EQ(execution_order(model), expected);
}

TEST(GraphTest, RejectsDuplicateTensorNames) {
    Model model;
    model.inputs = {{"x", {2}}};
    model.nodes = {add_node("add", "x", "x", "x")};

    EXPECT_THROW(execution_order(model), Error);
}

TEST(GraphTest, RejectsUnknownOperand) {
    Model model;
    model.inputs = {{"x", {2}}};
    model.nodes = {add_node("add", "x", "missing", "y")};

    EXPECT_THROW(execution_order(model), Error);
}

TEST(GraphTest, RequiresGraphOutputToComeFromANode) {
    Model model;
    model.inputs = {{"x", {2}}};
    model.outputs = {"x"};

    EXPECT_THROW(execution_order(model), Error);
}

TEST(GraphTest, DetectsCycleOutsideTheOutputPath) {
    Model model;
    model.inputs = {{"x", {2}}};
    model.nodes = {
        add_node("valid", "x", "x", "y"),
        add_node("cycle_a", "b", "x", "a"),
        add_node("cycle_b", "a", "x", "b")
    };
    model.outputs = {"y"};

    EXPECT_THROW(execution_order(model), Error);
}