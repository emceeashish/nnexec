#pragma once

#include "tensor.h"

#include <array>
#include <filesystem>
#include <string>
#include <vector>

using namespace std;

enum class Op {
    Conv,
    MatMul,
    Softmax,
    Add,
    Sub,
    Mul
};

struct TensorInfo {
    string name;
    Shape shape;
};

struct Initializer {
    TensorInfo tensor;
    filesystem::path data_file;
};

struct ConvAttributes {
    array<long long, 2> strides = {1, 1};
    array<long long, 4> pads = {0, 0, 0, 0};
    array<long long, 2> dilations = {1, 1};
};

struct Node {
    string name;
    Op op;
    vector<string> inputs;
    string output;

    ConvAttributes conv;
    long long axis = -1;
};

struct Model {
    vector<TensorInfo> inputs;
    vector<Initializer> initializers;
    vector<Node> nodes;
    vector<string> outputs;
};