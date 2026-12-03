#include "shape.h"
#include "error.h"
#include "graph.h"

#include <algorithm>
#include <climits>
#include <string>

using namespace std;

static Error shape_error(const Node& node, const string& message) {
    return Error(ErrorKind::InvalidModel,
                 "node \"" + node.name + "\": " + message);
}

static Shape broadcast_shape(const Node& node, const Shape& a, const Shape& b) {
    auto i = a.size();
    auto j = b.size();

    Shape output(max(i, j));
    auto k = output.size();

    while (k > 0) {
        long long left = 1;
        long long right = 1;

        if (i > 0) {
            --i;
            left = a[i];
        }

        if (j > 0) {
            --j;
            right = b[j];
        }

        if (left != right && left != 1 && right != 1) {
            throw shape_error(node, "input shapes cannot be broadcast");
        }

        --k;
        output[k] = (left == 1) ? right : left;
    }

    return output;
}

static Shape matmul_shape(const Node& node, const Shape& a, const Shape& b) {
    const bool supported =
        (a.size() == 2 && b.size() == 2) ||
        (a.size() == 3 && b.size() == 2) ||
        (a.size() == 3 && b.size() == 3);

    if (!supported) {
        throw shape_error(node, "unsupported MatMul ranks");
    }

    const long long m = a[a.size() - 2];
    const long long k = a.back();
    const long long n = b.back();

    if (k != b[b.size() - 2]) {
        throw shape_error(node, "MatMul inner dimensions differ");
    }

    if (b.size() == 3 && a[0] != b[0]) {
        throw shape_error(node, "MatMul batch sizes differ");
    }

    if (a.size() == 3) {
        return {a[0], m, n};
    }

    return {m, n};
}

static long long checked_add(const Node& node, long long a, long long b) {
    if (a > LLONG_MAX - b) {
        throw shape_error(node, "Conv dimension too large");
    }

    return a + b;
}

static long long conv_extent(const Node& node, long long input, long long kernel,
                             long long before, long long after,
                             long long dilation, long long stride) {
    long long padded = checked_add(node, input, before);
    padded = checked_add(node, padded, after);

    long long numerator;

    if (kernel == 0) {
        numerator = checked_add(node, padded, dilation - 1);
    } else {
        if (kernel - 1 > (LLONG_MAX - 1) / dilation) {
            throw shape_error(node, "Conv effective kernel too large");
        }

        const long long effective_kernel = dilation * (kernel - 1) + 1;

        if (padded < effective_kernel) {
            throw shape_error(node, "Conv output dimension is non-positive");
        }

        numerator = padded - effective_kernel;
    }

    return checked_add(node, numerator / stride, 1);
}

static Shape conv_shape(const Node& node, const Shape& x, const Shape& weights) {
    if (x.size() != 4 || weights.size() != 4) {
        throw shape_error(node, "Conv expects rank-4 input and weights");
    }

    if (x[1] != weights[1]) {
        throw shape_error(node, "Conv input and weight channels differ");
    }

    const auto& conv = node.conv;

    const long long height = conv_extent(
        node, x[2], weights[2], conv.pads[0], conv.pads[2],
        conv.dilations[0], conv.strides[0]);

    const long long width = conv_extent(
        node, x[3], weights[3], conv.pads[1], conv.pads[3],
        conv.dilations[1], conv.strides[1]);

    return {x[0], weights[0], height, width};
}

static Shape infer_shape(const Node& node,
                         const unordered_map<string, Shape>& shapes) {
    const Shape& first = shapes.at(node.inputs[0]);

    switch (node.op) {
        case Op::Add:
        case Op::Sub:
        case Op::Mul:
            return broadcast_shape(node, first, shapes.at(node.inputs[1]));

        case Op::MatMul:
            return matmul_shape(node, first, shapes.at(node.inputs[1]));

        case Op::Softmax: {
            const long long rank = static_cast<long long>(first.size());

            if (node.axis < -rank || node.axis >= rank) {
                throw shape_error(node, "Softmax axis out of range");
            }

            return first;
        }

        case Op::Conv: {
            const Shape& weights = shapes.at(node.inputs[1]);
            Shape output = conv_shape(node, first, weights);

            if (node.inputs.size() == 3) {
                const Shape& bias = shapes.at(node.inputs[2]);

                if (bias.size() != 1 || bias[0] != output[1]) {
                    throw shape_error(node, "Conv bias must have one value per output channel");
                }
            }

            return output;
        }
    }

    throw shape_error(node, "unsupported operator");
}

ExecutionPlan prepare_model(const Model& model) {
    ExecutionPlan plan;
    plan.order = execution_order(model);

    for (const auto& input : model.inputs) {
        plan.shapes[input.name] = input.shape;
    }

    for (const auto& initializer : model.initializers) {
        plan.shapes[initializer.tensor.name] = initializer.tensor.shape;
    }

    for (int index : plan.order) {
        const Node& node = model.nodes[index];
        plan.shapes[node.output] = infer_shape(node, plan.shapes);
    }

    return plan;
}
