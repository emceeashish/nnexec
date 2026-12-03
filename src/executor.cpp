#include "executor.h"
#include "error.h"
#include "kernels.h"
#include "tensor_io.h"

#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace std;
namespace fs = filesystem;

static void check_bindings(const vector<string>& names,
                           const FileBindings& bindings,
                           const string& kind) {
    unordered_set<string> expected(names.begin(), names.end());

    for (const auto& entry : bindings) {
        const string& name = entry.first;

        if (!expected.count(name)) {
            throw Error(ErrorKind::InvalidModel,
                        "unknown " + kind + " binding \"" + name + "\"");
        }
    }

    for (const string& name : names) {
        if (!bindings.count(name)) {
            throw Error(ErrorKind::InvalidModel,
                        "missing " + kind + " binding for tensor \"" + name + "\"");
        }
    }
}

static Tensor make_output(const Node& node, const Shape& shape) {
    try {
        return Tensor(shape);
    } catch (const overflow_error&) {
        throw Error(ErrorKind::InvalidModel,
                    "node \"" + node.name + "\": output element count too large");
    } catch (const length_error&) {
        throw Error(ErrorKind::Environment,
                    "node \"" + node.name + "\": output exceeds allocation limit");
    }
}

void execute_model(const Model& model, const ExecutionPlan& plan,
                   const fs::path& data_dir,
                   const FileBindings& inputs, const FileBindings& outputs) {
    vector<string> input_names;

    for (const auto& input : model.inputs) {
        input_names.push_back(input.name);
    }

    check_bindings(input_names, inputs, "input");
    check_bindings(model.outputs, outputs, "output");

    unordered_map<string, Tensor> values;

    for (const auto& input : model.inputs) {
        const fs::path& path = inputs.at(input.name);
        values.emplace(input.name, read_tensor(path, input.shape));
    }

    for (const auto& initializer : model.initializers) {
        const auto& tensor = initializer.tensor;
        const fs::path path = data_dir / initializer.data_file;

        values.emplace(tensor.name, read_tensor(path, tensor.shape));
    }

    for (int index : plan.order) {
        const Node& node = model.nodes[index];
        const Tensor& first = values.at(node.inputs[0]);
        Tensor output = make_output(node, plan.shapes.at(node.output));

        switch (node.op) {
            case Op::Add:
            case Op::Sub:
            case Op::Mul: {
                const Tensor& second = values.at(node.inputs[1]);
                elementwise(node.op, first, second, output);
                break;
            }

            case Op::MatMul: {
                const Tensor& second = values.at(node.inputs[1]);
                matmul(first, second, output);
                break;
            }

            case Op::Softmax:
                softmax(first, node.axis, output);
                break;

            case Op::Conv: {
                const Tensor& weights = values.at(node.inputs[1]);
                const Tensor* bias = nullptr;

                if (node.inputs.size() == 3) {
                    bias = &values.at(node.inputs[2]);
                }

                conv2d(first, weights, bias, node.conv, output);
                break;
            }
        }

        values.emplace(node.output, move(output));
    }

    for (const string& name : model.outputs) {
        write_tensor(outputs.at(name), values.at(name));
    }
}