#include <nlohmann/json.hpp>

#include "parser.h"
#include "error.h"

#include <climits>
#include <cstddef>
#include <fstream>
#include <string>
#include <vector>

using namespace std;
using json = nlohmann::json;

static string read_string(const json& object, const string& key,
                          const string& where) {
    if (!object.contains(key) || !object.at(key).is_string()) {
        throw Error(ErrorKind::InvalidModel,
                    where + ": expected string field " + key);
    }

    return object.at(key).get<string>();
}

// static const json& read_array(const json& object, const string& key,
//                               const string& where) {
//     if (!object.contains(key) || !object.at(key).is_array()) {
//         throw Error(ErrorKind::InvalidModel,
//                     where + ": expected array field " + key);
//     }

//     return object.at(key);
// }



static const json& read_array(const json& object, const char* key,
                              const string& where) {
    const auto it = object.find(key);

    if (it == object.end() || !it->is_array()) {
        throw Error(ErrorKind::InvalidModel,
                    where + ": expected array field " + key);
    }

    return *it;
}

static long long read_integer(const json& value, const string& where) {
    if (!value.is_number_integer()) {
        throw Error(ErrorKind::InvalidModel, where + ": expected an integer");
    }

    if (value.is_number_unsigned()) {
        const auto number = value.get<unsigned long long>();

        if (number > static_cast<unsigned long long>(LLONG_MAX)) {
            throw Error(ErrorKind::InvalidModel, where + ": integer too large");
        }
    }

    return value.get<long long>();
}

static TensorInfo parse_tensor(const json& object, const string& file) {
    TensorInfo tensor;
    tensor.name = read_string(object, "name", file);

    const string where = "tensor \"" + tensor.name + "\"";
    const string dtype = read_string(object, "dtype", where);

    if (dtype != "float32") {
        throw Error(ErrorKind::InvalidModel,
                    where + ": unsupported dtype " + dtype);
    }

    for (const auto& value : read_array(object, "shape", where)) {
        const long long dim = read_integer(value, where + " shape");

        if (dim < 0) {
            throw Error(ErrorKind::InvalidModel, where + ": negative dimension");
        }

        tensor.shape.push_back(dim);
    }

    return tensor;
}

static Op parse_op(const string& name, const string& where) {
    if (name == "Conv")    return Op::Conv;
    if (name == "MatMul")  return Op::MatMul;
    if (name == "Softmax") return Op::Softmax;
    if (name == "Add")     return Op::Add;
    if (name == "Sub")     return Op::Sub;
    if (name == "Mul")     return Op::Mul;

    throw Error(ErrorKind::InvalidModel,
                where + ": unsupported op \"" + name + "\"");
}

static vector<long long> read_conv_values(const json& value, size_t length,
                                          long long minimum, const string& where) {
    if (!value.is_array() || value.size() != length) {
        throw Error(ErrorKind::InvalidModel,
                    where + ": expected " + to_string(length) + " integers");
    }

    vector<long long> numbers;

    for (const auto& item : value) {
        const long long number = read_integer(item, where);

        if (number < minimum) {
            throw Error(ErrorKind::InvalidModel, where + ": value out of range");
        }

        numbers.push_back(number);
    }

    return numbers;
}

static void parse_attributes(Node& node, const json& attrs, const string& where) {
    if (!attrs.is_object()) {
        throw Error(ErrorKind::InvalidModel, where + ": attrs must be an object");
    }

    for (const auto& item : attrs.items()) {
        const string& key = item.key();
        const json& value = item.value();
        const string field = where + " " + key;

        if (node.op == Op::Softmax && key == "axis") {
            node.axis = read_integer(value, field);
        } else if (node.op == Op::Conv && key == "strides") {
            const auto numbers = read_conv_values(value, 2, 1, field);
            node.conv.strides = {numbers[0], numbers[1]};
        } else if (node.op == Op::Conv && key == "pads") {
            const auto numbers = read_conv_values(value, 4, 0, field);
            node.conv.pads = {numbers[0], numbers[1], numbers[2], numbers[3]};
        } else if (node.op == Op::Conv && key == "dilations") {
            const auto numbers = read_conv_values(value, 2, 1, field);
            node.conv.dilations = {numbers[0], numbers[1]};
        } else if (node.op == Op::Conv && key == "group") {
            if (read_integer(value, field) != 1) {
                throw Error(ErrorKind::InvalidModel,
                            where + ": only group 1 is supported");
            }
        } else {
            throw Error(ErrorKind::InvalidModel,
                        where + ": unknown attribute " + key);
        }
    }
}

static Node parse_node(const json& object, const string& file) {
    Node node;
    node.name = read_string(object, "name", file);

    const string where = "node \"" + node.name + "\"";
    node.op = parse_op(read_string(object, "op", where), where);

    for (const auto& input : read_array(object, "inputs", where)) {
        if (!input.is_string()) {
            throw Error(ErrorKind::InvalidModel,
                        where + ": expected an input tensor name");
        }

        node.inputs.push_back(input.get<string>());
    }

    const size_t count = node.inputs.size();

    if (node.op == Op::Conv) {
        if (count != 2 && count != 3) {
            throw Error(ErrorKind::InvalidModel, where + ": Conv needs 2 or 3 inputs");
        }
    } else if (node.op == Op::Softmax) {
        if (count != 1) {
            throw Error(ErrorKind::InvalidModel, where + ": Softmax needs 1 input");
        }
    } else if (count != 2) {
        throw Error(ErrorKind::InvalidModel, where + ": expected 2 inputs");
    }

    const auto& outputs = read_array(object, "outputs", where);

    if (outputs.size() != 1 || !outputs[0].is_string()) {
        throw Error(ErrorKind::InvalidModel,
                    where + ": expected one output tensor name");
    }

    node.output = outputs[0].get<string>();

    if (object.contains("attrs")) {
        parse_attributes(node, object.at("attrs"), where);
    }

    return node;
}

static Model parse_model(const json& root, const string& file) {
    if (!root.is_object()) {
        throw Error(ErrorKind::InvalidModel, file + ": model must be a JSON object");
    }

    if (!root.contains("format_version")) {
        throw Error(ErrorKind::InvalidModel, file + ": missing format_version");
    }

    if (read_integer(root.at("format_version"), file + " format_version") != 1) {
        throw Error(ErrorKind::InvalidModel, file + ": unsupported format_version");
    }

    Model model;

    for (const auto& input : read_array(root, "inputs", file)) {
        model.inputs.push_back(parse_tensor(input, file));
    }

    for (const auto& item : read_array(root, "initializers", file)) {
        Initializer initializer;
        initializer.tensor = parse_tensor(item, file);

        const string where = "tensor \"" + initializer.tensor.name + "\"";
        initializer.data_file = read_string(item, "data_file", where);

        model.initializers.push_back(initializer);
    }

    for (const auto& node : read_array(root, "nodes", file)) {
        model.nodes.push_back(parse_node(node, file));
    }

    for (const auto& output : read_array(root, "outputs", file)) {
        model.outputs.push_back(read_string(output, "name", file));
    }

    return model;
}

Model read_model(const filesystem::path& path) {
    const string file = path.string();

    ifstream input(path, ios::binary);
    if (!input) {
        throw Error(ErrorKind::Environment, file + ": cannot open model");
    }

    input.exceptions(ios::badbit);

    try {
        const json root = json::parse(input);
        return parse_model(root, file);
    } catch (const ios_base::failure&) {
        throw Error(ErrorKind::Environment, file + ": model read failed");
    } catch (const json::exception&) {
        throw Error(ErrorKind::InvalidModel, file + ": invalid JSON model");
    }
}