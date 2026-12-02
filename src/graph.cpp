#include "graph.h"
#include "error.h"

#include <climits>
#include <cstddef>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;

static void register_tensor(unordered_map<string, int>& producer,
                            const string& name, int node_id) {
    if (producer.count(name)) {
        throw Error(ErrorKind::InvalidModel,
                    "tensor \"" + name + "\": duplicate name");
    }

    producer[name] = node_id;
}

vector<int> execution_order(const Model& model) {
    if (model.nodes.size() > static_cast<size_t>(INT_MAX)) {
        throw Error(ErrorKind::Environment, "graph too large for integer node IDs");
    }

    const int n = static_cast<int>(model.nodes.size());
    unordered_map<string, int> producer;

    for (const auto& input : model.inputs) {
        register_tensor(producer, input.name, -1);
    }

    for (const auto& initializer : model.initializers) {
        register_tensor(producer, initializer.tensor.name, -1);
    }

    for (int i = 0; i < n; ++i) {
        register_tensor(producer, model.nodes[i].output, i);
    }

    for (const string& output : model.outputs) {
        auto it = producer.find(output);

        if (it == producer.end() || it->second == -1) {
            throw Error(ErrorKind::InvalidModel,
                        "tensor \"" + output + "\": graph output has no producing node");
        }
    }

    vector<vector<int>> consumers(n);
    vector<int> pending(n, 0);

    for (int i = 0; i < n; ++i) {
        const Node& node = model.nodes[i];

        for (const string& input : node.inputs) {
            auto it = producer.find(input);

            if (it == producer.end()) {
                throw Error(ErrorKind::InvalidModel,
                            "node \"" + node.name + "\": unknown tensor \"" + input + "\"");
            }

            const int parent = it->second;

            if (parent != -1) {
                consumers[parent].push_back(i);
                ++pending[i];
            }
        }
    }

    queue<int> ready;

    for (int i = 0; i < n; ++i) {
        if (pending[i] == 0) {
            ready.push(i);
        }
    }

    vector<int> order;

    while (!ready.empty()) {
        int current = ready.front();
        ready.pop();
        order.push_back(current);

        for (int next : consumers[current]) {
            --pending[next];

            if (pending[next] == 0) {
                ready.push(next);
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        if (pending[i] > 0) {
            throw Error(ErrorKind::InvalidModel,
                        "node \"" + model.nodes[i].name + "\": blocked by a cycle");
        }
    }

    return order;
}