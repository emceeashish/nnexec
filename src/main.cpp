#include "error.h"
#include "executor.h"
#include "parser.h"
#include "shape.h"
#include "tensor_io.h"

#include <filesystem>
#include <iostream>
#include <new>
#include <string>

using namespace std;
namespace fs = filesystem;

struct Options {
    fs::path model_path;
    fs::path data_dir;
    FileBindings inputs;
    FileBindings outputs;
};

static void add_binding(FileBindings& bindings, const string& value,
                        const string& kind) {
    const auto split = value.find('=');

    if (split == string::npos || split == 0 || split + 1 == value.size()) {
        throw Error(ErrorKind::InvalidModel,
                    "invalid " + kind + " binding \"" + value + "\": expected name=path");
    }

    const string name = value.substr(0, split);
    const string path = value.substr(split + 1);

    if (bindings.count(name)) {
        throw Error(ErrorKind::InvalidModel,
                    "duplicate " + kind + " binding for tensor \"" + name + "\"");
    }

    bindings.emplace(name, path);
}

static Options parse_options(int argc, char* argv[], bool run) {
    Options options;

    for (int i = 2; i < argc; ++i) {
        const string flag = argv[i];

        const bool common_flag = flag == "--model" || flag == "--data-dir";
        const bool binding_flag = flag == "--input" || flag == "--output";

        if (!common_flag && !(run && binding_flag)) {
            throw Error(ErrorKind::InvalidModel, "unknown option " + flag);
        }

        if (i + 1 >= argc) {
            throw Error(ErrorKind::InvalidModel, "missing value for " + flag);
        }

        const string value = argv[++i];

        if (value.empty() || value.rfind("--", 0) == 0) {
            throw Error(ErrorKind::InvalidModel, "missing value for " + flag);
        }

        if (flag == "--model") {
            if (!options.model_path.empty()) {
                throw Error(ErrorKind::InvalidModel, "duplicate --model");
            }

            options.model_path = value;
        } else if (flag == "--data-dir") {
            if (!options.data_dir.empty()) {
                throw Error(ErrorKind::InvalidModel, "duplicate --data-dir");
            }

            options.data_dir = value;
        } else if (flag == "--input") {
            add_binding(options.inputs, value, "input");
        } else {
            add_binding(options.outputs, value, "output");
        }
    }

    if (options.model_path.empty()) {
        throw Error(ErrorKind::InvalidModel, "missing --model");
    }

    if (run && options.data_dir.empty()) {
        throw Error(ErrorKind::InvalidModel, "missing --data-dir");
    }

    return options;
}

int main(int argc, char* argv[]) {
    try {
        if (argc < 2) {
            throw Error(ErrorKind::InvalidModel,
                        "usage: nnexec <validate|run> [options]");
        }

        const string command = argv[1];

        if (command != "validate" && command != "run") {
            throw Error(ErrorKind::InvalidModel, "unknown command " + command);
        }

        const bool run = command == "run";
        const Options options = parse_options(argc, argv, run);
        const Model model = read_model(options.model_path);
        const ExecutionPlan plan = prepare_model(model);

        if (run) {
            execute_model(model, plan, options.data_dir,
                          options.inputs, options.outputs);
        } else if (!options.data_dir.empty()) {
            for (const auto& initializer : model.initializers) {
                const fs::path path = options.data_dir / initializer.data_file;
                validate_tensor_file(path, initializer.tensor.shape);
            }
        }

        return 0;
    } catch (const Error& error) {
        cerr << "error: " << error.what() << '\n';
        return static_cast<int>(error.kind);
    } catch (const bad_alloc&) {
        cerr << "error: memory allocation failed\n";
        return static_cast<int>(ErrorKind::Environment);
    }
}