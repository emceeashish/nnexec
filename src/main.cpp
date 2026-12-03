#include "error.h"
#include "parser.h"
#include "shape.h"
#include "tensor_io.h"

#include <filesystem>
#include <iostream>
#include <new>
#include <string>

using namespace std;
namespace fs = filesystem;

static void validate_command(int argc, char* argv[]) {
    fs::path model_path;
    fs::path data_dir;

    for (int i = 2; i < argc; ++i) {
        const string option = argv[i];

        if (option != "--model" && option != "--data-dir") {
            throw Error(ErrorKind::InvalidModel, "unknown option " + option);
        }

        if (i + 1 >= argc) {
            throw Error(ErrorKind::InvalidModel, "missing value for " + option);
        }

        const string value = argv[++i];

        if (value.empty() || value.rfind("--", 0) == 0) {
            throw Error(ErrorKind::InvalidModel, "missing value for " + option);
        }

        if (option == "--model") {
            if (!model_path.empty()) {
                throw Error(ErrorKind::InvalidModel, "duplicate --model");
            }

            model_path = value;
        } else {
            if (!data_dir.empty()) {
                throw Error(ErrorKind::InvalidModel, "duplicate --data-dir");
            }

            data_dir = value;
        }
    }

    if (model_path.empty()) {
        throw Error(ErrorKind::InvalidModel, "missing --model");
    }

    const Model model = read_model(model_path);
    prepare_model(model);

    if (!data_dir.empty()) {
        for (const auto& initializer : model.initializers) {
            const fs::path path = data_dir / initializer.data_file;
            validate_tensor_file(path, initializer.tensor.shape);
        }
    }
}

int main(int argc, char* argv[]) {
    try {
        if (argc < 2 || string(argv[1]) != "validate") {
            throw Error(ErrorKind::InvalidModel,
                        "usage: nnexec validate --model <path> [--data-dir <dir>]");
        }

        validate_command(argc, argv);
        return 0;
    } catch (const Error& error) {
        cerr << "error: " << error.what() << '\n';
        return static_cast<int>(error.kind);
    } catch (const bad_alloc&) {
        cerr << "error: memory allocation failed\n";
        return static_cast<int>(ErrorKind::Environment);
    }
}
