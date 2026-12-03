# nnexec

`nnexec` is a C++17 command-line program that executes static float32 neural
network graphs on the CPU. It supports Conv, MatMul, Softmax, Add, Sub and Mul.

## Build and test on Windows

Install Visual Studio 2026 with the C++ desktop workload. Use a CMake version
that lists `Visual Studio 18 2026` in `cmake --help`. The first configure
downloads nlohmann/json and GoogleTest.

```bat
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

## Build and test with Docker

From the repository root:

```sh
docker build -t nnexec .
docker run --rm nnexec
```

To run the complete CI script with a fresh build directory inside the container:

```sh
docker run --rm nnexec bash -c "rm -rf /app/build && ./ci.sh"
```

## Validate and run a model

From the repository root on Windows:

```bat
build\Release\nnexec.exe validate --model tests\matmul_small\model.json
build\Release\nnexec.exe validate --model tests\matmul_small\model.json --data-dir tests\matmul_small
build\Release\nnexec.exe run --model tests\matmul_small\model.json --data-dir tests\matmul_small --input x=tests\matmul_small\x.bin --output y=build\actual_y.bin
build\Release\compare_tensors.exe build\actual_y.bin tests\matmul_small\expected_y.bin
```

To run the same MatMul example in Docker and verify the result:

```sh
docker run --rm nnexec bash -c "./build/nnexec run --model tests/matmul_small/model.json --data-dir tests/matmul_small --input x=tests/matmul_small/x.bin --output y=/tmp/y.bin && ./build/compare_tensors /tmp/y.bin tests/matmul_small/expected_y.bin"
```

`validate` checks the model, graph dependencies and inferred shapes.
Providing `--data-dir` also checks initializer file sizes.

`run` takes a model, a data directory, and exactly one binding per declared
input and output. Repeat `--input` or `--output` for additional tensors.
Initializer filenames are resolved relative to `--data-dir`.

Tensor files contain little endian float32 values in row-major order, with
no header. Successful commands are silent. Diagnostics go to stderr.
Exit codes are 0 for success, 1 for environment failures, and 2 for invalid
models or bindings.

## Tests

The full CTest command runs the unit tests, CLI checks and model fixtures.

| Model | What it exercises |
| --- | --- |
| `matmul_small` | Matrix multiplication and CLI bindings |
| `branch_broadcast` | Reversed node order, branching, broadcasting and two outputs |
| `softmax_axis0` | Column-wise Softmax with large positive and negative inputs |
| `conv_padded` | Convolution with stride, dilation and asymmetric padding |
| `invalid_cycle` | A dependency cycle |
| `invalid_shape` | Incompatible MatMul inner dimensions |

Inputs, weights and expected outputs are committed under `tests/`.
The expected values were calculated independently of the executor.
To regenerate the binary files after editing the fixture values:

```sh
python scripts/generate_fixtures.py
```

Python is only used to regenerate fixture data. CMake, CTest and the
executor use the committed files directly.

## Design and limitations

Parsing reads the JSON into model structures. Graph validation resolves
tensor names and determines execution order. Shape inference checks the
operands and computes each node's output shape. The executor loads the
tensors, calls the CPU kernels and writes the declared outputs.

The implementation uses static float32 shapes. Conv uses NCHW layout
and supports group 1. The kernels run serially. I kept the indexing loops
straightforward so I could verify their correctness. Intermediate tensors
stay in memory for the duration of a run. I left buffer reuse and parallel
kernels out to keep the implementation focused on correctness.

## Time spent

Approximately 30 hours.

## AI-assistant use

Used ChatGPT and Gemini selectively for initial code templates, checking edge cases against the specification, and troubleshooting CMake/Docker build issues.