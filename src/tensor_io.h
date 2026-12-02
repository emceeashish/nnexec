#pragma once
#include "tensor.h"
#include <filesystem>

using namespace std;

long long validate_tensor_file(const filesystem::path& path,
                               const Shape& shape);

Tensor read_tensor(const filesystem::path& path,
                   const Shape& shape);

void write_tensor(const filesystem::path& path,
                  const Tensor& tensor);
