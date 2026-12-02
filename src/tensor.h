#pragma once

#include <vector>

using namespace std;

using Shape = vector<long long>;

long long element_count(const Shape& shape);

struct Tensor {
    Shape shape;
    vector<float> data;

    explicit Tensor(const Shape& dimensions);
};