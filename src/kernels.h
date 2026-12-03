#pragma once

#include "model.h"
#include "tensor.h"

using namespace std;

void elementwise(Op op, const Tensor& a, const Tensor& b, Tensor& output);

void matmul(const Tensor& a, const Tensor& b, Tensor& output);

void softmax(const Tensor& input, long long axis, Tensor& output);

void conv2d(const Tensor& input, const Tensor& weights, const Tensor* bias,
            const ConvAttributes& attrs, Tensor& output);