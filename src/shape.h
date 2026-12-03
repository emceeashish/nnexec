#pragma once

#include "model.h"

#include <string>
#include <unordered_map>
#include <vector>

using namespace std;

struct ExecutionPlan {
    vector<int> order;
    unordered_map<string, Shape> shapes;
};

ExecutionPlan prepare_model(const Model& model);