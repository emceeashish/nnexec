#pragma once

#include "model.h"
#include "shape.h"

#include <filesystem>
#include <string>
#include <unordered_map>

using namespace std;

using FileBindings = unordered_map<string, filesystem::path>;

void execute_model(const Model& model, const ExecutionPlan& plan,
                   const filesystem::path& data_dir,
                   const FileBindings& inputs, const FileBindings& outputs);