#pragma once
#include "model.h"
#include <filesystem>

using namespace std;

Model read_model(const filesystem::path& path);
