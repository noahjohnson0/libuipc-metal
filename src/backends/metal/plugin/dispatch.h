#pragma once
#include <pybind11/pybind11.h>
#include <filesystem>

pybind11::object metal_dispatcher(const std::filesystem::path& metallib);
