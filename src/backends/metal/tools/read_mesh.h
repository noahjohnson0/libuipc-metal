#pragma once
#include "../engine/resident_surface.h"
#include <cmath>
#include <filesystem>
#include <stdexcept>

inline resident::SurfaceMesh read_surface_mesh(id<MTLDevice> d,const std::filesystem::path& input)
{
    auto get = [&](const char* key){
        NSData* data=[NSData dataWithContentsOfFile:@((input/key).c_str())];
        if(!data.length)throw std::runtime_error(key);
        return resident::SurfaceProgram::bytes(d,data.bytes,data.length);
    };
    auto        mask = get("mesh/mask"), params = get("mesh/settings");
    resident::SurfaceMesh mesh{get("mesh/points"),
                     get("mesh/edges"),
                     get("mesh/triangles"),
                     get("mesh/rest"),
                     get("mesh/vertex_params"),
                     get("mesh/ownership"),
                     mask,
                     get("mesh/self"),
                     get("mesh/coeff"),
                     params,
                     static_cast<unsigned>(sqrt(mask.length / 4)),
                     *(float*)get("mesh/margin").contents};
    mesh.canonicalEdgeInZ = std::filesystem::exists(input / "mesh/edge_rank_format");
    return mesh;
}
