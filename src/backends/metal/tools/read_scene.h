#pragma once
#import "../engine/resident_step.h"
#include "read_mesh.h"

namespace resident
{
static std::pair<StepScene, Buffer> load_scene(id<MTLDevice> d, const std::filesystem::path& input)
{
    auto get = [&](const char* key)
    {
        NSData* data = [NSData dataWithContentsOfFile:@((input / key).c_str())];
        if(!data.length)
            throw std::runtime_error(key);
        return SurfaceProgram::bytes(d, data.bytes, data.length);
    };
    auto mesh=read_surface_mesh(d,input);
    MaterialPattern pattern{get("bulk/row"),
                            get("bulk/col"),
                            get("bulk/matrix"),
                            get("bulk/rhs"),
                            get("bulk/offsets"),
                            get("bulk/template"),
                            get("bulk/routes")};
    auto initial = get("initial"), base = SurfaceProgram::alloc(d, initial.length);
    auto      settings = *static_cast<const Settings*>(get("newton").contents);
    StepScene s{mesh,
                pattern,
                get("mesh/stiffness"),
                base,
                get("previous"),
                get("mat_ids"),
                get("mat_mode"),
                get("mat_types"),
                get("mat_pred"),
                get("mat_static"),
                get("layout"),
                get("geometry"),
                get("body"),
                get("local"),
                get("fixed"),
                get("mapping"),
                get("offsets"),
                get("vertices"),
                settings};
    s.fuseProduct=std::getenv("UIPC_SCENE_FUSE")!=nullptr;
    return {s, initial};
}
} // namespace resident
