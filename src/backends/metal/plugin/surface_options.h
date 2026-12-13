#pragma once
#include "../engine/resident_surface.h"
#include <cstdlib>
#include <string_view>

namespace resident
{
// Read once at scene construction. The same switches are used by the frame
// driver so direct and public-engine A/B runs select identical programs.
inline bool surface_option(const char* name, bool defaultValue)
{
    auto value=std::getenv(name);
    return value ? std::string_view(value)=="1" : defaultValue;
}
inline SurfaceMesh::Search surface_search_options(bool ordered, bool coherentRefit)
{
    SurfaceMesh::Search options;
    options.slots=surface_option("UIPC_SURFACE_SLOTS", ordered);
    options.atomicRefit=surface_option("UIPC_SURFACE_REFIT", ordered && coherentRefit);
    options.simd=surface_option("UIPC_SURFACE_SIMD", ordered);
    options.stride=surface_option("UIPC_SURFACE_STRIDE", ordered);
    if(options.simd && !ordered)
        throw std::invalid_argument("SIMD contact traversal requires ordered contacts");
    auto slots=[](const char* key,unsigned fallback){
        const char* value=std::getenv(key);
        if(!value)return fallback;
        std::size_t used=0;
        auto n=std::stoul(value,&used);
        if(used!=std::string_view(value).size() || !n || n>UINT32_MAX)
            throw std::invalid_argument("invalid swept contact slot count");
        return static_cast<unsigned>(n);
    };
    options.sweptSlots=slots("UIPC_SURFACE_SWEEP_SLOTS",options.sweptSlots);
    options.discreteSlots=slots("UIPC_SURFACE_DISCRETE_SLOTS",options.discreteSlots);
    return options;
}
}
