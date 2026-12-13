#pragma once
#include <uipc/common/type_define.h>

namespace uipc
{
struct Vector2iLess
{
    bool operator()(const Vector2i& lhs, const Vector2i& rhs) const noexcept
    {
        return lhs.x() < rhs.x() || (lhs.x() == rhs.x() && lhs.y() < rhs.y());
    }
};
}  // namespace uipc
