-- Explicit Darwin target, like the CMake EXCLUDE_FROM_ALL numerical library.
target("uipc_metal_numerics")
    set_kind("static")
    set_default(false)
    set_languages("cxx20")
    add_files("linear_system/pcg.mm", "engine/resident_encoder.mm", "engine/resident_step.mm", "engine/batch/encoder.mm")
    add_mxxflags("-fobjc-arc")
    add_frameworks("Metal", "Foundation", {public = true})
    before_build(function (target)
        import("core.project.depend")
        local root = target:scriptdir()
        local sources = os.files(path.join(root, "*", "*.metal"))
        table.sort(sources)
        local headers = os.files(path.join(root, "*", "*.h"))
        local surface_std = os.getenv("UIPC_SURFACE_METAL_STD") or "metal3.2"
        local inputs = table.join(sources, headers)
        local output = path.join(target:targetdir(), "uipc.metallib")
        depend.on_changed(function ()
            local objects = {}
            os.mkdir(target:autogendir())
            os.mkdir(target:targetdir())
            for _, src in ipairs(sources) do
                local obj = path.join(target:autogendir(), path.basename(src) .. ".air")
                local std = path.filename(src) == "resident_surface.metal" and surface_std or "metal3.1"
                os.vrunv("xcrun", {"-sdk", "macosx", "metal", "-std=" .. std, "-fno-fast-math", "-c", src, "-o", obj})
                table.insert(objects, obj)
            end
            os.vrunv("xcrun", table.join({"-sdk", "macosx", "metallib"}, objects, {"-o", output}))
        end, {dependfile = target:dependfile(output), files = inputs, values = {surface_std}, changed = not os.isfile(output)})
        local batchdir = path.join(target:targetdir(), "batch")
        local batch = path.join(root, "engine", "batch")
        depend.on_changed(function ()
            os.vrunv("bash", table.join({path.join(batch, "build_lib.sh"), batchdir}, sources))
        end, {dependfile = target:dependfile(path.join(batchdir, "grid.metallib")),
              files = table.join(inputs, os.files(path.join(batch, "*.metal")), {path.join(batch, "build_lib.sh"), path.join(batch, "generate.py")}),
              values = {surface_std}, changed = not os.isfile(path.join(batchdir, "grid.metallib"))})
    end)
