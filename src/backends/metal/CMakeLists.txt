# Buildable numerical components of the Metal backend. Engine registration is
# deferred until advance/retrieve can service an ordinary dynamic scene.
enable_language(OBJCXX)
find_program(UIPC_XCRUN xcrun REQUIRED)
set(METAL_SHADER_SOURCES
    contact/active_simplex.metal
    contact/ccd.metal
    contact/friction.metal
    contact/normal.metal
    engine/resident_inputs.metal
    engine/resident_matrix.metal
    engine/resident_material.metal
    engine/resident_surface.metal
    engine/resident_control.metal
    engine/trial.metal
    engine/material_energy.metal
    geometry/dof_step.metal
    geometry/cloth.metal
    geometry/affine.metal
    geometry/membrane.metal
    linear_system/pcg.metal
    linear_system/pcg_pair.metal
    linear_system/mas_setup.metal
    linear_system/contact_assembly.metal)
set(UIPC_SURFACE_METAL_STD "metal3.2" CACHE STRING "MSL version for contact search (metal3.2 enables device-coherent refit)")
set(METAL_AIR_FILES)
foreach(shader IN LISTS METAL_SHADER_SOURCES)
    get_filename_component(name "${shader}" NAME_WE)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/${name}.air")
    set(shader_std metal3.1)
    if(name STREQUAL "resident_surface")
        set(shader_std "${UIPC_SURFACE_METAL_STD}")
    endif()
    add_custom_command(OUTPUT "${output}"
        COMMAND "${UIPC_XCRUN}" -sdk macosx metal "-std=${shader_std}" -fno-fast-math
                -c "${CMAKE_CURRENT_SOURCE_DIR}/${shader}" -o "${output}"
        DEPENDS "${shader}" engine/material_value.h contact/energy.h linear_system/csr_lanes.h engine/resident_control.h contact/active_class.h contact/additive_ccd.h contact/float_float.h contact/local_vector.h contact/normal_geometry.h geometry/project_psd.h
        VERBATIM)
    list(APPEND METAL_AIR_FILES "${output}")
endforeach()
set(UIPC_METAL_LIBRARY "${CMAKE_CURRENT_BINARY_DIR}/uipc.metallib")
add_custom_command(OUTPUT "${UIPC_METAL_LIBRARY}"
    COMMAND "${UIPC_XCRUN}" -sdk macosx metallib ${METAL_AIR_FILES} -o "${UIPC_METAL_LIBRARY}"
    DEPENDS ${METAL_AIR_FILES} VERBATIM)
set(UIPC_METAL_GRID_LIBRARY "${CMAKE_CURRENT_BINARY_DIR}/batch/grid.metallib")
add_custom_command(OUTPUT "${UIPC_METAL_GRID_LIBRARY}"
    COMMAND "${CMAKE_COMMAND}" -E env "UIPC_SURFACE_METAL_STD=${UIPC_SURFACE_METAL_STD}" bash "engine/batch/build_lib.sh" "${CMAKE_CURRENT_BINARY_DIR}/batch" ${METAL_SHADER_SOURCES}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS ${METAL_AIR_FILES} engine/batch/build_lib.sh engine/batch/generate.py engine/batch/schedule.metal engine/batch/product.metal
    VERBATIM)
add_custom_target(uipc_metal_kernels DEPENDS "${UIPC_METAL_LIBRARY}" "${UIPC_METAL_GRID_LIBRARY}")
add_library(uipc_metal_numerics STATIC linear_system/pcg.mm engine/resident_encoder.mm engine/resident_step.mm engine/batch/encoder.mm)
target_compile_options(uipc_metal_numerics PRIVATE -fobjc-arc)
set_target_properties(uipc_metal_numerics PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
target_link_libraries(uipc_metal_numerics PUBLIC "-framework Metal" "-framework Foundation")
add_dependencies(uipc_metal_numerics uipc_metal_kernels)
