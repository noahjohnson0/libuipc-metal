# Python-hosted Metal engine. Its host reads live scene geometry and dispatches
# the numerical Metal library in process.
enable_language(OBJCXX)
execute_process(COMMAND "${UIPC_PYTHON_EXECUTABLE_PATH}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE metal_pybind_dir OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(Python REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 CONFIG REQUIRED HINTS "${metal_pybind_dir}")
uipc_add_backend(metal)
target_sources(metal PRIVATE engine.cpp dispatch.mm)
target_link_libraries(metal PRIVATE pybind11::embed uipc_metal_numerics uipc::geometry)
set_target_properties(metal PROPERTIES OBJCXX_STANDARD 20)
set_source_files_properties(dispatch.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
uipc_target_set_relative_source_file(metal)
set(shader "${CMAKE_CURRENT_BINARY_DIR}/../uipc.metallib")
set(resources "${shader}" "${CMAKE_CURRENT_SOURCE_DIR}/cloth_engine.py")
add_custom_target(uipc_metal_runtime
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:metal>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${resources} "$<TARGET_FILE_DIR:metal>"
    DEPENDS uipc_metal_kernels ${resources})
add_dependencies(metal uipc_metal_runtime)
if(UIPC_BUILD_PYTHON_WHEEL)
    install(FILES ${resources} DESTINATION "${UIPC_INSTALL_DIR}")
else()
    set(metal_config "$<CONFIG>")
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(metal_config Release)
    endif()
    install(FILES ${resources} DESTINATION "${UIPC_INSTALL_DIR}/${metal_config}/bin")
endif()
