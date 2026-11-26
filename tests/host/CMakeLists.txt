cmake_minimum_required(VERSION 3.25)
project(ActkvPortHost LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()
get_filename_component(PORT_ROOT "../.." ABSOLUTE)
set(NINFER_ROOT "${PORT_ROOT}/sources/ninfer")
find_package(Threads REQUIRED)
add_subdirectory("${PORT_ROOT}/sources/kvmem/kvmem" kvmem-core EXCLUDE_FROM_ALL)
add_executable(actkv_policy_test actkv_policy_test.cpp)
target_include_directories(actkv_policy_test PRIVATE "${NINFER_ROOT}/include" "${NINFER_ROOT}/src")
target_link_libraries(actkv_policy_test PRIVATE kvmem)
add_test(NAME actkv_policy_test COMMAND actkv_policy_test)
add_subdirectory("${NINFER_ROOT}/third_party/llama-jinja" llama-jinja)
target_include_directories(ninfer_jinja PRIVATE "${NINFER_ROOT}/third_party" "${NINFER_ROOT}/src")
target_compile_definitions(ninfer_jinja PRIVATE UTF8PROC_STATIC)
add_library(actkv_render_support STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/render_test_stubs.cpp"
    "${NINFER_ROOT}/src/runtime/engine/public_types.cpp"
    "${NINFER_ROOT}/src/text/jinja.cpp"
    "${NINFER_ROOT}/src/text/unicode.cpp"
    "${NINFER_ROOT}/src/models/qwen3_5/frontend/chat_template.cpp"
    "${NINFER_ROOT}/src/models/qwen3_5/frontend/prompt_layout.cpp"
    "${NINFER_ROOT}/third_party/utf8proc/utf8proc.c")
target_include_directories(actkv_render_support PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/stub_include"
    "${NINFER_ROOT}/include" "${NINFER_ROOT}/src" "${NINFER_ROOT}/third_party"
    "${NINFER_ROOT}/third_party/spdlog/include"
    "${NINFER_ROOT}/third_party/xgrammar/include"
    "${PORT_ROOT}/sources/kvmem/kvmem/include")
target_compile_definitions(actkv_render_support PUBLIC UTF8PROC_STATIC)
target_link_libraries(actkv_render_support PUBLIC ninfer_jinja Threads::Threads)
add_executable(actkv_render_test actkv_render_test.cpp)
target_link_libraries(actkv_render_test PRIVATE actkv_render_support)
add_test(NAME actkv_render_test COMMAND actkv_render_test)
# Compile the changed CPU-facing integration paths without linking a CUDA engine.
add_library(actkv_host_integration OBJECT
    "${NINFER_ROOT}/src/models/qwen3_5/frontend/frontend.cpp"
    "${NINFER_ROOT}/apps/cli/options.cpp"
    "${NINFER_ROOT}/src/serve/serve_options.cpp")
target_include_directories(actkv_host_integration PRIVATE "${NINFER_ROOT}/apps/cli")
target_link_libraries(actkv_host_integration PRIVATE actkv_render_support)
