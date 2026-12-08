# Copyright (c) 2026 CyNCH Contributors
# SPDX-License-Identifier: MIT

add_executable(cynch-tests-vulkan
    main.cpp
    test_vk_session.cpp
    test_vk_xpbd.cpp
    test_vk_bake.cpp
)
target_link_libraries(cynch-tests-vulkan
    PRIVATE
        cynch::bake
        cynch::vk
        cynnl::vk_headless
        doctest::doctest
)
# Persistent pipeline cache of the GPU bakes (the CyNNL training pipelines are slow to compile).
target_compile_definitions(cynch-tests-vulkan
    PRIVATE
        CYNCH_TEST_PIPELINE_CACHE="${CMAKE_BINARY_DIR}/cynch_pipeline_cache.bin"
)
cynch_configure_target(cynch-tests-vulkan)
add_test(NAME cynch-tests-vulkan COMMAND cynch-tests-vulkan)
