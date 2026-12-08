# Copyright (c) 2026 CyNCH Contributors
# SPDX-License-Identifier: MIT

add_executable(cynch-bench main.cpp)
target_link_libraries(cynch-bench
    PRIVATE
        cynch::bake
        cynch::vk
        cynnl::vk_headless
)
cynch_configure_target(cynch-bench)
