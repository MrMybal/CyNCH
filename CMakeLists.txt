cmake_minimum_required(VERSION 3.23)

project(CyNCH
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Cloth / Hair - real-time recurrent neural cloth and hair simulation built on CyNNL 0.4.0 (C++20 + Slang + Vulkan 1.3/1.4)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNCH_ENABLE_VULKAN      "Build Vulkan 1.3/1.4 + Slang runtime (cynch_vk)"           ON)
option(CYNCH_EMBED_SPIRV        "Embed compiled SPIR-V shaders into cynch_vk"                ON)
option(CYNCH_BUILD_BAKE_CLI     "Build the cynch-bake CLI executable"                        ${PROJECT_IS_TOP_LEVEL})
option(CYNCH_BUILD_TESTS        "Build CPU (and Vulkan) tests"                               ${PROJECT_IS_TOP_LEVEL})
option(CYNCH_BUILD_BENCHMARKS   "Build Vulkan benchmarks (requires Vulkan)"                  ${PROJECT_IS_TOP_LEVEL})
option(CYNCH_WARNINGS_AS_ERRORS "Treat compiler warnings as errors (/WX, -Werror)"           OFF)
option(CYNCH_INSTALL            "Generate install rules and the CyNCH CMake package (requires CYNCH_USE_INSTALLED_CYNNL=ON)" OFF)

set(CYNCH_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory containing the CyNCH public Slang module (import cynch;)")

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

include(GNUInstallDirs)

# Included by path so CyNNL's own CMAKE_MODULE_PATH lookups are never shadowed.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ImportCyNNL.cmake")

# ---------------------------------------------------------------------------
# Warning / optimization flags (PRIVATE: nothing leaks to consumers)
# ---------------------------------------------------------------------------
function(cynch_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNCH_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNCH_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Generated version header
# ---------------------------------------------------------------------------
set(CYNCH_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")
configure_file(include/cynch/version.hpp.in "${CYNCH_GENERATED_INCLUDE_DIR}/cynch/version.hpp" @ONLY)

# ---------------------------------------------------------------------------
# Target: cynch_core (ALIAS cynch::core) - 100% C++20, zero Vulkan
# ---------------------------------------------------------------------------
add_library(cynch_core STATIC
    src/core/math.cpp
    src/core/collision.cpp
    src/core/rig.cpp
    src/core/xpbd.cpp
    src/core/pca.cpp
    src/core/features.cpp
    src/core/format.cpp
    src/core/cpu_session.cpp
    src/core/obj.cpp
)
add_library(cynch::core ALIAS cynch_core)

target_include_directories(cynch_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNCH_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynch_core PUBLIC cxx_std_20)
target_link_libraries(cynch_core PUBLIC cynnl::core)
set_target_properties(cynch_core PROPERTIES EXPORT_NAME core DEBUG_POSTFIX d)
cynch_configure_target(cynch_core)

# ---------------------------------------------------------------------------
# Target: cynch_vk (ALIAS cynch::vk) - Vulkan 1.3/1.4 + Slang (optional)
# ---------------------------------------------------------------------------
if(CYNCH_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Target: cynch_bake (ALIAS cynch::bake) + CLI cynch-bake
# ---------------------------------------------------------------------------
add_library(cynch_bake STATIC
    src/bake/dataset.cpp
    src/bake/trainer.cpp
    src/bake/baker.cpp
)
add_library(cynch::bake ALIAS cynch_bake)

target_include_directories(cynch_bake
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNCH_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynch_bake PUBLIC cxx_std_20)
target_link_libraries(cynch_bake PUBLIC cynch::core)
if(CYNCH_ENABLE_VULKAN AND TARGET cynch::vk)
    target_link_libraries(cynch_bake PUBLIC cynch::vk)
    target_compile_definitions(cynch_bake PUBLIC CYNCH_HAS_VULKAN=1)
    if(TARGET cynnl::vk_headless)
        target_link_libraries(cynch_bake PUBLIC cynnl::vk_headless)
        target_compile_definitions(cynch_bake PUBLIC CYNCH_HAS_VK_HEADLESS=1)
        target_sources(cynch_bake PRIVATE src/bake/baker_gpu.cpp)
    else()
        target_compile_definitions(cynch_bake PUBLIC CYNCH_HAS_VK_HEADLESS=0)
    endif()
else()
    target_compile_definitions(cynch_bake PUBLIC CYNCH_HAS_VULKAN=0 CYNCH_HAS_VK_HEADLESS=0)
endif()
set_target_properties(cynch_bake PROPERTIES EXPORT_NAME bake DEBUG_POSTFIX d)
cynch_configure_target(cynch_bake)

if(CYNCH_BUILD_BAKE_CLI)
    add_executable(cynch-bake src/bake/main_cli.cpp)
    target_link_libraries(cynch-bake PRIVATE cynch::bake)
    cynch_configure_target(cynch-bake)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
set(CYNCH_HAS_VK_HEADLESS FALSE)
if(TARGET cynnl::vk_headless)
    set(CYNCH_HAS_VK_HEADLESS TRUE)
endif()

if(CYNCH_BUILD_TESTS)
    enable_testing()

    add_executable(cynch-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_math_collision.cpp
        tests/cpu/test_format.cpp
        tests/cpu/test_pca.cpp
        tests/cpu/test_xpbd.cpp
        tests/cpu/test_session_stability.cpp
        tests/cpu/test_bake.cpp
    )
    target_link_libraries(cynch-tests-cpu PRIVATE cynch::bake doctest::doctest)
    cynch_configure_target(cynch-tests-cpu)
    add_test(NAME cynch-tests-cpu COMMAND cynch-tests-cpu)

    if(CYNCH_ENABLE_VULKAN AND TARGET cynch::vk AND CYNCH_HAS_VK_HEADLESS
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(CYNCH_BUILD_BENCHMARKS AND CYNCH_ENABLE_VULKAN AND TARGET cynch::vk AND CYNCH_HAS_VK_HEADLESS
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()

# ---------------------------------------------------------------------------
# Install / Export
# ---------------------------------------------------------------------------
if(CYNCH_INSTALL)
    include(CMakePackageConfigHelpers)

    set(CYNCH_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/CyNCH" CACHE STRING
        "Install directory of the CyNCH CMake package")
    set(CYNCH_INSTALL_SLANGDIR "${CMAKE_INSTALL_DATADIR}/cynch/slang" CACHE STRING
        "Install directory of the public Slang module")

    set(_cynch_install_targets cynch_core cynch_bake)
    if(TARGET cynch_vk)
        list(APPEND _cynch_install_targets cynch_vk)
    endif()

    install(TARGETS ${_cynch_install_targets}
        EXPORT CyNCHTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
    set(_cynch_header_excludes "")
    if(NOT TARGET cynch_vk)
        set(_cynch_header_excludes PATTERN "vk" EXCLUDE)
    endif()
    install(DIRECTORY include/cynch
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp"
        ${_cynch_header_excludes}
    )
    install(FILES "${CYNCH_GENERATED_INCLUDE_DIR}/cynch/version.hpp"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cynch"
    )
    install(DIRECTORY "${CYNCH_PUBLIC_SLANG_DIR}/"
        DESTINATION "${CYNCH_INSTALL_SLANGDIR}"
        FILES_MATCHING PATTERN "*.slang"
    )
    install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/cynch/licenses" RENAME CyNCH-LICENSE)
    install(EXPORT CyNCHTargets
        NAMESPACE cynch::
        FILE CyNCHTargets.cmake
        DESTINATION "${CYNCH_INSTALL_CMAKEDIR}"
    )
    configure_package_config_file(cmake/CyNCHConfig.cmake.in
        "${PROJECT_BINARY_DIR}/CyNCHConfig.cmake"
        INSTALL_DESTINATION "${CYNCH_INSTALL_CMAKEDIR}"
        PATH_VARS CYNCH_INSTALL_SLANGDIR
    )
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/CyNCHConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion
    )
    install(FILES
        "${PROJECT_BINARY_DIR}/CyNCHConfig.cmake"
        "${PROJECT_BINARY_DIR}/CyNCHConfigVersion.cmake"
        DESTINATION "${CYNCH_INSTALL_CMAKEDIR}"
    )
endif()
