// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include <cynnl/core/executor.hpp>

int main(int argc, char** argv) {
    doctest::Context ctx(argc, argv);
    const int rc = ctx.run();
    cynnl::shutdownThreadPool();
    return rc;
}
