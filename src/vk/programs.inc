// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Declarative list of every CyNCH Vulkan compute program compiled by Slang.
// Every shader is compiled with:
//   -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name
//
// CYNCH_PROGRAM(name, source, entry, profile, capabilities, defines)

CYNCH_PROGRAM(cynch_dynamics_step, "cynch_dynamics_step.slang", "main", "spirv_1_6", "", "")
CYNCH_PROGRAM(cynch_cloth_reconstruct, "cynch_cloth_reconstruct.slang", "main", "spirv_1_6", "", "CYNCH_PASS_RECONSTRUCT=1")
CYNCH_PROGRAM(cynch_cloth_trinormals, "cynch_cloth_reconstruct.slang", "main", "spirv_1_6", "", "CYNCH_PASS_TRINORMALS=1")
CYNCH_PROGRAM(cynch_cloth_normals, "cynch_cloth_reconstruct.slang", "main", "spirv_1_6", "", "CYNCH_PASS_NORMALS=1")
CYNCH_PROGRAM(cynch_hair_tangents, "cynch_hair_reconstruct.slang", "main", "spirv_1_6", "", "CYNCH_PASS_TANGENTS=1")
CYNCH_PROGRAM(cynch_hair_strands, "cynch_hair_reconstruct.slang", "main", "spirv_1_6", "", "CYNCH_PASS_STRANDS=1")
CYNCH_PROGRAM(cynch_xpbd_aero, "cynch_xpbd.slang", "main", "spirv_1_6", "", "CYNCH_PASS_AERO=1")
CYNCH_PROGRAM(cynch_xpbd_predict, "cynch_xpbd.slang", "main", "spirv_1_6", "", "CYNCH_PASS_PREDICT=1")
CYNCH_PROGRAM(cynch_xpbd_solve, "cynch_xpbd.slang", "main", "spirv_1_6", "", "CYNCH_PASS_SOLVE=1")
CYNCH_PROGRAM(cynch_xpbd_collide, "cynch_xpbd.slang", "main", "spirv_1_6", "", "CYNCH_PASS_COLLIDE=1")
CYNCH_PROGRAM(cynch_xpbd_finalize, "cynch_xpbd.slang", "main", "spirv_1_6", "", "CYNCH_PASS_FINALIZE=1")
CYNCH_PROGRAM(cynch_train_init, "cynch_train_rollout.slang", "main", "spirv_1_6", "", "CYNCH_PASS_INIT=1")
CYNCH_PROGRAM(cynch_train_prepare, "cynch_train_rollout.slang", "main", "spirv_1_6", "", "CYNCH_PASS_PREPARE=1")
CYNCH_PROGRAM(cynch_train_loss, "cynch_train_rollout.slang", "main", "spirv_1_6", "", "CYNCH_PASS_LOSS=1")
CYNCH_PROGRAM(cynch_train_reduce, "cynch_train_rollout.slang", "main", "spirv_1_6", "", "CYNCH_PASS_REDUCE=1")
