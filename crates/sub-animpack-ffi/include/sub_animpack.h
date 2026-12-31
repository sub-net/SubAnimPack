/*
 * SubAnimPack C99 FFI header
 * Copyright (c) 2026 Sub-Net e.U. and SubAnimPack contributors
 * License: MITNC-1.1 (see LICENSE)
 */

#ifndef SUB_ANIMPACK_H
#define SUB_ANIMPACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_ANIMPACK_VERSION_MAJOR 0
#define SUB_ANIMPACK_VERSION_MINOR 1
#define SUB_ANIMPACK_VERSION_PATCH 0
#define SUB_ANIMPACK_VERSION_STRING "0.1.0"

#define SUB_ANIMPACK_OK 0
#define SUB_ANIMPACK_ERR_NULL -1
#define SUB_ANIMPACK_ERR_ARG -2
#define SUB_ANIMPACK_ERR_CODEC -3
#define SUB_ANIMPACK_ERR_PANIC -4

typedef struct SubAnimPackHandle SubAnimPackHandle;

typedef struct SubAnimBuffer {
    uint8_t *data;
    size_t len;
} SubAnimBuffer;

typedef struct SubAnimJointPose {
    float translation[3];
    float rotation_xyzw[4];
} SubAnimJointPose;

const char *sub_animpack_version(void);
int32_t sub_animpack_error_code(void);
const char *sub_animpack_error(void);
void sub_animpack_free(SubAnimBuffer buf);

int32_t sub_animpack_encode_synthetic(
    uint16_t joint_count,
    uint32_t frame_count,
    uint8_t profile,
    SubAnimBuffer *out_sap1);

SubAnimPackHandle *sub_animpack_open(const uint8_t *bytes, size_t len);
void sub_animpack_close(SubAnimPackHandle *handle);

int32_t sub_animpack_sample_pose(
    const SubAnimPackHandle *handle,
    uint32_t clip_idx,
    float time_s,
    SubAnimJointPose *out_poses,
    size_t out_len);

int32_t sub_animpack_sample_fk(
    const SubAnimPackHandle *handle,
    uint32_t clip_idx,
    float time_s,
    float *out_mats16,
    size_t out_joint_len);

#ifdef __cplusplus
}
#endif

#endif /* SUB_ANIMPACK_H */
