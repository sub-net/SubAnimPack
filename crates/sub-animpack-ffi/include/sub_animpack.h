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
#define SUB_ANIMPACK_VERSION_MINOR 3
#define SUB_ANIMPACK_VERSION_PATCH 1
#define SUB_ANIMPACK_VERSION_STRING "0.3.1"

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

/* The version is static. Error text and code belong to the calling thread.
 * Copy the read-only text before the next encode, open, sample or thread exit.
 * Each non-null array must fit PTRDIFF_MAX bytes in one live allocation,
 * with natural alignment. Outputs are exclusive, disjoint from all inputs
 * and handles, may be uninitialized and are written only on success.
 * Encode transfers ownership. Return the unchanged buffer once with free.
 * Open copies the bytes. Close each successful handle exactly once after
 * all uses. Null handles may be closed. Profiles 0/1/2 select log/48/32.
 * Sample lengths count joints. Supply one pose or 16 column-major floats
 * per joint. Times are finite seconds, translations are in metres. */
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
