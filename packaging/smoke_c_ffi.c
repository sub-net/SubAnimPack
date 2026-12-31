#include "sub_animpack.h"

#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const char *ver = sub_animpack_version();
    if (!ver || ver[0] == '\0') {
        fprintf(stderr, "invalid version\n");
        return 1;
    }

    SubAnimBuffer blob = { NULL, 0 };
    if (sub_animpack_encode_synthetic(12, 48, 0, &blob) != SUB_ANIMPACK_OK) {
        fprintf(stderr, "encode failed: %s\n", sub_animpack_error());
        return 1;
    }

    SubAnimPackHandle *h = sub_animpack_open(blob.data, blob.len);
    if (!h) {
        fprintf(stderr, "open failed: %s\n", sub_animpack_error());
        sub_animpack_free(blob);
        return 1;
    }

    SubAnimJointPose poses[12];
    if (sub_animpack_sample_pose(h, 0, 0.5f, poses, 12) != SUB_ANIMPACK_OK) {
        fprintf(stderr, "sample_pose failed: %s\n", sub_animpack_error());
        sub_animpack_close(h);
        sub_animpack_free(blob);
        return 1;
    }

    float mats[12 * 16];
    if (sub_animpack_sample_fk(h, 0, 0.5f, mats, 12) != SUB_ANIMPACK_OK) {
        fprintf(stderr, "sample_fk failed: %s\n", sub_animpack_error());
        sub_animpack_close(h);
        sub_animpack_free(blob);
        return 1;
    }

    sub_animpack_close(h);
    sub_animpack_free(blob);
    printf("smoke_c_ffi: OK (version %s)\n", ver);
    return 0;
}
