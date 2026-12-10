#include "AprilTagBridge.h"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wstrict-prototypes"
#include "apriltag.h"
#include "tag36h11.h"
#pragma clang diagnostic pop
#include <stdlib.h>
#include <string.h>

typedef struct {
    apriltag_family_t *family;
    apriltag_detector_t *detector;
    uint8_t *scratch;
    size_t scratch_capacity;
    int32_t width, height;
    int32_t max_hamming;
} sm_context;

void *sm_tag_create(void) {
    sm_context *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->family = tag36h11_create();
    ctx->detector = apriltag_detector_create();
    if (!ctx->family || !ctx->detector) {
        sm_tag_destroy(ctx);
        return NULL;
    }
    ctx->max_hamming = 1;
    apriltag_detector_add_family_bits(ctx->detector, ctx->family, 2);
    ctx->detector->quad_decimate = 2.0;
    ctx->detector->nthreads = 2;
    ctx->detector->refine_edges = true;
    return ctx;
}
int32_t sm_tag_configure(void *handle, float quad_decimate, int32_t max_hamming) {
    sm_context *ctx = handle;
    if (!ctx || !ctx->detector) return -1;
    if (!(quad_decimate >= 1.0f && quad_decimate <= 4.0f)) return -1;
    if (max_hamming < 0 || max_hamming > 2) return -1;
    ctx->detector->quad_decimate = quad_decimate;
    ctx->max_hamming = max_hamming;
    return 0;
}
void sm_tag_destroy(void *handle) {
    sm_context *ctx = handle;
    if (!ctx) return;
    if (ctx->detector) apriltag_detector_destroy(ctx->detector);
    if (ctx->family) tag36h11_destroy(ctx->family);
    free(ctx->scratch);
    free(ctx);
}
int32_t sm_tag_copy_luma(void *handle, const uint8_t *pixels, int32_t width,
                         int32_t height, int32_t stride) {
    sm_context *ctx = handle;
    if (!ctx) return -1;
    ctx->width = 0;
    // Quad thresholding needs at least one 4x4 tile after 2x decimation.
    if (!pixels || width < 8 || height < 8 || stride < width ||
        width > 8192 || height > 8192) return -1;
    size_t size = (size_t)width * height;
    int grew = size > ctx->scratch_capacity;
    if (grew) {
        uint8_t *next = realloc(ctx->scratch, size);
        if (!next) return -1;
        ctx->scratch = next;
        ctx->scratch_capacity = size;
    }
    if (stride == width) memcpy(ctx->scratch, pixels, size);
    else for (int32_t y = 0; y < height; y++)
        memcpy(ctx->scratch + (size_t)y * width, pixels + (size_t)y * stride, width);
    ctx->width = width;
    ctx->height = height;
    return grew;
}
int32_t sm_tag_detect(void *handle, double *records, int32_t capacity) {
    sm_context *ctx = handle;
    if (!ctx || !ctx->width || !records || capacity <= 0) return -1;
    // AprilTag takes mutable input. Never pass a borrowed camera plane here.
    image_u8_t im = { .width = ctx->width, .height = ctx->height,
                      .stride = ctx->width, .buf = ctx->scratch };
    ctx->width = 0;
    zarray_t *detections = apriltag_detector_detect(ctx->detector, &im);
    if (!detections) return -1;
    int total = zarray_size(detections);
    int n = 0;
    for (int i = 0; i < total; i++) {
        apriltag_detection_t *d = NULL;
        zarray_get(detections, i, &d);
        if (!d || d->hamming > ctx->max_hamming) continue;
        if (n >= capacity) {
            apriltag_detections_destroy(detections);
            return -2;
        }
        double *p = records + 13 * n;
        p[0] = d->id; p[1] = d->hamming; p[2] = d->decision_margin;
        p[3] = d->c[0]; p[4] = d->c[1];
        for (int j = 0; j < 4; j++) {
            p[5 + 2 * j] = d->p[j][0]; p[6 + 2 * j] = d->p[j][1];
        }
        n++;
    }
    apriltag_detections_destroy(detections);
    return n;
}
