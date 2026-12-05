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
    apriltag_detector_add_family_bits(ctx->detector, ctx->family, 1);
    ctx->detector->quad_decimate = 2.0;
    ctx->detector->nthreads = 2;
    ctx->detector->refine_edges = true;
    return ctx;
}
void sm_tag_destroy(void *handle) {
    sm_context *ctx = handle;
    if (!ctx) return;
    if (ctx->detector) apriltag_detector_destroy(ctx->detector);
    if (ctx->family) tag36h11_destroy(ctx->family);
    free(ctx);
}
int32_t sm_tag_detect(void *handle, const uint8_t *pixels, int32_t width,
                      int32_t height, int32_t stride, double *records, int32_t capacity) {
    sm_context *ctx = handle;
    if (!ctx || !pixels || !records || width <= 0 || height <= 0 ||
        stride < width || capacity <= 0 || width > 8192 || height > 8192) return -1;
    image_u8_t *im = image_u8_create(width, height);
    if (!im) return -1;
    for (int y=0;y<height;y++)
        memcpy(im->buf + (size_t)y * im->stride, pixels + (size_t)y * stride, width);
    zarray_t *detections = apriltag_detector_detect(ctx->detector, im);
    if (!detections) { image_u8_destroy(im); return -1; }
    int n = zarray_size(detections);
    if (n > capacity) {
        apriltag_detections_destroy(detections);
        image_u8_destroy(im);
        return -2;
    }
    for (int i=0;i<n;i++) {
        apriltag_detection_t *d = NULL;
        zarray_get(detections,i,&d);
        double *p = records + 13*i;
        p[0]=d->id; p[1]=d->hamming; p[2]=d->decision_margin;
        p[3]=d->c[0]; p[4]=d->c[1];
        for (int j=0;j<4;j++) {
            p[5+2*j]=d->p[j][0]; p[6+2*j]=d->p[j][1];
        }
    }
    apriltag_detections_destroy(detections);
    image_u8_destroy(im);
    return n;
}
