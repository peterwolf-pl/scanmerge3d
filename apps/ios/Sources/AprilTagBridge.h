#ifndef SCANMERGE_APRILTAG_BRIDGE_H
#define SCANMERGE_APRILTAG_BRIDGE_H
#include <stdint.h>
void *sm_tag_create(void);
void sm_tag_destroy(void *handle);
/* Configure quad decimation [1.0..4.0] and maximum Hamming bits [0..2] for tag36h11. */
int32_t sm_tag_configure(void *handle, float quad_decimate, int32_t max_hamming);
/* Serial context. Copy only active pixels, then release the source lock.
   Returns 1 on scratch growth, 0 on reuse, -1 on invalid input/allocation failure. */
int32_t sm_tag_copy_luma(void *handle, const uint8_t *pixels, int32_t width,
                         int32_t height, int32_t stride);
/* Consumes the copied image. Each record: ID, Hamming, margin, center X/Y,
   four native corner X/Y pairs. */
int32_t sm_tag_detect(void *handle, double *records, int32_t capacity);
#endif
