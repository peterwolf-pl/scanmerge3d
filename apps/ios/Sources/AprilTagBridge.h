#ifndef SCANMERGE_APRILTAG_BRIDGE_H
#define SCANMERGE_APRILTAG_BRIDGE_H
#include <stdint.h>
void *sm_tag_create(void);
void sm_tag_destroy(void *handle);
/* Each record: ID, Hamming, margin, center X/Y, four native corner X/Y pairs. */
int32_t sm_tag_detect(void *handle, const uint8_t *pixels, int32_t width,
                      int32_t height, int32_t stride, double *records, int32_t capacity);
#endif
