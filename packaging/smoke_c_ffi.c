#include "sub_roomdsp.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    SubRoomDspHandle *h = sub_roomdsp_create(48000.0f, 2);
    if (h == NULL) {
        fprintf(stderr, "sub_roomdsp_create failed\n");
        return 1;
    }

    SubRoomDspParams p;
    p.sky_openness = 0.1f;
    p.mfp_m = 12.0f;
    p.abs_low = 0.2f;
    p.abs_mid = 0.3f;
    p.abs_high = 0.4f;
    p.coupling = 0.25f;
    p.rt60_s = 1.4f;
    p.intensity = 1.0f;

    if (sub_roomdsp_set_params(h, &p) != SUB_ROOMDSP_OK) {
        fprintf(stderr, "set_params error: %s\n", sub_roomdsp_error(h));
        sub_roomdsp_destroy(h);
        return 1;
    }

    float send[256];
    float out_l[256];
    float out_r[256];
    for (size_t i = 0; i < 256; ++i) {
        send[i] = (i == 0) ? 1.0f : 0.0f;
    }
    /* Leave stack outputs uninitialized; the FFI must write every sample. */
    if (sub_roomdsp_process_block(h, send, out_l, out_r, 256) != SUB_ROOMDSP_OK) {
        fprintf(stderr, "process_block error: %s\n", sub_roomdsp_error(h));
        sub_roomdsp_destroy(h);
        return 1;
    }

    for (size_t i = 0; i < 256; ++i) {
        if (!isfinite(out_l[i]) || !isfinite(out_r[i])) {
            fprintf(stderr, "non-finite sample at %lu\n", (unsigned long)i);
            sub_roomdsp_destroy(h);
            return 1;
        }
    }

    float *heap_l = (float *)malloc(256 * sizeof(float));
    float *heap_r = (float *)malloc(256 * sizeof(float));
    if (heap_l == NULL || heap_r == NULL) {
        fprintf(stderr, "malloc failed\n");
        free(heap_l);
        free(heap_r);
        sub_roomdsp_destroy(h);
        return 1;
    }
    if (sub_roomdsp_process_block(h, send, heap_l, heap_r, 256) != SUB_ROOMDSP_OK) {
        fprintf(stderr, "process_block malloc error: %s\n", sub_roomdsp_error(h));
        free(heap_l);
        free(heap_r);
        sub_roomdsp_destroy(h);
        return 1;
    }
    for (size_t i = 0; i < 256; ++i) {
        if (!isfinite(heap_l[i]) || !isfinite(heap_r[i])) {
            fprintf(stderr, "non-finite malloc sample at %lu\n", (unsigned long)i);
            free(heap_l);
            free(heap_r);
            sub_roomdsp_destroy(h);
            return 1;
        }
    }
    free(heap_l);
    free(heap_r);

    float hoa[9] = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.866f};
    float bl;
    float br;
    if (sub_roomdsp_decode_hoa_binaural(h, hoa, 9, &bl, &br) != SUB_ROOMDSP_OK) {
        fprintf(stderr, "decode_hoa_binaural failed\n");
        sub_roomdsp_destroy(h);
        return 1;
    }

    float spk[2];
    if (sub_roomdsp_decode_hoa_vbap(h, hoa, 9, spk, 2) != SUB_ROOMDSP_OK) {
        fprintf(stderr, "decode_hoa_vbap failed\n");
        sub_roomdsp_destroy(h);
        return 1;
    }
    if (!isfinite(spk[0]) || !isfinite(spk[1]) || !isfinite(bl) || !isfinite(br)) {
        fprintf(stderr, "non-finite decode output\n");
        sub_roomdsp_destroy(h);
        return 1;
    }

    if (sub_roomdsp_error_code(h) != SUB_ROOMDSP_OK) {
        fprintf(stderr, "unexpected error code\n");
        sub_roomdsp_destroy(h);
        return 1;
    }

    sub_roomdsp_destroy(h);
    printf("smoke_c_ffi: ok\n");
    return 0;
}
