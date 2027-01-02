#ifndef SUB_ROOMDSP_H
#define SUB_ROOMDSP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_ROOMDSP_VERSION_MAJOR 0
#define SUB_ROOMDSP_VERSION_MINOR 3
#define SUB_ROOMDSP_VERSION_PATCH 1
#define SUB_ROOMDSP_VERSION_STRING "0.3.1"

#define SUB_ROOMDSP_OK 0
#define SUB_ROOMDSP_ERR_NULL 1
#define SUB_ROOMDSP_ERR_INVALID 2
#define SUB_ROOMDSP_ERR_FORMAT 3
#define SUB_ROOMDSP_ERR_PANIC 4

#define SUB_ROOMDSP_MAX_SPEAKERS 32
#define SUB_ROOMDSP_MAX_HRTF_TAPS 1024
#define SUB_ROOMDSP_MIN_SAMPLE_RATE_HZ 8000
#define SUB_ROOMDSP_MAX_SAMPLE_RATE_HZ 768000

typedef struct SubRoomDspHandle SubRoomDspHandle;

typedef struct SubRoomDspParams {
    float sky_openness;
    float mfp_m;
    float abs_low;
    float abs_mid;
    float abs_high;
    float coupling;
    float rt60_s;
    float intensity;
} SubRoomDspParams;

/* sample_rate_hz must be in [8000, 768000]. hoa_order must be 1, 2, or 3. */
SubRoomDspHandle *sub_roomdsp_create(float sample_rate_hz, uint8_t hoa_order);
void sub_roomdsp_destroy(SubRoomDspHandle *handle);

/* Failed loads leave the previous engine state unchanged. */
int sub_roomdsp_load_srd1(SubRoomDspHandle *handle, const uint8_t *data, size_t len);
int sub_roomdsp_set_params(SubRoomDspHandle *handle, const SubRoomDspParams *params);

/*
 * send_mono, out_left, and out_right must be 4-byte aligned, hold `frames`
 * floats, and must not overlap. Overlap or misalignment returns
 * SUB_ROOMDSP_ERR_INVALID.
 */
int sub_roomdsp_process_block(
    SubRoomDspHandle *handle,
    const float *send_mono,
    float *out_left,
    float *out_right,
    size_t frames
);
int sub_roomdsp_decode_hoa_binaural(
    SubRoomDspHandle *handle,
    const float *hoa_frame,
    size_t hoa_channels,
    float *out_left,
    float *out_right
);

/* speaker_count must be in 1..=SUB_ROOMDSP_MAX_SPEAKERS. */
int sub_roomdsp_decode_hoa_vbap(
    const SubRoomDspHandle *handle,
    const float *hoa_frame,
    size_t hoa_channels,
    float *out_speakers,
    size_t speaker_count
);
int sub_roomdsp_error_code(const SubRoomDspHandle *handle);
const char *sub_roomdsp_error(const SubRoomDspHandle *handle);

#ifdef __cplusplus
}
#endif

#endif /* SUB_ROOMDSP_H */
