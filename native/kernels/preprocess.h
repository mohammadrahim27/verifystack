// Camera frame (interleaved uint8) -> model input (planar float32).
// dst[c] = pixel[c] * scale[c] + bias[c]
#pragma once
#include <cstddef>
#include <cstdint>

extern "C" {
// swap_rb = 1 for BGR frames (OpenCV, most cameras) going into an RGB model.
void vs_preprocess(const uint8_t* src, size_t width, size_t height, size_t stride_bytes,
                   const float* scale, const float* bias, int swap_rb, float* dst);
// The plain C++ version. Always built, so any chip works and the fast one can be checked against it.
void vs_preprocess_ref(const uint8_t* src, size_t width, size_t height, size_t stride_bytes,
                       const float* scale, const float* bias, int swap_rb, float* dst);
// Which version vs_preprocess uses on this chip.
const char* vs_preprocess_impl();
}
