// void vs_row_neon(const uint8_t* src, float* a, float* b, float* c,
//                  size_t blocks_of_16, const float* scale, const float* bias)
//                  x0, x1, x2, x3, x4, x5, x6
// 16 pixels per loop. Works on every 64-bit ARM chip. Uses only registers the
// ARM calling convention lets a function overwrite (v0-v7, v16-v31).

.macro CHANNEL in, scale, bias, dst
    ushll   v3.8h,  \in\().8b,  #0          // uint8 -> uint16
    ushll2  v4.8h,  \in\().16b, #0
    ushll   v16.4s, v3.4h, #0               // uint16 -> uint32
    ushll2  v17.4s, v3.8h, #0
    ushll   v18.4s, v4.4h, #0
    ushll2  v19.4s, v4.8h, #0
    ucvtf   v16.4s, v16.4s                  // -> float
    ucvtf   v17.4s, v17.4s
    ucvtf   v18.4s, v18.4s
    ucvtf   v19.4s, v19.4s
    fmul    v16.4s, v16.4s, \scale\().4s    // separate multiply and add, to
    fmul    v17.4s, v17.4s, \scale\().4s    // round exactly like the C++ version
    fmul    v18.4s, v18.4s, \scale\().4s
    fmul    v19.4s, v19.4s, \scale\().4s
    fadd    v16.4s, v16.4s, \bias\().4s
    fadd    v17.4s, v17.4s, \bias\().4s
    fadd    v18.4s, v18.4s, \bias\().4s
    fadd    v19.4s, v19.4s, \bias\().4s
    st1     {v16.4s, v17.4s, v18.4s, v19.4s}, [\dst], #64
.endm

    .text
    .align  4
    .global vs_row_neon
    .type   vs_row_neon, %function
vs_row_neon:
    ld3r    {v20.4s, v21.4s, v22.4s}, [x5]
    ld3r    {v23.4s, v24.4s, v25.4s}, [x6]
1:
    ld3     {v0.16b, v1.16b, v2.16b}, [x0], #48   // split into 3 channels
    CHANNEL v0, v20, v23, x1
    CHANNEL v1, v21, v24, x2
    CHANNEL v2, v22, v25, x3
    subs    x4, x4, #1
    b.ne    1b
    ret
    .size   vs_row_neon, . - vs_row_neon
    .section .note.GNU-stack, "", %progbits
