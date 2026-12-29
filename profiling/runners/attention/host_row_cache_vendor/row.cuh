#pragma once
// The deployment layout is 576 B (36 x 16 B). The legacy fp8_ds_mla
// layout is 656 B (41 x 16 B). Each module specializes a single width once
// at setup, so address math and tail predication remain compile-time constants.
#ifndef HS_ROW_BYTES
#define HS_ROW_BYTES 656
#endif
#define HS_STR1(x) #x
#define HS_STR(x) HS_STR1(x)
#define HS_ROW_IMM HS_STR(HS_ROW_BYTES)
constexpr int kRowBytes=HS_ROW_BYTES, kRowVec=kRowBytes/16, kRowTail=kRowVec-32;
static_assert(kRowBytes==576 || kRowBytes==656);
