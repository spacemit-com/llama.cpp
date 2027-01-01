#pragma once

#include "spacemit-context.h"
#if defined(RISCV64_SPACEMIT_IME2)
#    include "repack.h"
#    include "spe_kernels.h"
#endif

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>

#include <packed_ptr.hpp>

namespace spacemit_kernels {

#define BLOCK_QNK_LEN 256

template <int N> struct nrow_block_q2_k {
    // [4bit scale + 4bit zp] * N * 16
    uint8_t  scales[N * BLOCK_QNK_LEN / 16];
    // [b0, b16, b32, b48] [b1, b17, b33, b49] ... [b15, b31, b47, b63]
    // [b64, b80, b96, b112] ...[b79, b95, b111, b127]
    // [b128, b144, b160, b176] ...[b143, b159, b175, b191]
    // [b192, b208, b224, b240] ...[b207, b223, b239, b255]
    uint8_t  qs[N * BLOCK_QNK_LEN / 4];
    uint16_t scales16[N];
    uint16_t zeros16[N];
};

template <int N> struct nrow_block_q3_k {
    // [8bit scale] * N * 16
    int8_t   scales[N * 16];
    // [b0, b1, b2, b3, b4, b5, b6, b7] ... [b248, b249, b250, b251, b252, b253, b254, b255]
    uint8_t  hmask[N * BLOCK_QNK_LEN / 8];
    // [b0, b16, b32, b48] [b1, b17, b33, b49] ... [b15, b31, b47, b63]
    // [b64, b80, b96, b112] ...[b79, b95, b111, b127]
    // [b128, b144, b160, b176] ...[b143, b159, b175, b191]
    // [b192, b208, b224, b240] ...[b207, b223, b239, b255]
    uint8_t  qs[N * BLOCK_QNK_LEN / 4];
    uint16_t scales16[N];
};

template <int N> struct __attribute__((packed)) nrow_block_q5_1 {
    uint16_t scales16[N];
    uint8_t  zp[N];
    // n0 [bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7] ....
    uint8_t  qh[4 * N];
    // n0 [b0, b1], [b2, b3] ....  [b30, b31]
    // n1 [b0, b1], [b2, b3] ....  [b30, b31]
    uint8_t  qs[16 * N];
};

static_assert(sizeof(nrow_block_q5_1<1>) == sizeof(uint8_t) + 22, "wrong nrow_block_q5_1 block size/padding");

#if defined(RISCV64_SPACEMIT_IME2)
using q41_block = ggml::cpu::riscv64_spacemit::Q41Block<32, 32, 2>;
using q51_block = nrow_block_q5_1<32>;
using mlir::speir::spekernel::ime2::q41_zero_point_mode;
#endif

template <int N> struct __attribute__((packed)) nrow_block_q5_0 {
    uint16_t scales16[N];
    // n0 [bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7] ....
    uint8_t  qh[4 * N];
    // n0 [b0, b1], [b2, b3] ....  [b30, b31]
    // n1 [b0, b1], [b2, b3] ....  [b30, b31]
    uint8_t  qs[16 * N];
};

static_assert(sizeof(nrow_block_q5_0<1>) == 22, "wrong nrow_block_q5_0 block size/padding");

enum class a_pack : int {
    r1,     // one row per call, natural row layout
    r4,     // 4-row group, the family's natural group layout
    r8,     // 8-row group (k256 hp aligned family only)
    r4_al,  // 4-row group, aligned (SoA) layout
};

struct im2col_3x3_input {
    mlir::speir::PackedPtr<const float, mlir::speir::Tile2D<1, 1>> image;
    int64_t width, height, channels;
    int64_t out_width, out_height;
    size_t row_bytes, channel_bytes, batch_bytes;
};

using gemm_kernel_quantize_def = std::function<
    size_t(a_pack, size_t, const uint8_t *, const uint8_t *, const uint8_t *, float *, size_t, size_t, size_t, size_t)>;

using gemm_rows_def = std::function<
    size_t(a_pack, size_t, const uint8_t **, const uint8_t *, const uint8_t *, float **, size_t, size_t, size_t, size_t)>;

namespace ime1 {
size_t gemm_i8i4_k32(a_pack          ap,
                     size_t          blk_len,
                     const uint8_t * quant_a_ptr,
                     const uint8_t * quant_b_data,
                     const uint8_t * quant_b_zp,
                     float *         c_ptr,
                     size_t          count_m,
                     size_t          count_n,
                     size_t          k_blks,
                     size_t          ldc);

void quantize_a_i8_r1(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);

void quantize_a_i8_r4(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);

}  // namespace ime1

namespace ime2 {

// Concrete implementations accept the minimum alignment and equivalent layouts.
namespace detail {
// Single-tile implementation; the public entry keeps layout checking in the types.
void gemm_f32_tile(size_t           K,
                   const _Float16 * weight,
                   const _Float16 * in,
                   float *          out,
                   size_t           M,
                   size_t           N,
                   size_t           out_stride_elements,
                   bool             accumulate);

void gemm_kernel(
    mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<16, 8>> in,
    const std::array<int64_t, 2> &                                    in_stride,
    mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<32, 8>> weight,
    const std::array<int64_t, 2> &                                    weight_stride,
    mlir::speir::PackedPtr<
        _Float16,
        mlir::speir::TileLayout<mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>, mlir::speir::C<8>>> out,
    const std::array<int64_t, 2> &                                                                           out_stride,
    int64_t                                                                                                  M,
    int64_t                                                                                                  N,
    int64_t                                                                                                  K,
    bool                                                                                                     accumulate);

void gemm_kernel(mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<16, 8>> in,
                 const std::array<int64_t, 2> &                                    in_stride,
                 mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<32, 8>> weight,
                 const std::array<int64_t, 2> &                                    weight_stride,
                 mlir::speir::PackedPtr<_Float16, mlir::speir::Tile2D<1, 1>>       out,
                 const std::array<int64_t, 2> &                                    out_stride,
                 int64_t                                                           M,
                 int64_t                                                           N,
                 int64_t                                                           K,
                 bool                                                              accumulate);

void gemm_kernel(mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<16, 8>> in,
                 const std::array<int64_t, 2> & in_stride,
                 mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<32, 8>> weight,
                 const std::array<int64_t, 2> & weight_stride,
                 mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>> out,
                 const std::array<int64_t, 2> & out_stride,
                 int64_t M,
                 int64_t N,
                 int64_t K,
                 bool accumulate = false);

void reduce_kernel(
    mlir::speir::ConstPackedPtr<
        _Float16,
        mlir::speir::TileLayout<mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>, mlir::speir::C<8>>> in,
    const std::array<int64_t, 2> &                                                                           in_stride,
    mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>                                                 out,
    const std::array<int64_t, 2> &                                                                           out_stride,
    int64_t slice_count,
    int64_t m,
    int64_t n);

// Resolve the common single-tile case before crossing the translation-unit boundary.
// This avoids materializing three stride arrays and entering the generic M/N traversal.
template <typename in_type, typename weight_type, typename out_type>
[[gnu::always_inline]] inline bool gemm_single_tile(in_type                        in,
                                                    const std::array<int64_t, 2> & in_stride,
                                                    weight_type                    weight,
                                                    const std::array<int64_t, 2> & weight_stride,
                                                    out_type                       out,
                                                    const std::array<int64_t, 2> & out_stride,
                                                    int64_t                        M,
                                                    int64_t                        N,
                                                    int64_t                        K,
                                                    bool                           accumulate) {
    if constexpr (std::is_same_v<typename out_type::elem_t, float> && out_type::tile_r == 1 && out_type::tile_c == 1) {
        if (M > 0 && M <= 16 && N == 32 && K > 0 && K % 8 == 0 && in_stride[1] == 16 * 8 * sizeof(_Float16) &&
            weight_stride[1] == 32 * 8 * sizeof(_Float16) && out_stride[1] >= 32 * sizeof(float) &&
            out_stride[1] % sizeof(float) == 0) {
            gemm_f32_tile(K, weight.data(), in.data(), out.data(), M, N, out_stride[1] / sizeof(float), accumulate);
            return true;
        }
    }
    return false;
}
}  // namespace detail

// M, N, K are logical element counts for this GEMM call, including partial tiles;
// they describe the current submatrix when the caller splits a larger GEMM.
// Tile counts are derived internally from the pointer types.
// Byte strides follow the v2 MMT4D contract: inputs [M/N panel, K tile];
// dense output [M panel, row]; packed output [M panel, N tile].
// Input panels reserve full M/N/K tiles; K tails must be zero-padded, and inner K tiles are contiguous.
// Both layouts compute full tiles; dense tails are cropped on writeback, packed output keeps full tiles.
// F16 kernels overwrite C. F32 output also supports accumulation across K chunks.
template <typename in_type, typename weight_type, typename out_type>
[[gnu::always_inline]] inline auto gemm_kernel(in_type                        in,
                                               const std::array<int64_t, 2> & in_stride,
                                               weight_type                    weight,
                                               const std::array<int64_t, 2> & weight_stride,
                                               out_type                       out,
                                               const std::array<int64_t, 2> & out_stride,
                                               int64_t                        M,
                                               int64_t                        N,
                                               int64_t                        K,
                                               bool                           accumulate = false)
    -> decltype(detail::gemm_kernel(in, in_stride, weight, weight_stride, out, out_stride, M, N, K, accumulate)) {
    if (!detail::gemm_single_tile(in, in_stride, weight, weight_stride, out, out_stride, M, N, K, accumulate)) {
        detail::gemm_kernel(in, in_stride, weight, weight_stride, out, out_stride, M, N, K, accumulate);
    }
}

// Each [M panel, N tile] input cell holds slice_count contiguous packed tiles.
// in_stride locates cells in bytes; dense out_stride is [M panel, row] in bytes.
template <typename in_type, typename out_type>
auto reduce_kernel(in_type                        in,
                   const std::array<int64_t, 2> & in_stride,
                   out_type                       out,
                   const std::array<int64_t, 2> & out_stride,
                   int64_t                        slice_count,
                   int64_t                        m,
                   int64_t n) -> decltype(detail::reduce_kernel(in, in_stride, out, out_stride, slice_count, m, n)) {
    detail::reduce_kernel(in, in_stride, out, out_stride, slice_count, m, n);
}
size_t flash_attn_ext_f16_tiled_workspace_size(const ggml_tensor * dst, int nth);

void forward_flash_attn_ext_f16_tiled_ime2(ggml::spacemit::context & ctx,
                                          ggml_tensor *             dst,
                                          int                       ir0,
                                          int                       ir1);

size_t gemm_i8i2k_k256(a_pack          ap,
                       size_t          blk_len,
                       const uint8_t * quant_a_ptr,
                       const uint8_t * quant_b_data,
                       const uint8_t * quant_b_zp,
                       float *         c_ptr,
                       size_t          count_m,
                       size_t          count_n,
                       size_t          k_blks,
                       size_t          ldc);

size_t gemm_i8i3k_k256(a_pack          ap,
                       size_t          blk_len,
                       const uint8_t * quant_a_ptr,
                       const uint8_t * quant_b_data,
                       const uint8_t * quant_b_zp,
                       float *         c_ptr,
                       size_t          count_m,
                       size_t          count_n,
                       size_t          k_blks,
                       size_t          ldc);

size_t gemm_i8i4_k32(a_pack          ap,
                     size_t          blk_len,
                     const uint8_t * quant_a_ptr,
                     const uint8_t * quant_b_data,
                     const uint8_t * quant_b_zp,
                     float *         c_ptr,
                     size_t          count_m,
                     size_t          count_n,
                     size_t          k_blks,
                     size_t          ldc);

// MoE Q4 k256: null zp selects folded Q4_0 nibbles; otherwise B has unsigned nibbles and a zp area.
size_t gemm_i8i4_k256(a_pack          ap,
                      size_t          blk_len,
                      const uint8_t * quant_a_ptr,
                      const uint8_t * quant_b_data,
                      const uint8_t * quant_b_zp,
                      float *         c_ptr,
                      size_t          count_m,
                      size_t          count_n,
                      size_t          k_blks,
                      size_t          ldc);

#if defined(RISCV64_SPACEMIT_IME2)
void gemm_i8i8_m8_k32(const uint8_t * quant_a_ptr,
                      const uint8_t * quant_b_data,
                      float *         c_ptr,
                      size_t          count_n,
                      size_t          k_blks,
                      size_t          ldc);

constexpr size_t q6_a16_bytes = 128 + 16 * 256;
constexpr size_t q6_b16_bytes = 128 + 16 * 256 * 2;

void pack_q6k_to_i8x2_k256(const uint8_t * packed_b,
                           uint8_t *       expanded_b,
                           size_t          k_blks);

void gemm_i8i6k_m16_k256(const uint8_t * quant_a,
                         const uint8_t * expanded_b,
                         float *         output,
                         size_t          k_blks,
                         size_t          ldc,
                         size_t          cols);

void gemm_i8i6k_m4_k256(const uint8_t * quant_a,
                        const uint8_t * packed_b,
                        float *         output,
                        size_t          k_blks,
                        size_t          ldc,
                        size_t          cols);

void gemm_i8i6k_m1_k256(const uint8_t * quant_a,
                        const uint8_t * packed_b,
                        float *         output,
                        size_t          k_blks,
                        size_t          cols);
#endif

size_t gemm_i8i8_k32(a_pack          ap,
                     size_t          blk_len,
                     const uint8_t * quant_a_ptr,
                     const uint8_t * quant_b_data,
                     const uint8_t * quant_b_zp,
                     float *         c_ptr,
                     size_t          count_m,
                     size_t          count_n,
                     size_t          k_blks,
                     size_t          ldc);

size_t gemm_i8i5_k32(a_pack          ap,
                     size_t          blk_len,
                     const uint8_t * quant_a_ptr,
                     const uint8_t * quant_b_data,
                     const uint8_t * quant_b_zp,
                     float *         c_ptr,
                     size_t          count_m,
                     size_t          count_n,
                     size_t          k_blks,
                     size_t          ldc);

void pack_q4k_m4(uint8_t * data, size_t k_blks);

size_t gemm_q4k_k256(a_pack          ap,
                     size_t          blk_len,
                     const uint8_t * quant_a_ptr,
                     const uint8_t * quant_b_data,
                     const uint8_t * quant_b_zp,
                     float *         c_ptr,
                     size_t          count_m,
                     size_t          count_n,
                     size_t          k_blks,
                     size_t          ldc);

size_t gemm_i8i4_k256_rows(a_pack           ap,
                          size_t           blk_len,
                          const uint8_t ** quant_a_ptr,
                          const uint8_t *  quant_b_data,
                          const uint8_t *  quant_b_zp,
                          float **         c_ptr,
                          size_t           count_m,
                          size_t           count_n,
                          size_t           k_blks,
                          size_t           ldc);

size_t gemm_i8i4_k32_rows(a_pack           ap,
                         size_t           blk_len,
                         const uint8_t ** quant_a_ptr,
                         const uint8_t *  quant_b_data,
                         const uint8_t *  quant_b_zp,
                         float **         c_ptr,
                         size_t           count_m,
                         size_t           count_n,
                         size_t           k_blks,
                         size_t           ldc);

size_t gemm_i8i5_k32_rows(a_pack           ap,
                         size_t           blk_len,
                         const uint8_t ** quant_a_ptr,
                         const uint8_t *  quant_b_data,
                         const uint8_t *  quant_b_zp,
                         float **         c_ptr,
                         size_t           count_m,
                         size_t           count_n,
                         size_t           k_blks,
                         size_t           ldc);

// F16 tile kernels accept actual extents up to M16xN32; ldc is the row stride in elements.

// Q41Block GEMV uses per-row uint8 zero points with INT32 correction and FP32 accumulation.
void gemm_kernel_i8i4_m1_q41(const uint8_t * quant_a_ptr,
                           const uint8_t * quant_b_data,
                           float *         c_ptr,
                           size_t          count_n,
                           size_t          k_blks);

// K3 VLEN=1024, RNE. A: [K/16][16][16], B: [K/16][N][16]. Input strides in floats, output strides in bytes.
void pack_q8_rows_m16(const float * src, size_t stride, int k, int8_t * dst, float * sa);
#if defined(RISCV64_SPACEMIT_IME2)
// True selects the HP layout. Q41 falls back to per-column scales for K % 64 or a zero point > 128.
bool pack_int8_prefill_b_n32(const q41_block * blocks, size_t k, int8_t * panel, q41_zero_point_mode mode);
bool pack_int8_prefill_b_n32(const q51_block * blocks, size_t k, int8_t * panel);
#endif

// The integer kernel takes K/32 blocks. HP takes K elements (K % 64 == 0).
extern "C" void gemm_kernel_i8i8_m16n32(const int8_t * a,
                                        const int8_t * b,
                                        size_t         blocks,
                                        void *         out,
                                        size_t         stride,
                                        const float *  sa,
                                        const float *  sb);
void            gemm_kernel_i8i8_hp_m16n32(const int8_t * a,
                                           const int8_t * b,
                                           size_t         k,
                                           uint8_t *      out,
                                           size_t         stride,
                                           const float *  sa);
void            gemm_int8_prefill_m16n32(const int8_t * a,
                                         const int8_t * panel,
                                         size_t         k,
                                         uint8_t *      out,
                                         size_t         stride,
                                         const float *  sa,
                                         bool           hp);
// Interleave GEMV A rows: input K32 block = [f32 scale][i16 -sum][32 i8].
// Output = k_blks * 152 bytes, each [4 f32 scales][4 i16 -sum][4x32 i8].
// count_m is 1..4; missing rows are zero padded. Source/destination cannot overlap.
// quant_row_stride is in bytes. The function may be called on a K-block subrange.
void pack_q8_rows_m4(const uint8_t * quant_a_rows,
                     size_t          quant_row_stride,
                     size_t          count_m,
                     size_t          k_blks,
                     uint8_t *       quant_a_m4);

// Q4_0 INT32 GEMM for 1..4 A rows packed by pack_q8_rows_m4.
// B = [N32 tiles][K32 blocks] of Q41Block<32,32,2> with fixed zp=8; K must be nonzero.
// All four padded A rows are read, only count_m rows are stored. ldc is in F32
// elements; count_n may have an N32 tail, with B physically padded to N32.
void gemm_kernel_i8i4_m4_q40(const uint8_t * quant_a_ptr,
                           const uint8_t * quant_b_data,
                           float *         c_ptr,
                           size_t          count_m,
                           size_t          count_n,
                           size_t          k_blks,
                           size_t          ldc);

// Same layout and activation packing as Q4_0, with stored per-column zero points.
void gemm_kernel_i8i4_m4_q41(const uint8_t * a, const uint8_t * b, float * c,
                             size_t m, size_t n, size_t k, size_t ldc);

void gemm_kernel_i8i4_m1_q40(const uint8_t * quant_a_ptr,
                           const uint8_t * quant_b_data,
                           float *         c_ptr,
                           size_t          count_n,
                           size_t          k_blks);

// Expand the two IME2 nibble operands once per K32 block; destination is k_blks * 512 bytes.
void expand_q8_gemv_a(const uint8_t * a, uint8_t * expanded, size_t k_blks);
void gemm_kernel_i8i4_m1_q41_expanded(const uint8_t * a, const uint8_t * b, float * c,
                                    size_t n, size_t k, const uint8_t * expanded);
void gemm_kernel_i8i4_m1_q40_expanded(const uint8_t * a, const uint8_t * b, float * c,
                                    size_t n, size_t k, const uint8_t * expanded);

// Pack output pixels [j, j + cols) and channels [c0, c0 + cn) as zero-padded [ceil(9 * cn / 8)][32][8].
// The 3x3 convolution uses stride 2 and padding 1. cn is a multiple of 8 or 1 for a single-channel image.
void pack_im2col_3x3_f16_n32(_Float16 * dst, const im2col_3x3_input & col, int64_t j, int cols, int64_t c0, int64_t cn);

// A/B layouts: [K/8][M16|N32][K8]; gemm_k is the K extent.
void gemm_kernel_f16f16f16_m16_vfwmadot(size_t           gemm_k,
                                        const _Float16 * b_f16_k8,
                                        _Float16 *       a_f16_k8,
                                        _Float16 *       c_ptr,
                                        size_t           count_m,
                                        size_t           count_n,
                                        size_t           ldc,
                                        bool             accumulate);

// Same packed A/B layouts; accumulate seeds the F32 result from C.
void gemm_kernel_f16f16f32_m16_vfwmadot(size_t           gemm_k,
                                        const _Float16 * b_f16_k8,
                                        _Float16 *       a_f16_k8,
                                        float *          c_ptr,
                                        size_t           count_m,
                                        size_t           count_n,
                                        size_t           ldc,
                                        bool             accumulate = false);

// C += A * B for one K block; C holds the sum of the preceding K blocks.
void gemm_kernel_f16f16f32_m16_vfwmadot_add(size_t           gemm_k,
                                            const _Float16 * b_f16_k8,
                                            const _Float16 * a_f16_k8,
                                            float *          c_ptr,
                                            size_t           count_m,
                                            size_t           count_n,
                                            size_t           ldc);

// Pack row-major F16 rows into IME2 [K/8][panel rows][8] panels.
void fa_pack_f16_k8(_Float16 * dst, const char * src, size_t row_bytes,
                    int rows, int depth, int panel_rows);

// Decode QK: full M8/N32, packed K8 panels, row-major F32 output.
void fa_qk_f16f16f32_m8n32(size_t depth, const _Float16 * b, const _Float16 * a,
                           float * out, size_t ldc);

// Flash-attention PV: K64/N32 packed operands, direct F32 accumulation into valid M rows.
void fa_pv_f16f16f32_m16n32_k64_accumulate(const _Float16 * b_f16_k8,
                                            _Float16 *       a_f16_k8,
                                            float *          c_ptr,
                                            size_t           count_m,
                                            size_t           ldc);
}  // namespace ime2
}  // namespace spacemit_kernels
