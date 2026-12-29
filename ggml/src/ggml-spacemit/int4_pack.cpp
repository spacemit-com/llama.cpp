#include "int4_pack.h"
#include <algorithm>
#include <riscv_vector.h>
namespace spacemit_kernels::ime2 {
extern "C" int pack_i4_m8_adj(const float *,size_t,int,int8_t *,float *);

// A K32-aligned tail or an exceptional row scale bypasses reciprocal quantization.
static void pack_general(const float *x, size_t stride, int k, int8_t *a, float *sa) {
    for (int r=0; r<8; ++r) {
        const float *row=x+r*stride;
        auto mx=__riscv_vfmv_v_f_f32m4(0.f,128);
        for (int i=0; i<k; i+=128) {
            size_t vl=std::min(k-i,128);
            auto u=__riscv_vle32_v_f32m4(row+i,vl);
            mx=__riscv_vfmax_vv_f32m4_tu(mx,mx,__riscv_vfabs_v_f32m4(u,vl),vl);
        }
        auto peak=__riscv_vfredmax_vs_f32m4_f32m1(mx,__riscv_vfmv_v_f_f32m1(0.f,1),128);
        const float d=sa[r]=__riscv_vfmv_f_s_f32m1_f32(peak)/127.f;
        for (int t=0; t<k/32; ++t) {
            auto p=reinterpret_cast<uint8_t *>(a)+size_t(t)*1024+r*16;
            auto q=__riscv_vmv_v_x_i8mf4(0,32);
            if (d!=0.f) {
                auto u=__riscv_vle32_v_f32m1(row+t*32,32);
                auto v=__riscv_vfncvt_x_f_w_i16mf2(__riscv_vfdiv_vf_f32m1(u,d,32),32);
                v=__riscv_vmax_vx_i16mf2(__riscv_vmin_vx_i16mf2(v,127,32),-127,32);
                q=__riscv_vncvt_x_x_w_i8mf4(v,32);
            }
            auto w=__riscv_vreinterpret_v_u8mf4_u16mf4(__riscv_vreinterpret_v_i8mf4_u8mf4(q));
            auto l=__riscv_vnsrl_wx_u8mf8(w,0,16);
            auto h=__riscv_vnsrl_wx_u8mf8(w,8,16);
            auto hi=__riscv_vor_vv_u8mf8(__riscv_vsrl_vx_u8mf8(l,4,16),__riscv_vand_vx_u8mf8(h,240,16),16);
            auto lo=__riscv_vor_vv_u8mf8(__riscv_vand_vx_u8mf8(l,15,16),__riscv_vsll_vx_u8mf8(h,4,16),16);
            __riscv_vse8_v_u8mf8(p,hi,16);
            __riscv_vse8_v_u8mf8(p+512,lo,16);
        }
    }
}

bool pack_i4_m32_adj(const float *x, size_t stride, int k, int8_t *a, float *sa) {
    if (k<=0 || k%32 || stride<size_t(k)) return false;
    for (int r=0; r<32; r+=8) {
        if (k%128 || pack_i4_m8_adj(x+r*stride,stride*sizeof(float),k,a+r*16,sa+r))
            pack_general(x+r*stride,stride,k,a+r*16,sa+r);
    }
    return true;
}
} // namespace spacemit_kernels::ime2
