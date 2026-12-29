.text
.macro apack_scan_pair s0,s1,i0,i1,off
    mv a6,a2
    vsetvli a7,zero,e32,m4,ta,ma
    vmv.v.i v0,0
    vmv.v.i v4,0
6:
    vle32.v v16,(t0)
    addi t0,t0,512
    vle32.v v20,(t1)
    addi t1,t1,512
    vfabs.v v16,v16
    vfabs.v v20,v20
    vmaxu.vv v0,v0,v16
    vmaxu.vv v4,v4,v20
    addi a6,a6,-128
    bnez a6,6b
    vmv.s.x v20,zero
    vredmaxu.vs v16,v0,v20
    vredmaxu.vs v17,v4,v20
    vfmv.f.s \s0,v16
    fdiv.s \s0,\s0,ft0
    vfmv.f.s \s1,v17
    fdiv.s \s1,\s1,ft0
    fmv.x.w t4,\s0
    bltu t4,a5,.Ladj_fallback
    fmv.x.w t4,\s1
    bltu t4,a5,.Ladj_fallback
    fsw \s0,\off(a4)
    fsw \s1,\off+4(a4)
    fdiv.s \i0,ft1,\s0
    fdiv.s \i1,ft1,\s1
.endm
.p2align 4
.hidden pack_i4_m8_adj
.globl pack_i4_m8_adj
.type pack_i4_m8_adj,@function
pack_i4_m8_adj:
    li a5,0x42fe0000
    fmv.w.x ft0,a5
    li a5,0x3f800000
    fmv.w.x ft1,a5
    li a5,0x800000
    mv t0,a0
    add t1,t0,a1
    apack_scan_pair ft3,ft4,fa0,fa1,0
    sh1add t0,a1,a0
    add t1,t0,a1
    apack_scan_pair ft5,ft6,fa2,fa3,8
    sh2add t0,a1,a0
    add t1,t0,a1
    apack_scan_pair ft7,ft8,fa4,fa5,16
    sh2add t0,a1,a0
    sh1add t0,a1,t0
    add t1,t0,a1
    apack_scan_pair ft9,ft10,fa6,fa7,24
.purgem apack_scan_pair
    add a6,a0,a1
    add a7,a6,a1
    add t0,a7,a1
    add t1,t0,a1
    add t2,t1,a1
    add t3,t2,a1
    add t4,t3,a1
    # Fused RN(768.5 + x * inv); bits 21:14 give a tentative byte.
    # Low 14 bits zero => ambiguous; use RN(x / scale) instead.
    li a4,0x44402000
    fmv.w.x ft0,a4
    vsetvli t6,zero,e32,m4,ta,ma
    vfmv.v.f v28,ft0
    # Prime first four rows. Later loads overlap previous panel stores.
    vle32.v v8,(a0)
    vle32.v v12,(a6)
    vle32.v v16,(a7)
    vle32.v v20,(t0)
1:  vfmadd.vf v8,fa0,v28
    vfmadd.vf v12,fa1,v28
    vfmadd.vf v16,fa2,v28
    vfmadd.vf v20,fa3,v28
    vsetvli t6,zero,e16,m2,ta,ma
    vnsrl.wi v24,v8,14
    vnsrl.wi v26,v12,14
    vsetvli t6,zero,e8,m1,ta,ma
    vnsrl.wi v0,v24,0
    vnsrl.wi v1,v26,0
    vsetvli t6,zero,e16,m2,ta,ma
    vnsrl.wi v24,v16,14
    vnsrl.wi v26,v20,14
    vsetvli t6,zero,e8,m1,ta,ma
    vnsrl.wi v2,v24,0
    vnsrl.wi v3,v26,0
    vsetvli t6,zero,e32,m4,ta,ma
    vsll.vi v8,v8,18
    vsll.vi v12,v12,18
    vsll.vi v16,v16,18
    vsll.vi v20,v20,18
    vmseq.vi v24,v8,0
    vmseq.vi v25,v12,0
    vmseq.vi v26,v16,0
    vmseq.vi v27,v20,0
    vsetvli t6,zero,e32,m4,ta,ma
    vle32.v v8,(t1)
    vle32.v v12,(t2)
    vle32.v v16,(t3)
    vle32.v v20,(t4)
    vfmadd.vf v8,fa4,v28
    vfmadd.vf v12,fa5,v28
    vfmadd.vf v16,fa6,v28
    vfmadd.vf v20,fa7,v28
    vsetvli t6,zero,e16,m2,ta,ma
    vnsrl.wi v28,v8,14
    vnsrl.wi v30,v12,14
    vsetvli t6,zero,e8,m1,ta,ma
    vnsrl.wi v4,v28,0
    vnsrl.wi v5,v30,0
    vsetvli t6,zero,e16,m2,ta,ma
    vnsrl.wi v28,v16,14
    vnsrl.wi v30,v20,14
    vsetvli t6,zero,e8,m1,ta,ma
    vnsrl.wi v6,v28,0
    vnsrl.wi v7,v30,0
    vsetvli t6,zero,e32,m4,ta,ma
    vsll.vi v8,v8,18
    vsll.vi v12,v12,18
    vsll.vi v16,v16,18
    vsll.vi v20,v20,18
    vmseq.vi v8,v8,0
    vmseq.vi v12,v12,0
    vmseq.vi v16,v16,0
    vmseq.vi v20,v20,0
    # Preserve row masks in v24..27, v8, v12, v16, v20 for cold repair.
    vmor.mm v28,v24,v8
    vmor.mm v29,v25,v12
    vmor.mm v30,v26,v16
    vmor.mm v31,v27,v20
    vmor.mm v28,v28,v29
    vmor.mm v30,v30,v31
    vmor.mm v28,v28,v30
    vfirst.m a4,v28
    bgez a4,3f
2:  # vnpack4.2 narrows each source to paired low nibbles while
    # interleaving 16-byte groups. Each pair is now [K32,2 rows,16].
    vsetvli t6,zero,e8,m4,ta,ma
    vsrl.vi v8,v0,4
    vsrl.vi v12,v4,4
    vsetvli t6,zero,e8,m1,ta,ma
    vnpack4.vv v20,v0,v1,2
    vnpack4.vv v21,v2,v3,2
    vnpack4.vv v22,v4,v5,2
    vnpack4.vv v23,v6,v7,2
    vnpack4.vv v16,v8,v9,2
    vnpack4.vv v17,v10,v11,2
    vnpack4.vv v18,v12,v13,2
    vnpack4.vv v19,v14,v15,2
    # Merge 2 -> 4 -> 8 rows per K32. v16/17/20/21 hi; v18/19/22/23 lo.
    vsetivli zero,16,e64,m1,ta,ma
    vpack.vv v12,v20,v21,2
    vpack.vv v14,v22,v23,2
    vpack.vv v8,v16,v17,2
    vpack.vv v10,v18,v19,2
    # Release v8..23 before loading the next four rows.
    vpack.vv v0,v8,v10,3
    vpack.vv v2,v12,v14,3
    addi a2,a2,-128
    vpack.vv v4,v9,v11,3
    vpack.vv v6,v13,v15,3
    beqz a2,.Llast_tile
    vsetvli t6,zero,e32,m4,ta,ma
    addi a0,a0,512
    addi a6,a6,512
    addi a7,a7,512
    addi t0,t0,512
    vle32.v v8,(a0)
    vs1r.v v0,(a3)
    addi a3,a3,512
    addi t1,t1,512
    vle32.v v12,(a6)
    vs1r.v v2,(a3)
    addi a3,a3,512
    addi t2,t2,512
    vle32.v v16,(a7)
    vs1r.v v1,(a3)
    addi a3,a3,512
    addi t3,t3,512
    vle32.v v20,(t0)
    vs1r.v v3,(a3)
    addi a3,a3,512
    addi t4,t4,512
    vfmv.v.f v28,ft0
    vs1r.v v4,(a3)
    addi a3,a3,512
    vs1r.v v6,(a3)
    addi a3,a3,512
    vs1r.v v5,(a3)
    addi a3,a3,512
    vs1r.v v7,(a3)
    addi a3,a3,512
    j 1b
.Llast_tile:
    # No speculative read past K. Only retire the last eight stores.
    .irp reg,v0,v2,v1,v3,v4,v6,v5,v7
    vs1r.v \reg,(a3)
    addi a3,a3,512
    .endr
    li a0,0
    ret
3:
.macro apack_repair mask,scale,row,dst
    vsetvli t6,zero,e32,m4,ta,ma
    vfirst.m a4,\mask
    bltz a4,4f
    fmv.s ft1,\scale
    vcpop.m t5,\mask
    addi t5,t5,-1
    bnez t5,9f
    sh2add t5,a4,\row
    flw ft2,0(t5)
    fdiv.s ft2,ft2,ft1
    fcvt.w.s t5,ft2,rne
    vsetvli t6,zero,e8,m1,ta,ma
    vmv.v.x v28,t5
    addi t5,a4,1
    vsetvli t6,t5,e8,m1,tu,ma
    vslideup.vx \dst,v28,a4
    j 4f
9:
    vle32.v v28,(\row)
    vfdiv.vf v28,v28,ft1
    vsetvli t6,zero,e16,m2,ta,ma
    vfncvt.x.f.w v10,v28
    vsetvli t6,zero,e8,m1,ta,ma
    vnsrl.wi \dst,v10,0
4:
.endm
    apack_repair v24,ft3,a0,v0
    apack_repair v25,ft4,a6,v1
    apack_repair v26,ft5,a7,v2
    apack_repair v27,ft6,t0,v3
    apack_repair v8,ft7,t1,v4
    apack_repair v12,ft8,t2,v5
    apack_repair v16,ft9,t3,v6
    apack_repair v20,ft10,t4,v7
.purgem apack_repair
    j 2b
.Ladj_fallback:
    li a0,1
    ret
.size pack_i4_m8_adj,.-pack_i4_m8_adj

// Same K permutation on A and B: store adjacent K elements in the two
// nibbles. Thus Q4_0 weights are already in dot-product order.
.text
.globl pack_i4_n32_adj
.hidden pack_i4_n32_adj
.type pack_i4_n32_adj,@function
.p2align 5
pack_i4_n32_adj:
    beqz a2,9f
    slli t1,a2,9
    add t1,a1,t1
    li t2,32
    li t3,0x4c00
    fmv.h.x ft0,t3
    li t3,0x8888
    li t5,0xd7ff
    vsetvli zero,t2,e16,m1,ta,ma
    li t4,0x0808
    vmclr.m v0
    vmclr.m v19
.p2align 4
1:  vl4re8.v v4,(a0)
    addi a3,a0,544
    addi a4,a0,512
    vle16.v v1,(a3)
    # Low 16 lanes are 32 ZP bytes; upper half is in bounds (d[0:16])
    # and is discarded in the final reduction. VL stays 32 for metadata.
    vle16.v v2,(a4)
    vsetvli t0,zero,e16,m4,ta,ma
    vxor.vx v8,v4,t3
    addi a5,t1,64
    vsetvli zero,t2,e16,m1,ta,ma
    vfmul.vf v3,v1,ft0
    vsll.vi v16,v1,1
    vmsne.vx v17,v2,t4
    vs4r.v v8,(a1)
    vmsgtu.vx v18,v16,t5
    vse16.v v1,(t1)
    vmor.mm v19,v19,v17
    vse16.v v3,(a5)
    addi t1,t1,128
    addi a1,a1,512
    vmor.mm v0,v0,v18
    addi a0,a0,608
    addi a2,a2,-1
    bnez a2,1b
    vcpop.m a0,v0
    vsetivli zero,16,e16,m1,ta,ma
    vcpop.m a1,v19
    or a0,a0,a1
    seqz a0,a0
    ret
9:  li a0,0
    ret
.size pack_i4_n32_adj,.-pack_i4_n32_adj
.section .note.GNU-stack,"",@progbits
