; gemv_qk.asm — ggml K-quant weights x Q8_K activations, AVX2. One thread; callers split rows.
;
; void gemv_qX_K(const void *W, const void *xk, float *out, uint64_t K, uint64_t rows)
;   rdi = W (rows contiguous), rsi = xk (K/256 block_q8_K), rdx = out, rcx = K (multiple of 256), r8 = rows
; block_q8_K (292 B): f32 d @0; int8 qs[256] @4; int16 bsums[16] @260 (sum of each 16 qs)
; Weight blocks (ggml layouts, 256 values each):
;   Q4_K 144 B: f16 d @0, f16 dmin @2, scales[12] @4, qs[128] @16       y = d*sc*q - dmin*m (8 x 32)
;   Q5_K 176 B: f16 d @0, f16 dmin @2, scales[12] @4, qh[32] @16, qs[128] @48
;   Q6_K 210 B: ql[128] @0, qh[64] @128, int8 scales[16] @192, f16 d @208   y = d*sc*(q-32) (16 x 16)
;   Q3_K 110 B: hmask[32] @0, qs[64] @32, scales[12] @96, f16 d @108        y = d*(sc-32)*(q-4)
;   IQ4_XS 136 B: f16 d @0, u16 scales_h @2, scales_l[4] @4, qs[128] @8      y = d*(ls-32)*kv[q] (8 x 32)
; Signed offsets (-32, -4) and mins are applied once per block through bsums.

bits 64
default rel
section .text
global gemv_q4_K, gemv_q5_K, gemv_q6_K, gemv_q3_K, gemv_iq4_xs

%define XQ   4          ; q8_K offsets
%define XBS  260
%define XSZ  292
%ifndef PFD
%define PFD  1024       ; software prefetch distance (bytes ahead in the weight stream)
%endif

%macro PROLOGUE 0
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72                 ; [rsp] int16 scales, [rsp+32] byte scratch
    mov     r9, rcx
    shr     r9, 8                   ; nb = K/256
%endmacro

%macro EPILOGUE 0
    vzeroupper
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
%endmacro

%macro BCAST_BYTE 2                 ; ymm%1 = all bytes %2
    mov     eax, %2
    vmovd   xmm%1, eax
    vpbroadcastd ymm%1, xmm%1
%endmacro

%macro F16_X_D 2                    ; ymm%1 = broadcast(f16 [%2] * q8_K d [r10])
    movzx   eax, word [%2]
    vmovd   xmm%1, eax
    vcvtph2ps xmm%1, xmm%1
    vmulss  xmm%1, xmm%1, [r10]
    vbroadcastss ymm%1, xmm%1
%endmacro

%macro HSUM0 0                      ; xmm0 = horizontal sum of ymm0
    vextractf128 xmm9, ymm0, 1
    vaddps  xmm0, xmm0, xmm9
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%endmacro

; Q4_K/Q5_K 6-bit scale/min unpack (ggml utmp trick) from [rdi+4]:
; [rsp+32] = 8 scales, [rsp+40] = 8 mins (bytes)
%macro UNPACK_K4 0
    mov     eax, [rdi + 4]
    mov     ebx, [rdi + 8]
    mov     r12d, [rdi + 12]
    mov     r13d, r12d
    shr     r13d, 4
    and     r13d, 0x0f0f0f0f
    mov     r14d, ebx
    shr     r14d, 6
    and     r14d, 0x03030303
    shl     r14d, 4
    or      r13d, r14d              ; mins 4..7
    mov     r14d, r12d
    and     r14d, 0x0f0f0f0f
    mov     r15d, eax
    shr     r15d, 6
    and     r15d, 0x03030303
    shl     r15d, 4
    or      r14d, r15d              ; scales 4..7
    and     ebx, 0x3f3f3f3f         ; mins 0..3
    and     eax, 0x3f3f3f3f         ; scales 0..3
    vmovd   xmm2, eax               ; built in registers: 4-byte stores + a wide reload
    vpinsrd xmm2, xmm2, r14d, 1     ; would fail store forwarding
    vpinsrd xmm2, xmm2, ebx, 2
    vpinsrd xmm2, xmm2, r13d, 3     ; xmm2 = [8 scales | 8 mins] bytes
%endmacro

; mins part: xmm1 += dmin*xd * (mins . pairwise bsums)
%macro MINS_K4 0
    vpmovzxbw xmm3, xmm2
    vmovdqu [rsp], xmm3             ; int16 scales 0..7
    vpunpckhqdq xmm2, xmm2, xmm2
    vpmovzxbw xmm3, xmm2
    vmovdqu ymm4, [r10 + XBS]
    vextracti128 xmm5, ymm4, 1
    vphaddw xmm4, xmm4, xmm5        ; 8 sums of 32
    vpmaddwd xmm3, xmm3, xmm4
    vcvtdq2ps xmm3, xmm3
    movzx   eax, word [rdi + 2]
    vmovd   xmm6, eax
    vcvtph2ps xmm6, xmm6
    vmulss  xmm6, xmm6, [r10]
    vbroadcastss xmm6, xmm6
    vfmadd231ps xmm1, xmm3, xmm6
%endmacro

%macro ROW_BEGIN 0
.row:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    mov     r10, rsi
    mov     r11, r9
.blk:
    prefetcht0 [rdi + PFD]          ; weight stream: 4 lines ahead-distance PFD, covers 192 B/block
    prefetcht0 [rdi + PFD + 64]
    prefetcht0 [rdi + PFD + 128]
%endmacro

%macro ROW_END_MIN 1                ; %1 = block bytes; out = sum - mins
    add     rdi, %1
    add     r10, XSZ
    dec     r11
    jnz     .blk
    HSUM0
    vhaddps xmm1, xmm1, xmm1
    vhaddps xmm1, xmm1, xmm1
    vsubss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, 4
    dec     r8
    jnz     .row
%endmacro

%macro ROW_END 1
    add     rdi, %1
    add     r10, XSZ
    dec     r11
    jnz     .blk
    HSUM0
    vmovss  [rdx], xmm0
    add     rdx, 4
    dec     r8
    jnz     .row
%endmacro

; ---------------------------------------------------------------- Q4_K
gemv_q4_K:
    PROLOGUE
    BCAST_BYTE 15, 0x0F0F0F0F
    ROW_BEGIN
    UNPACK_K4
    MINS_K4
    F16_X_D 7, rdi
    vpxor   ymm8, ymm8, ymm8
%assign j 0
%rep 4
    vmovdqu ymm9, [rdi + 16 + 32*j]
    vpsrlw  ymm10, ymm9, 4
    vpand   ymm9, ymm9, ymm15
    vpand   ymm10, ymm10, ymm15
    vpmaddubsw ymm9, ymm9, [r10 + XQ + 64*j]
    vpmaddubsw ymm10, ymm10, [r10 + XQ + 64*j + 32]
    vpbroadcastw ymm11, [rsp + 4*j]
    vpbroadcastw ymm12, [rsp + 4*j + 2]
    vpmaddwd ymm9, ymm9, ymm11
    vpmaddwd ymm10, ymm10, ymm12
    vpaddd  ymm8, ymm8, ymm9
    vpaddd  ymm8, ymm8, ymm10
%assign j j+1
%endrep
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm0, ymm8, ymm7
    ROW_END_MIN 144
    EPILOGUE

; ---------------------------------------------------------------- Q5_K
gemv_q5_K:
    PROLOGUE
    BCAST_BYTE 15, 0x0F0F0F0F
    BCAST_BYTE 14, 0x01010101
    ROW_BEGIN
    UNPACK_K4
    MINS_K4
    F16_X_D 7, rdi
    vmovdqu ymm13, [rdi + 16]       ; qh: bit s = 5th bit of sub-block s
    vpxor   ymm8, ymm8, ymm8
%assign j 0
%rep 4
    vmovdqu ymm9, [rdi + 48 + 32*j]
    vpsrlw  ymm10, ymm9, 4
    vpand   ymm9, ymm9, ymm15
    vpand   ymm10, ymm10, ymm15
    vpsrlw  ymm11, ymm13, 2*j
    vpand   ymm11, ymm11, ymm14
    vpsllw  ymm11, ymm11, 4
    vpor    ymm9, ymm9, ymm11
    vpsrlw  ymm12, ymm13, 2*j+1
    vpand   ymm12, ymm12, ymm14
    vpsllw  ymm12, ymm12, 4
    vpor    ymm10, ymm10, ymm12
    vpmaddubsw ymm9, ymm9, [r10 + XQ + 64*j]
    vpmaddubsw ymm10, ymm10, [r10 + XQ + 64*j + 32]
    vpbroadcastw ymm11, [rsp + 4*j]
    vpbroadcastw ymm12, [rsp + 4*j + 2]
    vpmaddwd ymm9, ymm9, ymm11
    vpmaddwd ymm10, ymm10, ymm12
    vpaddd  ymm8, ymm8, ymm9
    vpaddd  ymm8, ymm8, ymm10
%assign j j+1
%endrep
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm0, ymm8, ymm7
    ROW_END_MIN 176
    EPILOGUE

; ---------------------------------------------------------------- Q6_K
gemv_q6_K:
    PROLOGUE
    BCAST_BYTE 15, 0x0F0F0F0F
    BCAST_BYTE 14, 0x03030303
    ROW_BEGIN
    vpmovsxbw ymm2, [rdi + 192]
    vpmaddwd ymm3, ymm2, [r10 + XBS]
    vpslld  ymm3, ymm3, 5           ; 32 * sum sc*bsum
    F16_X_D 7, rdi + 208
    vpxor   ymm8, ymm8, ymm8
%assign i 0
%rep 2
    vmovdqu ymm4, [rdi + 64*i]          ; ql[0..31]
    vmovdqu ymm5, [rdi + 64*i + 32]     ; ql[32..63]
    vmovdqu ymm6, [rdi + 128 + 32*i]    ; qh
    vpermq  ymm12, ymm2, i ? 0xEE : 0x44 ; int16 scales 8i..8i+7 in both lanes
%assign g 0
%rep 4
%if g == 0
    vpand   ymm9, ymm4, ymm15
    vpand   ymm10, ymm6, ymm14
%elif g == 1
    vpand   ymm9, ymm5, ymm15
    vpsrlw  ymm10, ymm6, 2
    vpand   ymm10, ymm10, ymm14
%elif g == 2
    vpsrlw  ymm9, ymm4, 4
    vpand   ymm9, ymm9, ymm15
    vpsrlw  ymm10, ymm6, 4
    vpand   ymm10, ymm10, ymm14
%else
    vpsrlw  ymm9, ymm5, 4
    vpand   ymm9, ymm9, ymm15
    vpsrlw  ymm10, ymm6, 6
    vpand   ymm10, ymm10, ymm14
%endif
    vpsllw  ymm10, ymm10, 4
    vpor    ymm9, ymm9, ymm10
    vpmaddubsw ymm9, ymm9, [r10 + XQ + 128*i + 32*g]
    vpshufb ymm11, ymm12, [scmask + 32*g]
    vpmaddwd ymm9, ymm9, ymm11
    vpaddd  ymm8, ymm8, ymm9
%assign g g+1
%endrep
%assign i i+1
%endrep
    vpsubd  ymm8, ymm8, ymm3
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm0, ymm8, ymm7
    ROW_END 210
    EPILOGUE

; ---------------------------------------------------------------- Q3_K
gemv_q3_K:
    PROLOGUE
    BCAST_BYTE 15, 0x03030303
    BCAST_BYTE 14, 0x01010101
    mov     eax, 0x00200020
    vmovd   xmm13, eax
    vpbroadcastd ymm13, xmm13       ; 16 x int16(32)
    ROW_BEGIN
    ; 6-bit scales: low nibbles from a0/a1, high 2 bits from tmp = a2
    mov     eax, [rdi + 96]
    mov     ebx, [rdi + 100]
    mov     r12d, [rdi + 104]
    mov     r13d, eax
    and     r13d, 0x0f0f0f0f
    mov     r14d, r12d
    and     r14d, 0x03030303
    shl     r14d, 4
    or      r13d, r14d
    vmovd   xmm2, r13d              ; scales 0..3
    mov     r13d, ebx
    and     r13d, 0x0f0f0f0f
    mov     r14d, r12d
    shr     r14d, 2
    and     r14d, 0x03030303
    shl     r14d, 4
    or      r13d, r14d
    vpinsrd xmm2, xmm2, r13d, 1     ; scales 4..7
    mov     r13d, eax
    shr     r13d, 4
    and     r13d, 0x0f0f0f0f
    mov     r14d, r12d
    shr     r14d, 4
    and     r14d, 0x03030303
    shl     r14d, 4
    or      r13d, r14d
    vpinsrd xmm2, xmm2, r13d, 2     ; scales 8..11
    mov     r13d, ebx
    shr     r13d, 4
    and     r13d, 0x0f0f0f0f
    mov     r14d, r12d
    shr     r14d, 6
    and     r14d, 0x03030303
    shl     r14d, 4
    or      r13d, r14d
    vpinsrd xmm2, xmm2, r13d, 3     ; scales 12..15
    vpmovzxbw ymm2, xmm2
    vpsubw  ymm2, ymm2, ymm13       ; sc - 32
    vpmaddwd ymm3, ymm2, [r10 + XBS]
    vpslld  ymm3, ymm3, 2           ; 4 * sum sc*bsum
    F16_X_D 7, rdi + 108
    vmovdqu ymm6, [rdi]             ; hmask
    vpxor   ymm8, ymm8, ymm8
%assign i 0
%rep 2
    vmovdqu ymm4, [rdi + 32 + 32*i]
    vpermq  ymm5, ymm2, i ? 0xEE : 0x44
%assign j 0
%rep 4
%if j == 0
    vpand   ymm9, ymm4, ymm15
%else
    vpsrlw  ymm9, ymm4, 2*j
    vpand   ymm9, ymm9, ymm15
%endif
%if (4*i + j) == 0
    vpand   ymm10, ymm6, ymm14
%else
    vpsrlw  ymm10, ymm6, 4*i + j
    vpand   ymm10, ymm10, ymm14
%endif
    vpsllw  ymm10, ymm10, 2
    vpor    ymm9, ymm9, ymm10       ; u = low2 | hbit<<2, value = u - 4
    vpmaddubsw ymm9, ymm9, [r10 + XQ + 128*i + 32*j]
    vpshufb ymm11, ymm5, [scmask + 32*j]
    vpmaddwd ymm9, ymm9, ymm11
    vpaddd  ymm8, ymm8, ymm9
%assign j j+1
%endrep
%assign i i+1
%endrep
    vpsubd  ymm8, ymm8, ymm3
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm0, ymm8, ymm7
    ROW_END 110
    EPILOGUE

; ---------------------------------------------------------------- IQ4_XS
; 8 sub-blocks of 32: ls = 6-bit (scales_l nibble | scales_h 2 bits << 4), y = d*(ls-32)*kv[q]
; sub-block s: qs[16s..16s+15] low nibbles = values 0..15, high nibbles = 16..31.
; kv[] is signed: vpmaddubsw(|w|, sign(w)*x) (w is never 0).
gemv_iq4_xs:
    PROLOGUE
    BCAST_BYTE 15, 0x0F0F0F0F
    vbroadcasti128 ymm13, [iq4nl]
    mov     eax, 0x00200020
    vmovd   xmm14, eax
    vpbroadcastd xmm14, xmm14       ; int16 32 x8
    mov     r14, 0x3030303030303030
    mov     r15, 0x0F0F0F0F0F0F0F0F
    ROW_BEGIN
    movzx   eax, word [rdi + 2]
    pdep    rax, rax, r14           ; scales_h 2-bit pairs -> bits 4..5 of byte ib
    mov     r12d, [rdi + 4]
    pdep    r12, r12, r15           ; scales_l nibbles -> low nibble of byte ib
    or      rax, r12
    vmovq   xmm3, rax
    vpmovzxbw xmm3, xmm3
    vpsubw  xmm3, xmm3, xmm14
    vmovdqu [rsp], xmm3             ; int16 (ls-32) x8
    F16_X_D 7, rdi
    vpxor   ymm8, ymm8, ymm8
%assign j 0
%rep 4
    vmovdqu ymm9, [rdi + 8 + 32*j]  ; sub-blocks 2j | 2j+1
    vpsrlw  ymm10, ymm9, 4
    vpand   ymm9, ymm9, ymm15
    vpand   ymm10, ymm10, ymm15
    vpshufb ymm9, ymm13, ymm9       ; [2j lo | 2j+1 lo]
    vpshufb ymm10, ymm13, ymm10     ; [2j hi | 2j+1 hi]
    vperm2i128 ymm11, ymm9, ymm10, 0x20   ; sub-block 2j values 0..31
    vperm2i128 ymm12, ymm9, ymm10, 0x31   ; sub-block 2j+1
    vmovdqu ymm9, [r10 + XQ + 64*j]
    vpsignb ymm9, ymm9, ymm11
    vmovdqu ymm10, [r10 + XQ + 64*j + 32]
    vpsignb ymm10, ymm10, ymm12
    vpabsb  ymm11, ymm11
    vpabsb  ymm12, ymm12
    vpmaddubsw ymm11, ymm11, ymm9
    vpmaddubsw ymm12, ymm12, ymm10
    vpbroadcastw ymm9, [rsp + 4*j]
    vpbroadcastw ymm10, [rsp + 4*j + 2]
    vpmaddwd ymm11, ymm11, ymm9
    vpmaddwd ymm12, ymm12, ymm10
    vpaddd  ymm8, ymm8, ymm11
    vpaddd  ymm8, ymm8, ymm12
%assign j j+1
%endrep
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm0, ymm8, ymm7
    ROW_END 136
    EPILOGUE

%ifidn __OUTPUT_FORMAT__, win64
section .rdata rdata align=32
%else
section .rodata
%endif
align 32
iq4nl:  db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
align 32
; vpshufb masks: group g of a 128-value half = [scale 2g x8 | scale 2g+1 x8] (int16 lanes)
scmask:
%assign g 0
%rep 4
    times 8 db 4*g, 4*g+1
    times 8 db 4*g+2, 4*g+3
%assign g g+1
%endrep

%ifidn __OUTPUT_FORMAT__, elf64
section .note.GNU-stack noalloc noexec nowrite progbits
%endif
