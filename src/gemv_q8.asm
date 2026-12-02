; gemv_q8.asm — Q8_0 (ggml block layout) x Q8_0 activations, AVX2.
; ggml block_q8_0: { fp16 d; int8 qs[32]; } = 34 bytes, rows contiguous.
;
; void gemv_q8_0(const void *W, const int8_t *xq, const float *xs,
;                float *out, uint64_t K, uint64_t rows)
;   rdi = W, rsi = xq (K int8), rdx = xs (K/32 f32 scales), rcx = out,
;   r8 = K (multiple of 32), r9 = rows
; out[r] = sum_b d_w[r,b] * xs[b] * dot(qs_w[r,b], xq[b])
; Single-threaded, 2 blocks/iteration (callers split rows for threads later).

bits 64
default rel
section .text
global gemv_q8_0

gemv_q8_0:
    push    rbx
    push    r12
    push    r13
    mov     r10, r8
    shr     r10, 5                  ; nb = K/32
    mov     eax, 0x00010001
    vmovd   xmm15, eax
    vpbroadcastd ymm15, xmm15       ; 16 x int16(1)
.row:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    xor     r11, r11                ; block index
    mov     r12, rsi                ; xq cursor
    mov     rax, rdi                ; weight cursor
    mov     r13, r10
    and     r13, -2                 ; even block count
    jz      .tail
.blk2:
    movzx   ebx, word [rax]
    vmovd   xmm2, ebx
    vcvtph2ps xmm2, xmm2
    vmulss  xmm2, xmm2, [rdx + r11*4]
    vbroadcastss ymm2, xmm2
    vmovdqu ymm3, [rax + 2]
    vmovdqu ymm4, [r12]
    vpsignb ymm4, ymm4, ymm3
    vpabsb  ymm3, ymm3
    vpmaddubsw ymm3, ymm3, ymm4
    vpmaddwd ymm3, ymm3, ymm15
    vcvtdq2ps ymm3, ymm3
    vfmadd231ps ymm0, ymm3, ymm2

    movzx   ebx, word [rax + 34]
    vmovd   xmm5, ebx
    vcvtph2ps xmm5, xmm5
    vmulss  xmm5, xmm5, [rdx + r11*4 + 4]
    vbroadcastss ymm5, xmm5
    vmovdqu ymm6, [rax + 36]
    vmovdqu ymm7, [r12 + 32]
    vpsignb ymm7, ymm7, ymm6
    vpabsb  ymm6, ymm6
    vpmaddubsw ymm6, ymm6, ymm7
    vpmaddwd ymm6, ymm6, ymm15
    vcvtdq2ps ymm6, ymm6
    vfmadd231ps ymm1, ymm6, ymm5

    add     rax, 68
    add     r12, 64
    add     r11, 2
    cmp     r11, r13
    jb      .blk2
.tail:
    cmp     r11, r10
    jae     .sum
    movzx   ebx, word [rax]
    vmovd   xmm2, ebx
    vcvtph2ps xmm2, xmm2
    vmulss  xmm2, xmm2, [rdx + r11*4]
    vbroadcastss ymm2, xmm2
    vmovdqu ymm3, [rax + 2]
    vmovdqu ymm4, [r12]
    vpsignb ymm4, ymm4, ymm3
    vpabsb  ymm3, ymm3
    vpmaddubsw ymm3, ymm3, ymm4
    vpmaddwd ymm3, ymm3, ymm15
    vcvtdq2ps ymm3, ymm3
    vfmadd231ps ymm0, ymm3, ymm2
    add     rax, 34
.sum:
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss  [rcx], xmm0
    add     rcx, 4
    mov     rdi, rax                ; next row follows directly
    dec     r9
    jnz     .row
    vzeroupper
    pop     r13
    pop     r12
    pop     rbx
    ret

%ifidn __OUTPUT_FORMAT__, elf64
section .note.GNU-stack noalloc noexec nowrite progbits
%endif
