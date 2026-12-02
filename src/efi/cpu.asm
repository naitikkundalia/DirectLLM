; cpu.asm — UEFI entry + AP trampoline (win64 object, MS x64 ABI). Runs before any AVX code:
; the C side is built with -mavx2, so AVX state must be enabled (CR4.OSXSAVE, XCR0) on every core first.
bits 64
default rel
section .text
global efi_entry, ap_entry
extern efi_main, ap_main

; eax = 0 if AVX2+FMA+F16C+XSAVE present and now enabled on this core, else 1
enable_avx:
    push    rbx
    mov     eax, 1
    cpuid
    mov     r8d, ecx
    and     r8d, (1 << 26) | (1 << 28) | (1 << 12) | (1 << 29)   ; XSAVE, AVX, FMA, F16C
    cmp     r8d, (1 << 26) | (1 << 28) | (1 << 12) | (1 << 29)
    jne     .no
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    test    ebx, 1 << 5                                          ; AVX2
    jz      .no
    mov     rax, cr4
    or      rax, (1 << 18) | (1 << 9) | (1 << 10)                ; OSXSAVE, OSFXSR, OSXMMEXCPT
    mov     cr4, rax
    xor     ecx, ecx
    xgetbv
    or      eax, 7                                               ; x87, SSE, AVX state
    xor     ecx, ecx
    xsetbv
    xor     eax, eax
    pop     rbx
    ret
.no:
    mov     eax, 1
    pop     rbx
    ret

; EFI_STATUS efi_entry(EFI_HANDLE image, EFI_SYSTEM_TABLE *st)
efi_entry:
    push    rcx
    push    rdx
    sub     rsp, 8
    call    enable_avx
    add     rsp, 8
    pop     rdx
    pop     rcx
    test    eax, eax
    jnz     .unsup
    jmp     efi_main                ; tail call, same arguments
.unsup:
    mov     rax, 0x8000000000000003 ; EFI_UNSUPPORTED (no AVX2/FMA/F16C)
    ret

; void ap_entry(ap_arg *a)   called by EFI_MP_SERVICES on an AP; never returns.
; ap_arg: u64 cr3, u64 stack_top, u64 unused
ap_entry:
    mov     rsi, rcx
    call    enable_avx
    mov     rax, [rsi]
    mov     cr3, rax                ; our page tables (identity map + weights window)
    mov     rsp, [rsi + 8]
    and     rsp, -16
    sub     rsp, 32                 ; shadow space
    call    ap_main
.hang:
    pause
    jmp     .hang
