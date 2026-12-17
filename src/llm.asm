; ============================================================================
; src/llm.asm - Voltron-Equation-Lab hybrid GPT, pure x86-64 NASM (SSE2 + x87)
;
; A byte-level decoder-only transformer (4 layers, d=192, 4 heads, ctx 128, tied
; embeddings, LayerNorm, exact-erf GELU) whose every attention/MLP weight matrix is
; NOT stored densely but as the lab's hybrid representation
;
;       W  =  B(theta)  +  U V^T  +  S
;
;   B(theta)  equation-generated base: sum_k amp_k cos(2pi(fi_k*i/m + fj_k*j/n) + phase_k)
;   U V^T     low-rank correction
;   S         sparse residual (index + value pairs)
;
; llm_init() rebuilds each W (x87 fsincos for the equation, a rank-(2K+r) product for
; B + UV^T, then a scatter-add for S) into .bss the first time the model is used;
; inference then runs float32 matvecs. The embedded blob (llm_weights.bin) holds only
; the equation parameters, factors and sparse entries (see scripts/export_llm.py).
;
; Freestanding: no syscalls, no libc, no kernel symbols, SSE2 only (no AVX), so the
; same file links into the kernel and into a Linux test harness (tests/llm_harness.c).
;
; Exported (System V AMD64 ABI):
;   void llm_init(void);                      rebuild W from B + UV^T + S (idempotent)
;   const float *llm_forward(int token /*edi*/, int pos /*esi*/);
;       One transformer step at position pos (0..CTX-1); feed positions in order from 0.
;       Returns pointer to 256 logits. Calls llm_init on first use.
;   long llm_generate(const uint8_t *prompt /*rdi*/, long len /*rsi*/, long max_new /*rdx*/,
;                     float temperature /*xmm0*/, void (*emit)(int byte) /*rcx*/,
;                     uint64_t seed /*r8*/);
;       Feeds the prompt (last 64 bytes if longer), then generates up to max_new
;       bytes, calling emit(byte) for each. temperature <= 0 -> greedy argmax,
;       otherwise temperature softmax with min-p (0.02) truncation. Stops on byte 0
;       (document separator the model was trained with) or when the 128-byte
;       context is full. Returns number of bytes emitted.
; ============================================================================

bits 64
default rel

%include "llm_layout.inc"

global llm_init
global llm_forward
global llm_generate

section .rodata
align 64
llm_weights:    incbin "llm_weights.bin"

align 16
c_absmask:      dd 0x7FFFFFFF, 0, 0, 0
c_signmask:     dd 0x80000000, 0, 0, 0
c_one:          dd 1.0
c_half:         dd 0.5
c_zero:         dd 0.0
c_neg1:         dd -1.0
c_eps:          dd 1.0e-5
c_dim:          dd 192.0
c_att_scale:    dd 0.14433756729740643          ; 1/sqrt(48)
c_rsqrt2:       dd 0.70710678118654752
c_erf_p:        dd 0.3275911
c_erf_a1:       dd 0.254829592
c_erf_a2:       dd -0.284496736
c_erf_a3:       dd 1.421413741
c_erf_a4:       dd -1.453152027
c_erf_a5:       dd 1.061405429
c_minp:         dd 0.02
c_inv2_24:      dd 5.9604644775390625e-08       ; 2^-24
c_rng_mul:      dq 0x2545F4914F6CDD1D
c_rng_default:  dq 0x9E3779B97F4A7C15

section .bss
align 64
llm_x:          resd LLM_D                      ; residual stream
llm_h:          resd LLM_D                      ; layernorm output
llm_att:        resd LLM_D                      ; attention output (pre-proj)
llm_qkv:        resd 3*LLM_D
llm_ff:         resd 4*LLM_D
llm_logits:     resd LLM_VOCAB
llm_prob:       resd LLM_VOCAB
llm_sc:         resd LLM_CTX                    ; attention scores / probs
llm_kcache:     resd LLM_NLAYER*LLM_CTX*LLM_D
llm_vcache:     resd LLM_NLAYER*LLM_CTX*LLM_D
llm_W:          resd LLM_NLAYER*LLM_WSTRIDE      ; rebuilt dense weights (from B + UV^T + S)
llm_FU:         resd 768*LLM_KT                 ; scratch: [amp cos a | -amp sin a | U] rows
llm_FV:         resd 768*LLM_KT                 ; scratch: [cos b | sin b | V] rows
llm_ready:      resd 1
tmp_m:          resd 1
tmp_n:          resd 1
tmp_i:          resd 1
llm_rng:        resq 1
llm_temp:       resd 1
exp_tmp:        resd 1

section .text

%macro HSUM 2                                   ; horizontal add of 4 floats: %1 (result in low lane), %2 scratch
    movaps  %2, %1
    movhlps %2, %1
    addps   %1, %2
    movaps  %2, %1
    shufps  %2, %2, 0x55
    addss   %1, %2
%endmacro

; ---------------------------------------------------------------------------
; llm_expf: xmm0 = expf(xmm0) via x87 (2^(x*log2e)). Clobbers only xmm0 + x87 temps.
; ---------------------------------------------------------------------------
llm_expf:
    movss   [exp_tmp], xmm0
    fld     dword [exp_tmp]
    fldl2e
    fmulp   st1, st0
    fld     st0
    frndint
    fsub    st1, st0
    fxch    st1
    f2xm1
    fld1
    faddp   st1, st0
    fscale
    fstp    st1
    fstp    dword [exp_tmp]
    movss   xmm0, [exp_tmp]
    ret

; ---------------------------------------------------------------------------
; llm_layernorm: rdi=in[192] rsi=out[192] rdx=weight[192] rcx=bias[192]
; ---------------------------------------------------------------------------
llm_layernorm:
    xorps   xmm0, xmm0
    xor     eax, eax
.sum:
    movups  xmm1, [rdi + rax*4]
    addps   xmm0, xmm1
    add     eax, 4
    cmp     eax, LLM_D
    jb      .sum
    HSUM    xmm0, xmm1
    divss   xmm0, [c_dim]                       ; mean
    movaps  xmm3, xmm0
    shufps  xmm3, xmm3, 0
    xorps   xmm4, xmm4
    xor     eax, eax
.var:
    movups  xmm1, [rdi + rax*4]
    subps   xmm1, xmm3
    mulps   xmm1, xmm1
    addps   xmm4, xmm1
    add     eax, 4
    cmp     eax, LLM_D
    jb      .var
    HSUM    xmm4, xmm1
    divss   xmm4, [c_dim]
    addss   xmm4, [c_eps]
    sqrtss  xmm4, xmm4
    movss   xmm5, [c_one]
    divss   xmm5, xmm4
    shufps  xmm5, xmm5, 0                       ; 1/sqrt(var+eps)
    xor     eax, eax
.out:
    movups  xmm1, [rdi + rax*4]
    subps   xmm1, xmm3
    mulps   xmm1, xmm5
    movups  xmm2, [rdx + rax*4]
    mulps   xmm1, xmm2
    movups  xmm2, [rcx + rax*4]
    addps   xmm1, xmm2
    movups  [rsi + rax*4], xmm1
    add     eax, 4
    cmp     eax, LLM_D
    jb      .out
    ret

; ---------------------------------------------------------------------------
; llm_matvec: y = (+)? W x      W = float32 [out][in] (row-major)
;   rdi=W  rsi=x  rdx=y  ecx=out  r8d=in (multiple of 4)  r9d=1 -> y += result
; ---------------------------------------------------------------------------
llm_matvec:
    mov     rax, rdi
    xor     r10d, r10d
.row:
    xorps   xmm0, xmm0
    xor     r11d, r11d
.dot:
    movups  xmm1, [rax + r11*4]
    movups  xmm2, [rsi + r11*4]
    mulps   xmm1, xmm2
    addps   xmm0, xmm1
    add     r11d, 4
    cmp     r11d, r8d
    jb      .dot
    HSUM    xmm0, xmm1
    test    r9d, r9d
    jz      .store
    addss   xmm0, [rdx + r10*4]
.store:
    movss   [rdx + r10*4], xmm0
    lea     rax, [rax + r8*4]
    inc     r10d
    cmp     r10d, ecx
    jb      .row
    ret

; ---------------------------------------------------------------------------
; llm_rebuild: W[m][n] = B + U V^T + S   from one hybrid record
;   rdi=record  esi=m(out)  edx=n(in)  ecx=nnz  r8=dest W (float32, row-major)
; Record: amp[K] fi[K] fj[K] phase[K] U[m][r] V[n][r] s_idx[nnz]:u32 s_val[nnz]:f32
; B[i][j] = sum_k amp_k cos(a_ik + b_jk),  a_ik = 2pi fi_k i/m,  b_jk = 2pi fj_k j/n + phase_k
;         = FU[i] . FV[j]  with  FU = [amp cos a | -amp sin a | U],  FV = [cos b | sin b | V]
; ---------------------------------------------------------------------------
llm_rebuild:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13d, esi
    mov     r14d, edx
    mov     r15d, ecx
    mov     rbp, r8
    mov     [tmp_m], esi
    mov     [tmp_n], edx

    ; ---- FU rows (m of them) ------------------------------------------------
    lea     rbx, [llm_FU]
    xor     r10d, r10d
.fu_i:
    mov     [tmp_i], r10d
    imul    eax, r10d, LLM_KT*4
    lea     rdx, [rbx + rax]
    xor     r11d, r11d
.fu_k:
    fld     dword [r12 + LLM_K*4 + r11*4]       ; fi_k
    fldpi
    fadd    st0, st0
    fmulp   st1, st0                            ; 2pi fi
    fild    dword [tmp_i]
    fmulp   st1, st0
    fidiv   dword [tmp_m]                       ; a = 2pi fi i/m
    fsincos                                     ; st0=cos st1=sin
    fld     dword [r12 + r11*4]                 ; amp
    fmul    st1, st0
    fmulp   st2, st0                            ; st0=amp cos  st1=amp sin
    fstp    dword [rdx + r11*4]
    fchs
    fstp    dword [rdx + LLM_K*4 + r11*4]
    inc     r11d
    cmp     r11d, LLM_K
    jb      .fu_k
    imul    eax, r10d, LLM_R*4
    lea     rsi, [r12 + LLM_K*16 + rax]         ; U[i]
    xor     ecx, ecx
.fu_c:
    movups  xmm0, [rsi + rcx*4]
    movups  [rdx + LLM_K*8 + rcx*4], xmm0
    add     ecx, 4
    cmp     ecx, LLM_R
    jb      .fu_c
    inc     r10d
    cmp     r10d, r13d
    jb      .fu_i

    ; ---- FV rows (n of them) ------------------------------------------------
    lea     rbx, [llm_FV]
    mov     eax, r13d
    imul    eax, LLM_R*4
    lea     r9, [r12 + LLM_K*16]
    add     r9, rax                             ; V base
    xor     r10d, r10d
.fv_j:
    mov     [tmp_i], r10d
    imul    eax, r10d, LLM_KT*4
    lea     rdx, [rbx + rax]
    xor     r11d, r11d
.fv_k:
    fld     dword [r12 + LLM_K*8 + r11*4]       ; fj_k
    fldpi
    fadd    st0, st0
    fmulp   st1, st0
    fild    dword [tmp_i]
    fmulp   st1, st0
    fidiv   dword [tmp_n]
    fadd    dword [r12 + LLM_K*12 + r11*4]      ; + phase_k
    fsincos
    fstp    dword [rdx + r11*4]                 ; cos b
    fstp    dword [rdx + LLM_K*4 + r11*4]       ; sin b
    inc     r11d
    cmp     r11d, LLM_K
    jb      .fv_k
    imul    eax, r10d, LLM_R*4
    lea     rsi, [r9 + rax]                     ; V[j]
    xor     ecx, ecx
.fv_c:
    movups  xmm0, [rsi + rcx*4]
    movups  [rdx + LLM_K*8 + rcx*4], xmm0
    add     ecx, 4
    cmp     ecx, LLM_R
    jb      .fv_c
    inc     r10d
    cmp     r10d, r14d
    jb      .fv_j

    ; ---- W[i][j] = FU[i] . FV[j] ---------------------------------------------
    lea     rdi, [llm_FU]
    lea     rsi, [llm_FV]
    mov     rdx, rbp
    xor     r10d, r10d
.d_i:
    imul    eax, r10d, LLM_KT*4
    lea     r8, [rdi + rax]
    xor     r11d, r11d
.d_j:
    imul    eax, r11d, LLM_KT*4
    lea     r9, [rsi + rax]
    xorps   xmm0, xmm0
    xor     ecx, ecx
.d_c:
    movups  xmm1, [r8 + rcx*4]
    movups  xmm2, [r9 + rcx*4]
    mulps   xmm1, xmm2
    addps   xmm0, xmm1
    add     ecx, 4
    cmp     ecx, LLM_KT
    jb      .d_c
    HSUM    xmm0, xmm1
    movss   [rdx], xmm0
    add     rdx, 4
    inc     r11d
    cmp     r11d, r14d
    jb      .d_j
    inc     r10d
    cmp     r10d, r13d
    jb      .d_i

    ; ---- + S (sparse residual) ----------------------------------------------
    test    r15d, r15d
    jz      .done
    mov     eax, r13d
    add     eax, r14d
    imul    eax, LLM_R*4
    lea     rsi, [r12 + LLM_K*16]
    add     rsi, rax                            ; s_idx
    lea     rdx, [rsi + r15*4]                  ; s_val
    xor     ecx, ecx
.sc:
    mov     eax, [rsi + rcx*4]
    movss   xmm0, [rdx + rcx*4]
    addss   xmm0, [rbp + rax*4]
    movss   [rbp + rax*4], xmm0
    inc     ecx
    cmp     ecx, r15d
    jb      .sc
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; llm_init: rebuild every layer's four weight matrices from B + UV^T + S (once)
; ---------------------------------------------------------------------------
llm_init:
    cmp     dword [llm_ready], 0
    jne     .ret
    push    rbx
    push    r12
    push    r13
    lea     rbx, [llm_weights]
    xor     r12d, r12d
.layer:
    imul    rax, r12, LLM_LSTRIDE
    lea     r13, [rbx + LLM_OFF_LAYERS]
    add     r13, rax
    imul    rax, r12, LLM_WSTRIDE*4
    lea     r8, [llm_W]
    add     r8, rax
    push    r8
    lea     rdi, [r13 + LLM_L_QKV]
    mov     esi, 3*LLM_D
    mov     edx, LLM_D
    mov     ecx, LLM_NNZ_QKV
    add     r8, LLM_W_QKV*4
    call    llm_rebuild
    mov     r8, [rsp]
    lea     rdi, [r13 + LLM_L_PROJ]
    mov     esi, LLM_D
    mov     edx, LLM_D
    mov     ecx, LLM_NNZ_PROJ
    add     r8, LLM_W_PROJ*4
    call    llm_rebuild
    mov     r8, [rsp]
    lea     rdi, [r13 + LLM_L_UP]
    mov     esi, 4*LLM_D
    mov     edx, LLM_D
    mov     ecx, LLM_NNZ_UP
    add     r8, LLM_W_UP*4
    call    llm_rebuild
    pop     r8
    lea     rdi, [r13 + LLM_L_DOWN]
    mov     esi, LLM_D
    mov     edx, 4*LLM_D
    mov     ecx, LLM_NNZ_DOWN
    add     r8, LLM_W_DOWN*4
    call    llm_rebuild
    inc     r12d
    cmp     r12d, LLM_NLAYER
    jb      .layer
    mov     dword [llm_ready], 1
    pop     r13
    pop     r12
    pop     rbx
.ret:
    ret

; ---------------------------------------------------------------------------
; llm_gelu: in place, rdi=ptr, esi=n.  x*0.5*(1+erf(x/sqrt2)),
; erf by Abramowitz-Stegun 7.1.26 (|err| < 1.5e-7).
; ---------------------------------------------------------------------------
llm_gelu:
    xor     ecx, ecx
.lp:
    movss   xmm8, [rdi + rcx*4]                 ; x
    movaps  xmm1, xmm8
    mulss   xmm1, [c_rsqrt2]                    ; z
    movaps  xmm2, xmm1
    andps   xmm2, [c_absmask]                   ; a = |z|
    movss   xmm3, [c_erf_p]
    mulss   xmm3, xmm2
    addss   xmm3, [c_one]
    movss   xmm4, [c_one]
    divss   xmm4, xmm3                          ; t
    movss   xmm5, [c_erf_a5]
    mulss   xmm5, xmm4
    addss   xmm5, [c_erf_a4]
    mulss   xmm5, xmm4
    addss   xmm5, [c_erf_a3]
    mulss   xmm5, xmm4
    addss   xmm5, [c_erf_a2]
    mulss   xmm5, xmm4
    addss   xmm5, [c_erf_a1]
    mulss   xmm5, xmm4                          ; poly(t)*t
    movaps  xmm0, xmm2
    mulss   xmm0, xmm0
    mulss   xmm0, [c_neg1]                      ; -a^2
    call    llm_expf
    mulss   xmm0, xmm5
    movss   xmm6, [c_one]
    subss   xmm6, xmm0                          ; erf(|z|)
    andps   xmm1, [c_signmask]
    orps    xmm6, xmm1                          ; erf(z)
    addss   xmm6, [c_one]
    mulss   xmm6, xmm8
    mulss   xmm6, [c_half]
    movss   [rdi + rcx*4], xmm6
    inc     ecx
    cmp     ecx, esi
    jb      .lp
    ret

; ---------------------------------------------------------------------------
; llm_attn: causal multi-head attention for one layer at one position.
;   edi=layer  esi=pos.  Reads llm_qkv, appends k/v to the cache, writes llm_att.
; ---------------------------------------------------------------------------
llm_attn:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, esi                           ; pos
    imul    eax, edi, LLM_CTX*LLM_D*4
    lea     rbx, [llm_kcache]
    add     rbx, rax                            ; this layer's K cache
    lea     rbp, [llm_vcache]
    add     rbp, rax                            ; this layer's V cache
    imul    eax, r12d, LLM_D*4
    lea     rdi, [rbx + rax]                    ; K[pos]
    lea     rsi, [rbp + rax]                    ; V[pos]
    lea     rdx, [llm_qkv + LLM_D*4]
    xor     ecx, ecx
.cp:
    movups  xmm0, [rdx + rcx*4]
    movups  [rdi + rcx*4], xmm0
    movups  xmm0, [rdx + rcx*4 + LLM_D*4]
    movups  [rsi + rcx*4], xmm0
    add     ecx, 4
    cmp     ecx, LLM_D
    jb      .cp

    xor     r13d, r13d                          ; head offset (floats) = h*48
.head:
    ; scores[t] = q_h . k_t,h / sqrt(48)
    mov     eax, 0xFF800000                     ; -inf
    movd    xmm7, eax
    xor     r14d, r14d                          ; t
.score:
    imul    eax, r14d, LLM_D*4
    lea     rsi, [rbx + rax]
    lea     rsi, [rsi + r13*4]                  ; k_t,h
    lea     rdi, [llm_qkv + r13*4]              ; q_h
    xorps   xmm0, xmm0
    xor     ecx, ecx
.sdot:
    movups  xmm1, [rdi + rcx*4]
    movups  xmm2, [rsi + rcx*4]
    mulps   xmm1, xmm2
    addps   xmm0, xmm1
    add     ecx, 4
    cmp     ecx, LLM_HD
    jb      .sdot
    HSUM    xmm0, xmm1
    mulss   xmm0, [c_att_scale]
    lea     rax, [llm_sc]
    movss   [rax + r14*4], xmm0
    maxss   xmm7, xmm0
    inc     r14d
    cmp     r14d, r12d
    jbe     .score
    ; softmax
    xorps   xmm6, xmm6
    xor     r14d, r14d
.exp:
    lea     rax, [llm_sc]
    movss   xmm0, [rax + r14*4]
    subss   xmm0, xmm7
    call    llm_expf
    lea     rax, [llm_sc]
    movss   [rax + r14*4], xmm0
    addss   xmm6, xmm0
    inc     r14d
    cmp     r14d, r12d
    jbe     .exp
    movss   xmm5, [c_one]
    divss   xmm5, xmm6
    shufps  xmm5, xmm5, 0                       ; 1/sum
    ; out_h = sum_t p_t * v_t,h
    lea     rdi, [llm_att + r13*4]
    xorps   xmm0, xmm0
    xor     ecx, ecx
.zero:
    movups  [rdi + rcx*4], xmm0
    add     ecx, 4
    cmp     ecx, LLM_HD
    jb      .zero
    xor     r14d, r14d
.mix:
    lea     rax, [llm_sc]
    movss   xmm3, [rax + r14*4]
    shufps  xmm3, xmm3, 0
    mulps   xmm3, xmm5                          ; p_t (broadcast)
    imul    eax, r14d, LLM_D*4
    lea     rsi, [rbp + rax]
    lea     rsi, [rsi + r13*4]                  ; v_t,h
    xor     ecx, ecx
.mixd:
    movups  xmm1, [rsi + rcx*4]
    mulps   xmm1, xmm3
    movups  xmm2, [rdi + rcx*4]
    addps   xmm2, xmm1
    movups  [rdi + rcx*4], xmm2
    add     ecx, 4
    cmp     ecx, LLM_HD
    jb      .mixd
    inc     r14d
    cmp     r14d, r12d
    jbe     .mix
    add     r13d, LLM_HD
    cmp     r13d, LLM_D
    jb      .head
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; const float *llm_forward(int token, int pos)
; ---------------------------------------------------------------------------
llm_forward:
    cmp     dword [llm_ready], 0
    jne     .go
    push    rdi
    push    rsi
    call    llm_init
    pop     rsi
    pop     rdi
.go:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, esi                           ; pos
    lea     rbx, [llm_weights]
    ; ---- embedding: x = tok[t] + pos[p] --------------------------------------
    mov     eax, edi
    imul    eax, eax, LLM_D*4
    lea     rdi, [rbx + LLM_OFF_TOK]
    add     rdi, rax
    imul    eax, r12d, LLM_D*4
    lea     rsi, [rbx + LLM_OFF_POS]
    add     rsi, rax
    lea     rdx, [llm_x]
    xor     ecx, ecx
.emb:
    movups  xmm0, [rdi + rcx*4]
    movups  xmm1, [rsi + rcx*4]
    addps   xmm0, xmm1
    movups  [rdx + rcx*4], xmm0
    add     ecx, 4
    cmp     ecx, LLM_D
    jb      .emb

    xor     r14d, r14d                          ; layer
.layer:
    imul    rax, r14, LLM_LSTRIDE
    lea     r13, [rbx + LLM_OFF_LAYERS]
    add     r13, rax                            ; layer blob (LayerNorm params)
    imul    rax, r14, LLM_WSTRIDE*4
    lea     r15, [llm_W]
    add     r15, rax                            ; layer's rebuilt dense weights
    lea     rdi, [llm_x]
    lea     rsi, [llm_h]
    lea     rdx, [r13 + LLM_L_LN1W]
    lea     rcx, [r13 + LLM_L_LN1B]
    call    llm_layernorm
    lea     rdi, [r15 + LLM_W_QKV*4]
    lea     rsi, [llm_h]
    lea     rdx, [llm_qkv]
    mov     ecx, 3*LLM_D
    mov     r8d, LLM_D
    xor     r9d, r9d
    call    llm_matvec
    mov     edi, r14d
    mov     esi, r12d
    call    llm_attn
    lea     rdi, [r15 + LLM_W_PROJ*4]
    lea     rsi, [llm_att]
    lea     rdx, [llm_x]
    mov     ecx, LLM_D
    mov     r8d, LLM_D
    mov     r9d, 1
    call    llm_matvec
    lea     rdi, [llm_x]
    lea     rsi, [llm_h]
    lea     rdx, [r13 + LLM_L_LN2W]
    lea     rcx, [r13 + LLM_L_LN2B]
    call    llm_layernorm
    lea     rdi, [r15 + LLM_W_UP*4]
    lea     rsi, [llm_h]
    lea     rdx, [llm_ff]
    mov     ecx, 4*LLM_D
    mov     r8d, LLM_D
    xor     r9d, r9d
    call    llm_matvec
    lea     rdi, [llm_ff]
    mov     esi, 4*LLM_D
    call    llm_gelu
    lea     rdi, [r15 + LLM_W_DOWN*4]
    lea     rsi, [llm_ff]
    lea     rdx, [llm_x]
    mov     ecx, LLM_D
    mov     r8d, 4*LLM_D
    mov     r9d, 1
    call    llm_matvec
    inc     r14d
    cmp     r14d, LLM_NLAYER
    jb      .layer

    lea     rdi, [llm_x]
    lea     rsi, [llm_h]
    lea     rdx, [rbx + LLM_OFF_LNFW]
    lea     rcx, [rbx + LLM_OFF_LNFB]
    call    llm_layernorm
    lea     rdi, [rbx + LLM_OFF_TOK]
    lea     rsi, [llm_h]
    lea     rdx, [llm_logits]
    mov     ecx, LLM_VOCAB
    mov     r8d, LLM_D
    xor     r9d, r9d
    call    llm_matvec
    lea     rax, [llm_logits]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; llm_sample: eax = next byte from llm_logits using llm_temp / llm_rng
; ---------------------------------------------------------------------------
llm_sample:
    lea     rdi, [llm_logits]
    movss   xmm7, [rdi]                         ; running max
    xor     eax, eax                            ; argmax
    mov     ecx, 1
.am:
    movss   xmm1, [rdi + rcx*4]
    ucomiss xmm1, xmm7
    jbe     .am_next
    movaps  xmm7, xmm1
    mov     eax, ecx
.am_next:
    inc     ecx
    cmp     ecx, LLM_VOCAB
    jb      .am
    movss   xmm6, [llm_temp]
    ucomiss xmm6, [c_zero]
    jbe     .ret                                ; temp <= 0 -> greedy
    movss   xmm5, [c_one]
    divss   xmm5, xmm6                          ; 1/T
    lea     rsi, [llm_prob]
    xorps   xmm4, xmm4                          ; sum
    xor     ecx, ecx
.sm:
    movss   xmm0, [rdi + rcx*4]
    subss   xmm0, xmm7
    mulss   xmm0, xmm5
    call    llm_expf
    movss   [rsi + rcx*4], xmm0
    inc     ecx
    cmp     ecx, LLM_VOCAB
    jb      .sm
    ; min-p: drop tokens with p < 0.02 * p_max (p_max == 1 after the shift)
    movss   xmm3, [c_minp]
    xorps   xmm4, xmm4
    xor     ecx, ecx
.mp:
    movss   xmm0, [rsi + rcx*4]
    ucomiss xmm0, xmm3
    jae     .keep
    xorps   xmm0, xmm0
    movss   [rsi + rcx*4], xmm0
.keep:
    addss   xmm4, xmm0
    inc     ecx
    cmp     ecx, LLM_VOCAB
    jb      .mp
    ; xorshift64*
    mov     rdx, [llm_rng]
    mov     r8, rdx
    shr     r8, 12
    xor     rdx, r8
    mov     r8, rdx
    shl     r8, 25
    xor     rdx, r8
    mov     r8, rdx
    shr     r8, 27
    xor     rdx, r8
    mov     [llm_rng], rdx
    imul    rdx, [c_rng_mul]
    shr     rdx, 40                             ; top 24 bits
    cvtsi2ss xmm0, rdx
    mulss   xmm0, [c_inv2_24]                   ; u in [0,1)
    mulss   xmm0, xmm4                          ; target mass
    xorps   xmm1, xmm1                          ; cumulative
    xor     ecx, ecx
.pick:
    addss   xmm1, [rsi + rcx*4]
    ucomiss xmm1, xmm0
    ja      .chosen
    inc     ecx
    cmp     ecx, LLM_VOCAB
    jb      .pick
    jmp     .fallback
.chosen:
    mov     eax, ecx
    ret
.fallback:
    ; u*sum rounded to >= total: use the last token with non-zero probability
    mov     ecx, LLM_VOCAB - 1
.back:
    movss   xmm0, [rsi + rcx*4]
    ucomiss xmm0, [c_zero]
    ja      .chosen
    dec     ecx
    jnz     .back
.ret:
    ret

; ---------------------------------------------------------------------------
; long llm_generate(prompt, len, max_new, float temp (xmm0), emit, seed (r8))
; ---------------------------------------------------------------------------
llm_generate:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                              ; 16-byte align for the emit callback
    movss   [llm_temp], xmm0
    mov     rax, r8
    test    rax, rax
    jnz     .seeded
    mov     rax, [c_rng_default]
.seeded:
    mov     [llm_rng], rax
    mov     r12, rdi                            ; prompt
    mov     r13, rsi                            ; len
    mov     r14, rdx                            ; max_new
    mov     r15, rcx                            ; emit
    cmp     r13, 64
    jbe     .lenok
    mov     rax, r13
    sub     rax, 64
    add     r12, rax
    mov     r13d, 64
.lenok:
    xor     ebp, ebp                            ; pos
    test    r13, r13
    jnz     .prefill
    ; empty prompt: seed the context with a newline
    mov     edi, 10
    xor     esi, esi
    call    llm_forward
    mov     ebp, 1
    jmp     .gen_init
.prefill:
    xor     ebx, ebx
.pf:
    movzx   edi, byte [r12 + rbx]
    mov     esi, ebp
    call    llm_forward
    inc     ebp
    inc     rbx
    cmp     rbx, r13
    jb      .pf
.gen_init:
    xor     ebx, ebx                            ; generated count
.gl:
    cmp     rbx, r14
    jae     .done
    call    llm_sample
    test    eax, eax
    jz      .done                               ; byte 0 = end of document
    mov     r12d, eax                           ; token
    test    r15, r15
    jz      .noemit
    mov     edi, r12d
    call    r15
.noemit:
    inc     rbx
    cmp     ebp, LLM_CTX
    jae     .done                               ; context full
    mov     edi, r12d
    mov     esi, ebp
    call    llm_forward
    inc     ebp
    jmp     .gl
.done:
    mov     rax, rbx
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
