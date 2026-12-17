; ============================================================================
; src/iokit.asm — IOKit-style device registry, matching, and driver ports
; Zero-App Ephemeral OS (Stage 2c) — Pure x86-64 NASM
;
; Concepts (public IOKit model, reimplemented minimally):
;   nub          a discovered device (vendor, device, 24-bit class, location)
;   personality  a driver's matching dictionary + probe/start/power hooks
;   matching     passive: wildcard-or-equal on vendor/device, masked class
;                score = base + 1000/vendor + 1000/device + 100/class-byte
;                probe(nub) may veto (<0) or boost (>=0) the score
;   start        winner is started; if start fails the next-best candidate
;                is tried (real IOKit behaviour), failed attempts are torn down
;   driver port  every started driver instance is its own Mach task holding
;                the RECEIVE right to a private port; nobody else can read it
;   open         io_service_open() mints a SEND right to that port for a
;                client — only if the personality is PUBLIC or the client is
;                the kernel task (least privilege: default deny)
;   terminate    hot-unplug: driver task destroyed => port dead => every
;                client's send right turns into DEAD_NAME
;   late match   registering a personality re-matches all unbound nubs
;
; Hooks (SysV):  probe(rdi=nub*) -> eax >=0 boost / <0 veto
;                start(rdi=nub*, rsi=driver task, rdx=driver port name) -> 0 ok
;                power(rdi=nub*, rsi=state) -> 0 ok
;
; TCB: ~330 instructions + mach.asm. Static tables, no heap, no user pointers.
; ============================================================================

bits 64
default rel

%include "constants.inc"

%define IO_MAX_NUBS     32
%define IO_MAX_PERS     16
%define NUB_SZ          80
%define PERS_SZ         96

%define N_STATE         0
%define N_VENDOR        8
%define N_DEVICE        16
%define N_CLASS         24
%define N_DRV           32                  ; personality idx + 1, 0 = unbound
%define N_TASK          40
%define N_PORT          48
%define N_PWR           56
%define N_LOC           64                  ; (dev << 3) | func on bus 0

%define P_NAME          0
%define P_VENDOR        8
%define P_DEVICE        16
%define P_CLASS         24
%define P_MASK          32
%define P_BASE          40
%define P_FLAGS         48
%define P_PROBE         56
%define P_START         64
%define P_POWER         72

%define IO_PUBLIC       1                   ; any task may open (else kernel only)

%define IO_NOT_FOUND    0x10
%define IO_NOT_BOUND    0x11
%define IO_DENIED       0x12
%define IO_UNSUPPORTED  0x13

%define RIGHT_SEND      2
%define MACH_NO_ERR     0

extern mach_reset
extern mach_task_create
extern mach_task_destroy
extern mach_port_allocate
extern mach_port_insert_right
extern mach_msg_send
extern mach_msg_recv
extern console_write_cstr
extern console_write_dec
extern console_putc

global io_init
global io_register_personality
global io_register_nub
global io_service_open
global io_set_power
global io_terminate
global io_pci_scan
global io_dump
global io_load_builtin
global cmd_iokit_selftest
global g_io_ktask

section .text

io_init:
    lea     rdi, [g_io_state]
    mov     ecx, g_io_state_end - g_io_state
    shr     ecx, 3
    xor     eax, eax
    rep     stosq
    call    mach_task_create            ; the kernel's own task
    mov     [g_io_ktask], rax
    ret

; rdi = nub index -> rax = nub ptr
io_nub_ptr:
    imul    rax, rdi, NUB_SZ
    lea     rdx, [g_io_nubs]
    add     rax, rdx
    ret

; rdi = pers*, rsi = nub* -> rax = score or -1 (no match)
io_score:
    xor     eax, eax
    mov     rcx, [rdi + P_VENDOR]
    test    rcx, rcx
    jz      .dev
    cmp     rcx, [rsi + N_VENDOR]
    jne     .no
    add     rax, 1000
.dev:
    mov     rcx, [rdi + P_DEVICE]
    test    rcx, rcx
    jz      .cls
    cmp     rcx, [rsi + N_DEVICE]
    jne     .no
    add     rax, 1000
.cls:
    mov     rcx, [rdi + P_MASK]
    test    rcx, rcx
    jz      .base
    mov     rdx, [rsi + N_CLASS]
    xor     rdx, [rdi + P_CLASS]
    and     rdx, rcx
    jnz     .no
    test    ecx, 0xFF0000
    jz      .c1
    add     rax, 100
.c1:test    ecx, 0x00FF00
    jz      .c2
    add     rax, 100
.c2:test    ecx, 0x0000FF
    jz      .base
    add     rax, 100
.base:
    add     rax, [rdi + P_BASE]
    ret
.no:
    mov     rax, -1
    ret

; rdi = nub index. Scores every personality (probe may veto/boost), then
; starts candidates best-first until one succeeds.
io_match_nub:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15, rdi
    call    io_nub_ptr
    mov     rbx, rax
    xor     r12d, r12d
.p1:
    cmp     r12, [g_io_npers]
    jae     .p2
    imul    r14, r12, PERS_SZ
    lea     rax, [g_io_pers]
    add     r14, rax
    mov     rdi, r14
    mov     rsi, rbx
    call    io_score
    test    rax, rax
    js      .store
    mov     rcx, [r14 + P_PROBE]
    test    rcx, rcx
    jz      .store
    mov     r13, rax
    mov     rdi, rbx
    call    rcx
    test    eax, eax
    js      .veto
    mov     eax, eax
    add     rax, r13
    jmp     .store
.veto:
    mov     rax, -1
.store:
    lea     rcx, [g_io_scores]
    mov     [rcx + r12*8], rax
    inc     r12
    jmp     .p1

.p2:
    lea     r8, [g_io_scores]
.pick:
    mov     r13, -1
    mov     rdx, -1
    xor     r12d, r12d
.pk:cmp     r12, [g_io_npers]
    jae     .picked
    mov     rax, [r8 + r12*8]
    cmp     rax, rdx
    jle     .pknx
    mov     rdx, rax
    mov     r13, r12
.pknx:
    inc     r12
    jmp     .pk
.picked:
    cmp     r13, -1
    je      .out
    mov     qword [r8 + r13*8], -1      ; consume candidate
    call    mach_task_create
    cmp     eax, -1
    je      .out
    mov     r12, rax                    ; driver task
    mov     rdi, r12
    call    mach_port_allocate
    test    rax, rax
    jz      .undo
    mov     r14, rax                    ; driver port name
    imul    rcx, r13, PERS_SZ
    lea     rax, [g_io_pers]
    add     rcx, rax
    mov     rax, [rcx + P_START]
    test    rax, rax
    jz      .bound
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r14
    call    rax
    test    eax, eax
    jnz     .undo
.bound:
    lea     rax, [r13 + 1]
    mov     [rbx + N_DRV], rax
    mov     [rbx + N_TASK], r12
    mov     [rbx + N_PORT], r14
    jmp     .out
.undo:
    mov     rdi, r12
    call    mach_task_destroy
    lea     r8, [g_io_scores]
    jmp     .pick
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; rdi = src personality template (PERS_SZ bytes) -> eax = idx or -1
io_register_personality:
    push    rbx
    push    r12
    push    r13
    mov     rax, [g_io_npers]
    cmp     rax, IO_MAX_PERS
    jae     .full
    mov     r12, rax
    imul    rdx, rax, PERS_SZ
    mov     rsi, rdi
    lea     rdi, [g_io_pers]
    add     rdi, rdx
    mov     ecx, PERS_SZ / 8
    rep     movsq
    inc     qword [g_io_npers]
    xor     ebx, ebx                    ; late match of unbound nubs
.l: cmp     ebx, IO_MAX_NUBS
    jae     .done
    mov     rdi, rbx
    call    io_nub_ptr
    cmp     qword [rax + N_STATE], 1
    jne     .n
    cmp     qword [rax + N_DRV], 0
    jne     .n
    mov     rdi, rbx
    call    io_match_nub
.n: inc     ebx
    jmp     .l
.done:
    mov     eax, r12d
    jmp     .ret
.full:
    mov     eax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; rdi=vendor rsi=device rdx=class24 rcx=loc -> eax = nub idx or -1
io_register_nub:
    push    rbx
    xor     eax, eax
.f: cmp     eax, IO_MAX_NUBS
    jae     .full
    imul    r9, rax, NUB_SZ
    lea     r8, [g_io_nubs]
    add     r8, r9
    cmp     qword [r8], 0
    je      .got
    inc     eax
    jmp     .f
.got:
    mov     qword [r8 + N_STATE], 1
    mov     [r8 + N_VENDOR], rdi
    mov     [r8 + N_DEVICE], rsi
    mov     [r8 + N_CLASS], rdx
    mov     qword [r8 + N_DRV], 0
    mov     qword [r8 + N_TASK], 0
    mov     qword [r8 + N_PORT], 0
    mov     qword [r8 + N_PWR], 0
    mov     [r8 + N_LOC], rcx
    mov     ebx, eax
    mov     rdi, rax
    call    io_match_nub
    mov     eax, ebx
    pop     rbx
    ret
.full:
    mov     eax, -1
    pop     rbx
    ret

; rdi=client task rsi=nub idx -> eax err, edx = client's name for driver port
io_service_open:
    push    rbx
    mov     rbx, rdi
    cmp     rsi, IO_MAX_NUBS
    jae     .nf
    mov     rdi, rsi
    call    io_nub_ptr
    cmp     qword [rax + N_STATE], 1
    jne     .nf
    mov     rcx, [rax + N_DRV]
    test    rcx, rcx
    jz      .nb
    dec     rcx
    imul    rcx, rcx, PERS_SZ
    lea     rdx, [g_io_pers]
    add     rcx, rdx
    test    qword [rcx + P_FLAGS], IO_PUBLIC
    jnz     .ok
    cmp     rbx, [g_io_ktask]
    jne     .denied
.ok:
    mov     rdi, [rax + N_TASK]
    mov     rsi, [rax + N_PORT]
    mov     rdx, rbx
    mov     ecx, RIGHT_SEND
    call    mach_port_insert_right
    pop     rbx
    ret
.nf:     mov eax, IO_NOT_FOUND
         jmp .e
.nb:     mov eax, IO_NOT_BOUND
         jmp .e
.denied: mov eax, IO_DENIED
.e: xor     edx, edx
    pop     rbx
    ret

; rdi = nub idx, rsi = power state -> eax err
io_set_power:
    push    rbx
    push    r12
    push    r13
    cmp     rdi, IO_MAX_NUBS
    jae     .nf
    mov     r12, rsi
    call    io_nub_ptr
    mov     rbx, rax
    cmp     qword [rbx + N_STATE], 1
    jne     .nf
    mov     rcx, [rbx + N_DRV]
    test    rcx, rcx
    jz      .unsup
    dec     rcx
    imul    rcx, rcx, PERS_SZ
    lea     rdx, [g_io_pers]
    mov     rax, [rdx + rcx + P_POWER]
    test    rax, rax
    jz      .unsup
    mov     rdi, rbx
    mov     rsi, r12
    call    rax
    test    eax, eax
    jnz     .ret
    mov     [rbx + N_PWR], r12
    xor     eax, eax
    jmp     .ret
.nf:    mov eax, IO_NOT_FOUND
        jmp .ret
.unsup: mov eax, IO_UNSUPPORTED
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; rdi = nub idx: hot-unplug. Driver task dies => its port is dead for all.
io_terminate:
    push    rbx
    cmp     rdi, IO_MAX_NUBS
    jae     .nf
    call    io_nub_ptr
    mov     rbx, rax
    cmp     qword [rbx + N_STATE], 1
    jne     .nf
    cmp     qword [rbx + N_DRV], 0
    je      .clr
    mov     rdi, [rbx + N_TASK]
    call    mach_task_destroy
.clr:
    mov     qword [rbx + N_STATE], 0
    mov     qword [rbx + N_DRV], 0
    xor     eax, eax
    pop     rbx
    ret
.nf:
    mov     eax, IO_NOT_FOUND
    pop     rbx
    ret

; Enumerate PCI bus 0 via config mechanism #1 and register every function.
io_pci_scan:
    push    rbx
    push    r12
    push    r13
    xor     ebx, ebx
.dev:
    cmp     ebx, 32
    jae     .done
    xor     r12d, r12d
.fn:cmp     r12d, 8
    jae     .nd
    mov     r13d, ebx
    shl     r13d, 11
    mov     eax, r12d
    shl     eax, 8
    or      r13d, eax
    or      r13d, 0x80000000
    mov     eax, r13d
    mov     dx, PCI_CONFIG_ADDR
    out     dx, eax
    mov     dx, PCI_CONFIG_DATA
    in      eax, dx
    cmp     ax, 0xFFFF
    je      .absent
    mov     r8d, eax
    lea     eax, [r13 + 8]
    mov     dx, PCI_CONFIG_ADDR
    out     dx, eax
    mov     dx, PCI_CONFIG_DATA
    in      eax, dx
    shr     eax, 8
    mov     edx, eax                    ; class24
    movzx   edi, r8w
    mov     esi, r8d
    shr     esi, 16
    mov     ecx, ebx
    shl     ecx, 3
    or      ecx, r12d
    call    io_register_nub
    test    r12d, r12d
    jnz     .nxt
    lea     eax, [r13 + 0x0C]
    mov     dx, PCI_CONFIG_ADDR
    out     dx, eax
    mov     dx, PCI_CONFIG_DATA
    in      eax, dx
    test    eax, 0x00800000             ; header type bit 7 = multifunction
    jz      .nd
.nxt:
    inc     r12d
    jmp     .fn
.absent:
    test    r12d, r12d
    jz      .nd
    inc     r12d
    jmp     .fn
.nd:inc     ebx
    jmp     .dev
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; edi = value, esi = hex digits
io_hex:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12d, esi
.l: test    r12d, r12d
    jz      .d
    dec     r12d
    mov     ecx, r12d
    shl     ecx, 2
    mov     eax, ebx
    shr     eax, cl
    and     eax, 15
    lea     rdx, [hex_digits]
    movzx   edi, byte [rdx + rax]
    call    console_putc
    jmp     .l
.d: pop     r13
    pop     r12
    pop     rbx
    ret

; Print the registry: bus 0 loc, ids, class, bound driver, task/port.
io_dump:
    push    rbx
    push    r12
    push    r13
    xor     ebx, ebx
.l: cmp     ebx, IO_MAX_NUBS
    jae     .done
    mov     rdi, rbx
    call    io_nub_ptr
    cmp     qword [rax + N_STATE], 1
    jne     .n
    mov     r12, rax
    lea     rdi, [s_io]
    call    console_write_cstr
    mov     edi, [r12 + N_LOC]
    shr     edi, 3
    mov     esi, 2
    call    io_hex
    mov     edi, ':'
    call    console_putc
    mov     edi, [r12 + N_LOC]
    and     edi, 7
    mov     esi, 1
    call    io_hex
    mov     edi, ' '
    call    console_putc
    mov     edi, [r12 + N_VENDOR]
    mov     esi, 4
    call    io_hex
    mov     edi, ':'
    call    console_putc
    mov     edi, [r12 + N_DEVICE]
    mov     esi, 4
    call    io_hex
    lea     rdi, [s_class]
    call    console_write_cstr
    mov     edi, [r12 + N_CLASS]
    mov     esi, 6
    call    io_hex
    lea     rdi, [s_arrow]
    call    console_write_cstr
    mov     rcx, [r12 + N_DRV]
    test    rcx, rcx
    jz      .unb
    dec     rcx
    imul    rcx, rcx, PERS_SZ
    lea     rdx, [g_io_pers]
    mov     rdi, [rdx + rcx + P_NAME]
    call    console_write_cstr
    lea     rdi, [s_task]
    call    console_write_cstr
    mov     rdi, [r12 + N_TASK]
    call    console_write_dec
    lea     rdi, [s_port]
    call    console_write_cstr
    mov     rdi, [r12 + N_PORT]
    call    console_write_dec
    mov     edi, ')'
    call    console_putc
    jmp     .nl
.unb:
    lea     rdi, [s_unbound]
    call    console_write_cstr
.nl:mov     edi, 10
    call    console_putc
.n: inc     ebx
    jmp     .l
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Register the built-in personalities (QEMU-visible hardware classes).
io_load_builtin:
    push    rbx
    lea     rbx, [builtin_tab]
.l: mov     rdi, [rbx]
    test    rdi, rdi
    jz      .d
    call    io_register_personality
    add     rbx, 8
    jmp     .l
.d: pop     rbx
    ret

io_hook_ok:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; Self-test (synthetic devices; no hardware access)
; ----------------------------------------------------------------------------
; hooks used by the test personalities
t_start_ok:
    inc     qword [g_it_started]
    xor     eax, eax
    ret
t_start_fail:
    inc     qword [g_it_failed]
    mov     eax, 1
    ret
t_probe_veto:
    mov     eax, -1
    ret
t_power:
    mov     [g_it_pwr], rsi
    xor     eax, eax
    ret

; eax=actual edx=expected rsi=label
io_check:
    push    rsi
    cmp     eax, edx
    jne     .f
    inc     qword [g_it_pass]
    lea     rdi, [s_pass]
    call    console_write_cstr
    jmp     .n
.f: lea     rdi, [s_fail]
    call    console_write_cstr
.n: mov     rdi, [rsp]
    call    console_write_cstr
    pop     rsi
    ret

; rdi = nub idx -> rax = N_DRV
io_drv_of:
    call    io_nub_ptr
    mov     rax, [rax + N_DRV]
    ret

cmd_iokit_selftest:
    push    rbx                         ; user task
    push    rbp
    push    r12
    lea     rdi, [s_hdr]
    call    console_write_cstr
    mov     qword [g_it_pass], 0
    mov     qword [g_it_started], 0
    mov     qword [g_it_failed], 0
    call    mach_reset
    call    io_init
    lea     rdi, [tp_gen_disp]
    call    io_register_personality
    lea     rdi, [tp_bga]
    call    io_register_personality
    lea     rdi, [tp_bga_fancy]
    call    io_register_personality
    lea     rdi, [tp_bridge_veto]
    call    io_register_personality
    lea     rdi, [tp_gen_bridge]
    call    io_register_personality

    mov     edi, 0x1234                 ; nub A: VGA
    mov     esi, 0x1111
    mov     edx, 0x030000
    mov     ecx, 0x10
    call    io_register_nub
    mov     edi, 0x8086                 ; nub B: ISA bridge
    mov     esi, 0x7000
    mov     edx, 0x060100
    mov     ecx, 0x08
    call    io_register_nub
    mov     edi, 0x1AF4                 ; nub C: network (no driver yet)
    mov     esi, 0x1000
    mov     edx, 0x020000
    mov     ecx, 0x18
    call    io_register_nub
    mov     edi, 0xFFFF                 ; nub D: nothing matches
    mov     esi, 0xFFFF
    mov     edx, 0x0C0300
    mov     ecx, 0x20
    call    io_register_nub

    xor     edi, edi                    ; 1 BGA beats generic; fancy fails start
    call    io_drv_of
    mov     edx, 2
    lea     rsi, [n1]
    call    io_check
    mov     edi, 1                      ; 2 veto drops 800+2000, bridge wins
    call    io_drv_of
    mov     edx, 5
    lea     rsi, [n2]
    call    io_check
    mov     edi, 2                      ; 3 C unbound before its driver exists
    call    io_drv_of
    mov     edx, 0
    lea     rsi, [n3]
    call    io_check
    mov     edi, 3                      ; 4 D unbound
    call    io_drv_of
    mov     edx, 0
    lea     rsi, [n4]
    call    io_check
    lea     rdi, [tp_virtio]            ; late registration re-matches C
    call    io_register_personality
    mov     edi, 2                      ; 5
    call    io_drv_of
    mov     edx, 6
    lea     rsi, [n5]
    call    io_check

    call    io_dump

    mov     rdi, [g_io_ktask]           ; 6 kernel may open A
    xor     esi, esi
    call    io_service_open
    xor     edx, edx
    lea     rsi, [n6]
    call    io_check
    call    mach_task_create
    mov     ebx, eax                    ; untrusted client task
    mov     edi, ebx                    ; 7 client denied on kernel-only A
    xor     esi, esi
    call    io_service_open
    mov     edx, IO_DENIED
    lea     rsi, [n7]
    call    io_check
    mov     edi, ebx                    ; 8 client may open public C
    mov     esi, 2
    call    io_service_open
    mov     [g_it_uname], rdx
    xor     edx, edx
    lea     rsi, [n8]
    call    io_check

    mov     qword [g_it_msg], 7         ; 9 client -> driver port, intact
    mov     qword [g_it_msg + 8], 8
    mov     qword [g_it_msg + 16], 9
    mov     edi, ebx
    mov     rsi, [g_it_uname]
    lea     rdx, [g_it_msg]
    call    mach_msg_send
    mov     r12d, eax
    mov     edi, 2
    call    io_nub_ptr
    mov     rdi, [rax + N_TASK]
    mov     rsi, [rax + N_PORT]
    lea     rdx, [g_it_out]
    call    mach_msg_recv
    or      r12d, eax
    mov     rcx, [g_it_out]
    xor     rcx, 7
    mov     rdx, [g_it_out + 8]
    xor     rdx, 8
    or      rcx, rdx
    mov     rdx, [g_it_out + 16]
    xor     rdx, 9
    or      rcx, rdx
    setnz   al
    movzx   eax, al
    or      eax, r12d
    xor     edx, edx
    lea     rsi, [n9]
    call    io_check

    xor     edi, edi                    ; 10 power hook runs
    mov     esi, 3
    call    io_set_power
    xor     edx, edx
    lea     rsi, [n10]
    call    io_check
    xor     edi, edi                    ; 11 state recorded
    call    io_nub_ptr
    mov     eax, [rax + N_PWR]
    mov     edx, 3
    lea     rsi, [n11]
    call    io_check
    mov     edi, 1                      ; 12 driver without power hook
    mov     esi, 3
    call    io_set_power
    mov     edx, IO_UNSUPPORTED
    lea     rsi, [n12]
    call    io_check

    mov     edi, 2                      ; 13 unplug C: client send -> dead
    call    io_terminate
    mov     edi, ebx
    mov     rsi, [g_it_uname]
    lea     rdx, [g_it_msg]
    call    mach_msg_send
    mov     edx, 3
    lea     rsi, [n13]
    call    io_check
    mov     edi, ebx                    ; 14 cannot reopen removed device
    mov     esi, 2
    call    io_service_open
    mov     edx, IO_NOT_FOUND
    lea     rsi, [n14]
    call    io_check

    lea     rdi, [s_res]
    call    console_write_cstr
    mov     rdi, [g_it_pass]
    call    console_write_dec
    lea     rdi, [s_of]
    call    console_write_cstr
    call    mach_reset
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
section .rodata
hex_digits: db "0123456789ABCDEF"
s_io:      db "[io] ", 0
s_class:   db " class ", 0
s_arrow:   db " -> ", 0
s_task:    db " (task ", 0
s_port:    db ", port ", 0
s_unbound: db "(unbound)", 0
s_hdr:  db "[iokit] registry/matching/driver-port self-test (synthetic devices)...", 10, 0
s_pass: db "  [PASS] ", 0
s_fail: db "  [FAIL] ", 0
s_res:  db "[iokit] RESULT: ", 0
s_of:   db "/14 PASSED", 10, 0
n1:  db "specific match + start-failure fallback (BGAFancy fails -> BGADisplay)", 10, 0
n2:  db "probe veto removes best candidate (BridgeVeto -> GenericBridge)", 10, 0
n3:  db "device with no matching driver stays unbound", 10, 0
n4:  db "unmatched device stays unbound", 10, 0
n5:  db "late driver registration re-matches unbound device", 10, 0
n6:  db "kernel task may open kernel-only service", 10, 0
n7:  db "untrusted task denied on kernel-only service (default deny)", 10, 0
n8:  db "untrusted task may open PUBLIC service", 10, 0
n9:  db "client message reaches driver-private port intact", 10, 0
n10: db "power hook invoked", 10, 0
n11: db "power state recorded in registry", 10, 0
n12: db "driver without power hook -> UNSUPPORTED", 10, 0
n13: db "hot-unplug: client's send right becomes DEAD_NAME", 10, 0
n14: db "removed device cannot be reopened", 10, 0

; personality: name, vendor, device, class, mask, base, flags, probe, start, power
%macro PERS 10
    dq %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, 0, 0
%endmacro

nm_gd:  db "GenericDisplay", 0
nm_bga: db "BGADisplay", 0
nm_bgf: db "BGAFancy", 0
nm_bv:  db "BridgeVeto", 0
nm_gb:  db "GenericBridge", 0
nm_vn:  db "VirtioNet", 0
nm_host:db "HostBridge", 0
nm_sto: db "StorageClass", 0
nm_net: db "NetClass", 0

align 8
tp_gen_disp:     PERS nm_gd,  0, 0, 0x030000, 0xFF0000, 100, 0, 0, t_start_ok, 0
tp_bga:          PERS nm_bga, 0x1234, 0x1111, 0, 0, 500, 0, 0, t_start_ok, t_power
tp_bga_fancy:    PERS nm_bgf, 0x1234, 0x1111, 0, 0, 900, 0, 0, t_start_fail, 0
tp_bridge_veto:  PERS nm_bv,  0x8086, 0x7000, 0, 0, 800, 0, t_probe_veto, t_start_ok, 0
tp_gen_bridge:   PERS nm_gb,  0, 0, 0x060000, 0xFF0000, 50, 0, 0, t_start_ok, 0
tp_virtio:       PERS nm_vn,  0x1AF4, 0x1000, 0, 0, 500, IO_PUBLIC, 0, t_start_ok, 0

; built-ins for real hardware (`lsio`)
bp_bga:   PERS nm_bga, 0x1234, 0x1111, 0, 0, 500, 0, 0, io_hook_ok, 0
bp_disp:  PERS nm_gd,  0, 0, 0x030000, 0xFF0000, 100, 0, 0, io_hook_ok, 0
bp_host:  PERS nm_host,0, 0, 0x060000, 0xFF0000, 50, 0, 0, io_hook_ok, 0
bp_sto:   PERS nm_sto, 0, 0, 0x010000, 0xFF0000, 50, 0, 0, io_hook_ok, 0
bp_net:   PERS nm_net, 0, 0, 0x020000, 0xFF0000, 50, IO_PUBLIC, 0, io_hook_ok, 0
builtin_tab: dq bp_bga, bp_disp, bp_host, bp_sto, bp_net, 0

section .bss
align 64
g_io_state:
g_io_npers:  resq 1
g_io_nubs:   resb IO_MAX_NUBS * NUB_SZ
g_io_pers:   resb IO_MAX_PERS * PERS_SZ
g_io_scores: resq IO_MAX_PERS
g_io_state_end:
g_io_ktask:  resq 1
g_it_pass:    resq 1
g_it_started: resq 1
g_it_failed:  resq 1
g_it_pwr:     resq 1
g_it_uname:   resq 1
g_it_msg:     resq 3
g_it_out:     resq 3
