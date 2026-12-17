; ============================================================================
; src/mach.asm — Mach-style task / port-right / message-queue core (Stage 2)
; Zero-App Ephemeral OS — Pure x86-64 NASM
;
; Model (XNU-inspired, minimal; names and semantics follow the public Mach
; port model, not any copied code):
;   - A port is a kernel-held bounded message queue with exactly one receiver.
;   - Tasks hold *rights* to ports in a per-task name space (names 1..32).
;       RECV      (1)  receive from the port; at most one holder
;       SEND      (2)  send to the port; may be copied to other tasks
;       SEND_ONCE (4)  send exactly one message, then the right vanishes
;   - No ambient authority: every send/receive is checked against the
;     caller's name-space entry. No right => no operation.
;   - Destroying the receive right kills the port: queue flushed, later
;     sends return DEAD_NAME (send rights elsewhere are not enumerated;
;     they are detected lazily on use).
;
; Kernel-internal API (SysV registers; all return error in eax, 0 = OK):
;   mach_task_create()                          -> eax = task id, -1 on full
;   mach_port_allocate(rdi=task)                -> eax = name, 0 on failure
;   mach_port_insert_right(rdi=src, rsi=name, rdx=dst_task, rcx=SEND|SEND_ONCE)
;                                               -> eax = err, edx = dst name
;   mach_msg_send(rdi=task, rsi=name, rdx=&msg[3 qwords])
;   mach_msg_recv(rdi=task, rsi=name, rdx=&out[3 qwords])
;   mach_port_destroy(rdi=task, rsi=name)
;
; TCB: ~250 instructions, static tables, no allocation, no pointers handed
; to user mode. Not yet exposed as a trap; see README "Stage 2 roadmap".
; ============================================================================

bits 64
default rel

%include "constants.inc"

%define MACH_MAX_TASKS      32
%define MACH_MAX_PORTS      128
%define MACH_NAMES          32
%define MACH_QLEN           8

%define RIGHT_RECV          1
%define RIGHT_SEND          2
%define RIGHT_SONCE         4

%define MACH_OK             0
%define MACH_INVALID_NAME   1
%define MACH_INVALID_RIGHT  2
%define MACH_DEAD_NAME      3
%define MACH_QUEUE_FULL     4
%define MACH_EMPTY          5
%define MACH_NO_SPACE       6
%define MACH_BAD_ADDR       7
%define MACH_BAD_OP         8
%define MACH_NO_TASK        9

%define MOP_ALLOC           1
%define MOP_SEND            2
%define MOP_RECV            3
%define MOP_DESTROY         4

; Port record (256 B): +0 state(0 free,1 alive,2 dead) +8 receiver
;   +16 qhead +24 qcount +32 queue[8][24]
; Name entry (16 B): +0 port index+1 (0 = empty) +8 rights

extern console_write_cstr
extern console_write_dec
extern g_sandbox_active

global mach_reset
global mach_task_create
global mach_task_destroy
global mach_port_allocate
global mach_port_insert_right
global mach_msg_send
global mach_msg_recv
global mach_port_destroy
global cmd_mach_selftest
global isr_mach_trap
global mach_user_setup
global mach_user_verify

section .text

mach_reset:
    push    rdi
    lea     rdi, [g_mach_state]
    mov     ecx, g_mach_state_end - g_mach_state
    shr     ecx, 3
    xor     eax, eax
    rep     stosq
    pop     rdi
    ret

mach_task_create:
    lea     rdx, [g_task_active]
    xor     ecx, ecx
.l: cmp     ecx, MACH_MAX_TASKS
    jae     .full
    cmp     byte [rdx + rcx], 0
    je      .got
    inc     ecx
    jmp     .l
.got:
    mov     byte [rdx + rcx], 1
    mov     eax, ecx
    ret
.full:
    mov     eax, -1
    ret

; Kill a task: every port it receives on goes dead (clients get DEAD_NAME),
; its name space is wiped, the slot is reusable. Dead port slots are NOT
; recycled (stale send rights elsewhere would alias a reused port) — a
; generation count per port is the planned fix.
mach_task_destroy:
    cmp     rdi, MACH_MAX_TASKS
    jae     .r
    lea     rdx, [g_task_active]
    cmp     byte [rdx + rdi], 0
    je      .r
    mov     byte [rdx + rdi], 0
    mov     r8, rdi
    shl     r8, 9
    lea     r11, [g_names]
    add     r8, r11
    xor     ecx, ecx
.l: cmp     ecx, MACH_NAMES
    jae     .r
    mov     rax, rcx
    shl     rax, 4
    add     rax, r8
    mov     rdx, [rax]
    test    rdx, rdx
    jz      .nx
    test    qword [rax + 8], RIGHT_RECV
    jz      .clr
    dec     rdx
    shl     rdx, 8
    lea     r11, [g_ports]
    add     rdx, r11
    mov     qword [rdx], 2
    mov     qword [rdx + 16], 0
    mov     qword [rdx + 24], 0
.clr:
    mov     qword [rax], 0
    mov     qword [rax + 8], 0
.nx:inc     ecx
    jmp     .l
.r: ret

; rdi=task rsi=name -> rax=entry ptr or 0 (clobbers rdx)
mach_lookup:
    cmp     rdi, MACH_MAX_TASKS
    jae     .bad
    lea     rdx, [g_task_active]
    cmp     byte [rdx + rdi], 0
    je      .bad
    lea     rax, [rsi - 1]
    cmp     rax, MACH_NAMES
    jae     .bad                        ; name 0 wraps to huge -> rejected
    shl     rax, 4
    mov     rdx, rdi
    shl     rdx, 9
    add     rax, rdx
    lea     rdx, [g_names]
    add     rax, rdx
    cmp     qword [rax], 0
    je      .bad
    ret
.bad:
    xor     eax, eax
    ret

; rax=entry -> rdx=port ptr (clobbers r11; rax preserved)
mach_port_of:
    mov     rdx, [rax]
    dec     rdx
    shl     rdx, 8
    lea     r11, [g_ports]
    add     rdx, r11
    ret

mach_port_allocate:
    cmp     rdi, MACH_MAX_TASKS
    jae     .fail
    lea     rdx, [g_task_active]
    cmp     byte [rdx + rdi], 0
    je      .fail
    mov     r8, rdi
    shl     r8, 9
    lea     r11, [g_names]
    add     r8, r11
    xor     ecx, ecx
.n: cmp     rcx, MACH_NAMES
    jae     .fail
    mov     rax, rcx
    shl     rax, 4
    cmp     qword [r8 + rax], 0
    je      .gotn
    inc     rcx
    jmp     .n
.gotn:
    lea     r9, [r8 + rax]
    lea     rsi, [rcx + 1]
    lea     r10, [g_ports]
    xor     ecx, ecx
.p: cmp     rcx, MACH_MAX_PORTS
    jae     .fail
    mov     rax, rcx
    shl     rax, 8
    add     rax, r10
    cmp     qword [rax], 0
    je      .gotp
    inc     rcx
    jmp     .p
.gotp:
    mov     qword [rax], 1
    mov     [rax + 8], rdi
    mov     qword [rax + 16], 0
    mov     qword [rax + 24], 0
    lea     rdx, [rcx + 1]
    mov     [r9], rdx
    mov     qword [r9 + 8], RIGHT_RECV
    mov     rax, rsi
    ret
.fail:
    xor     eax, eax
    ret

mach_port_insert_right:
    push    rbx
    push    r12
    mov     r12, rdx                    ; dst task
    mov     rbx, rcx                    ; right requested
    call    mach_lookup
    test    rax, rax
    jz      .inval
    mov     r8, [rax + 8]               ; rights held by src
    call    mach_port_of
    cmp     qword [rdx], 1
    jne     .dead
    cmp     rbx, RIGHT_SEND
    je      .chk_send
    cmp     rbx, RIGHT_SONCE
    jne     .badr
    test    r8, RIGHT_RECV              ; send-once may only be made by receiver
    jz      .badr
    jmp     .src_ok
.chk_send:
    test    r8, (RIGHT_RECV | RIGHT_SEND)
    jz      .badr
.src_ok:
    cmp     r12, MACH_MAX_TASKS
    jae     .inval
    lea     r11, [g_task_active]
    cmp     byte [r11 + r12], 0
    je      .inval
    mov     r9, [rax]                   ; port idx+1
    mov     r10, r12
    shl     r10, 9
    lea     r11, [g_names]
    add     r10, r11                    ; dst table
    xor     r8d, r8d                    ; first free entry
    xor     ecx, ecx
.s: cmp     rcx, MACH_NAMES
    jae     .scan_done
    mov     rax, rcx
    shl     rax, 4
    add     rax, r10
    mov     rdx, [rax]
    cmp     rdx, r9
    je      .found
    test    rdx, rdx
    jnz     .nx
    test    r8, r8
    jnz     .nx
    mov     r8, rax
    lea     rdi, [rcx + 1]
.nx:inc     rcx
    jmp     .s
.found:
    or      [rax + 8], rbx
    lea     rdx, [rcx + 1]
    xor     eax, eax
    jmp     .out
.scan_done:
    test    r8, r8
    jz      .nospace
    mov     [r8], r9
    mov     [r8 + 8], rbx
    mov     rdx, rdi
    xor     eax, eax
    jmp     .out
.inval:   mov eax, MACH_INVALID_NAME
          jmp .err
.badr:    mov eax, MACH_INVALID_RIGHT
          jmp .err
.dead:    mov eax, MACH_DEAD_NAME
          jmp .err
.nospace: mov eax, MACH_NO_SPACE
.err:     xor edx, edx
.out:
    pop     r12
    pop     rbx
    ret

mach_msg_send:
    mov     r8, rdx
    call    mach_lookup
    test    rax, rax
    jz      .inval
    mov     r9, [rax + 8]
    test    r9, (RIGHT_SEND | RIGHT_SONCE)
    jz      .badr
    mov     r10, rax                    ; entry
    call    mach_port_of
    cmp     qword [rdx], 1
    jne     .dead
    mov     rcx, [rdx + 24]
    cmp     rcx, MACH_QLEN
    jae     .full
    add     rcx, [rdx + 16]
    and     rcx, (MACH_QLEN - 1)
    lea     rcx, [rcx + rcx*2]
    lea     rcx, [rdx + rcx*8 + 32]
    mov     rax, [r8]
    mov     [rcx], rax
    mov     rax, [r8 + 8]
    mov     [rcx + 8], rax
    mov     rax, [r8 + 16]
    mov     [rcx + 16], rax
    inc     qword [rdx + 24]
    test    r9, RIGHT_SEND
    jnz     .keep
    mov     qword [r10], 0              ; send-once consumed
    mov     qword [r10 + 8], 0
    jmp     .ok
.keep:
    and     qword [r10 + 8], ~RIGHT_SONCE
.ok:
    xor     eax, eax
    ret
.inval: mov eax, MACH_INVALID_NAME
        ret
.badr:  mov eax, MACH_INVALID_RIGHT
        ret
.dead:  mov eax, MACH_DEAD_NAME
        ret
.full:  mov eax, MACH_QUEUE_FULL
        ret

mach_msg_recv:
    mov     r8, rdx
    call    mach_lookup
    test    rax, rax
    jz      .inval
    test    qword [rax + 8], RIGHT_RECV
    jz      .badr
    call    mach_port_of
    cmp     qword [rdx + 24], 0
    je      .empty
    mov     rcx, [rdx + 16]
    lea     rcx, [rcx + rcx*2]
    lea     rcx, [rdx + rcx*8 + 32]
    mov     rax, [rcx]
    mov     [r8], rax
    mov     rax, [rcx + 8]
    mov     [r8 + 8], rax
    mov     rax, [rcx + 16]
    mov     [r8 + 16], rax
    mov     rcx, [rdx + 16]
    inc     rcx
    and     rcx, (MACH_QLEN - 1)
    mov     [rdx + 16], rcx
    dec     qword [rdx + 24]
    xor     eax, eax
    ret
.inval: mov eax, MACH_INVALID_NAME
        ret
.badr:  mov eax, MACH_INVALID_RIGHT
        ret
.empty: mov eax, MACH_EMPTY
        ret

mach_port_destroy:
    call    mach_lookup
    test    rax, rax
    jz      .inval
    test    qword [rax + 8], RIGHT_RECV
    jz      .clr
    mov     r8, rax
    call    mach_port_of
    mov     qword [rdx], 2              ; dead
    mov     qword [rdx + 16], 0
    mov     qword [rdx + 24], 0
    mov     rax, r8
.clr:
    mov     qword [rax], 0
    mov     qword [rax + 8], 0
    xor     eax, eax
    ret
.inval:
    mov     eax, MACH_INVALID_NAME
    ret


; ============================================================================
; Ring-3 trap: int 0x81
;   rax = op (1 ALLOC, 2 SEND, 3 RECV, 4 DESTROY)
;   rdi = port name      rsi = user pointer to 3-qword message (SEND/RECV)
;   returns rax = error (0 OK), rdx = new name (ALLOC); all other regs kept.
; Authority: the caller acts only as g_mach_user_task, only inside an active
; sandbox run. Pointers must lie wholly inside the user scratch or stack
; region (both mapped RW for the run), so the kernel copy cannot fault and
; cannot touch kernel memory. Messages bounce through a kernel buffer.
; ============================================================================
isr_mach_trap:
    push    rcx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    push    rbx
    cld
    cmp     dword [g_sandbox_active], 0
    je      .notask
    cmp     qword [g_mach_user_valid], 0
    je      .notask
    cmp     rax, MOP_ALLOC
    je      .alloc
    cmp     rax, MOP_SEND
    je      .send
    cmp     rax, MOP_RECV
    je      .recv
    cmp     rax, MOP_DESTROY
    je      .destroy
    mov     eax, MACH_BAD_OP
    jmp     .err
.notask:
    mov     eax, MACH_NO_TASK
    jmp     .err

.alloc:
    mov     rdi, [g_mach_user_task]
    call    mach_port_allocate
    test    rax, rax
    jz      .nospace
    mov     rdx, rax
    xor     eax, eax
    jmp     .done
.nospace:
    mov     eax, MACH_NO_SPACE
    jmp     .err

.send:
    mov     rbx, rsi
    call    mach_uptr_ok                ; rbx = ptr -> eax
    test    eax, eax
    jnz     .err
    mov     rax, [rbx]
    mov     [g_mach_ubuf], rax
    mov     rax, [rbx + 8]
    mov     [g_mach_ubuf + 8], rax
    mov     rax, [rbx + 16]
    mov     [g_mach_ubuf + 16], rax
    mov     rsi, rdi
    mov     rdi, [g_mach_user_task]
    lea     rdx, [g_mach_ubuf]
    call    mach_msg_send
    jmp     .err                        ; eax = result (0 ok), edx cleared there

.recv:
    mov     rbx, rsi
    call    mach_uptr_ok
    test    eax, eax
    jnz     .err
    mov     rsi, rdi
    mov     rdi, [g_mach_user_task]
    lea     rdx, [g_mach_ubuf]
    call    mach_msg_recv
    test    eax, eax
    jnz     .err
    mov     rax, [g_mach_ubuf]
    mov     [rbx], rax
    mov     rax, [g_mach_ubuf + 8]
    mov     [rbx + 8], rax
    mov     rax, [g_mach_ubuf + 16]
    mov     [rbx + 16], rax
    xor     eax, eax
    jmp     .err

.destroy:
    mov     rsi, rdi
    mov     rdi, [g_mach_user_task]
    call    mach_port_destroy
.err:
    xor     edx, edx
.done:
    pop     rbx
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rcx
    iretq

; rbx = user ptr -> eax = 0 if [ptr, ptr+24) is inside user scratch or stack
mach_uptr_ok:
    mov     rax, rbx
    sub     rax, USER_DATA_VA
    cmp     rax, USER_DATA_PAGES * 4096 - 24
    jbe     .ok
    mov     rax, rbx
    sub     rax, USER_STACK_VA
    cmp     rax, USER_STACK_PAGES * 4096 - 24
    jbe     .ok
    mov     eax, MACH_BAD_ADDR
    ret
.ok:
    xor     eax, eax
    ret

; Kernel side of the Ring-3 test: tasks K (service) and U (sandbox).
; U's name 1 = send right to K's service port (bootstrap-port convention).
mach_user_setup:
    call    mach_reset
    call    mach_task_create
    mov     [g_mach_ktask], rax
    call    mach_task_create
    mov     [g_mach_utask_tmp], rax
    mov     [g_mach_user_task], rax
    mov     rdi, [g_mach_ktask]
    call    mach_port_allocate
    mov     [g_mach_svc], rax
    mov     rdi, [g_mach_ktask]
    mov     rsi, rax
    mov     rdx, [g_mach_user_task]
    mov     ecx, RIGHT_SEND
    call    mach_port_insert_right
    mov     eax, edx                    ; U's bootstrap name (expected 1)
    mov     qword [g_mach_user_valid], 1
    ret

; eax = 0 iff K got message #1 = {0xCAFE,0xF00D,0x0B1D}, a 2nd message, then empty.
mach_user_verify:
    mov     qword [g_mach_user_valid], 0
    mov     rdi, [g_mach_ktask]
    mov     rsi, [g_mach_svc]
    lea     rdx, [g_mach_ubuf]
    call    mach_msg_recv
    test    eax, eax
    jnz     .bad
    mov     rcx, [g_mach_ubuf]
    xor     rcx, 0xCAFE
    mov     rdx, [g_mach_ubuf + 8]
    xor     rdx, 0xF00D
    or      rcx, rdx
    mov     rdx, [g_mach_ubuf + 16]
    xor     rdx, 0x0B1D
    or      rcx, rdx
    jnz     .bad
    mov     rdi, [g_mach_ktask]
    mov     rsi, [g_mach_svc]
    lea     rdx, [g_mach_ubuf]
    call    mach_msg_recv               ; boundary-pointer message
    test    eax, eax
    jnz     .bad
    mov     rdi, [g_mach_ktask]
    mov     rsi, [g_mach_svc]
    lea     rdx, [g_mach_ubuf]
    call    mach_msg_recv
    cmp     eax, MACH_EMPTY
    jne     .bad
    xor     eax, eax
    ret
.bad:
    mov     eax, 1
    ret

; ----------------------------------------------------------------------------
; Self-test: exercises rights enforcement, queueing, send-once, dead names.
; ----------------------------------------------------------------------------
%define MT_TOTAL 12

; eax=actual edx=expected rsi=label
mt_check:
    push    rsi
    cmp     eax, edx
    jne     .f
    inc     qword [g_mt_pass]
    lea     rdi, [msg_mt_pass]
    call    console_write_cstr
    jmp     .n
.f: lea     rdi, [msg_mt_fail]
    call    console_write_cstr
.n: mov     rdi, [rsp]
    call    console_write_cstr
    pop     rsi
    ret

cmd_mach_selftest:
    push    rbx                         ; server
    push    rbp                         ; client
    push    r12                         ; guest
    lea     rdi, [msg_mt_hdr]
    call    console_write_cstr
    mov     qword [g_mt_pass], 0
    call    mach_reset
    call    mach_task_create
    mov     ebx, eax
    call    mach_task_create
    mov     ebp, eax
    call    mach_task_create
    mov     r12d, eax

    mov     edi, ebx                    ; 1 allocate
    call    mach_port_allocate
    mov     [g_mt_sname], rax
    mov     edx, 1
    lea     rsi, [nm_1]
    call    mt_check

    mov     edi, ebx                    ; 2 copy SEND to client
    mov     rsi, [g_mt_sname]
    mov     edx, ebp
    mov     ecx, RIGHT_SEND
    call    mach_port_insert_right
    mov     [g_mt_cname], rdx
    xor     edx, edx
    lea     rsi, [nm_2]
    call    mt_check

    mov     qword [g_mt_msg], 0x11      ; 3 client sends
    mov     qword [g_mt_msg + 8], 0x22
    mov     qword [g_mt_msg + 16], 0x33
    mov     edi, ebp
    mov     rsi, [g_mt_cname]
    lea     rdx, [g_mt_msg]
    call    mach_msg_send
    xor     edx, edx
    lea     rsi, [nm_3]
    call    mt_check

    mov     edi, ebx                    ; 4 server receives, payload intact
    mov     rsi, [g_mt_sname]
    lea     rdx, [g_mt_out]
    call    mach_msg_recv
    test    eax, eax
    jnz     .t4
    mov     rcx, [g_mt_out]
    xor     rcx, 0x11
    mov     rdx, [g_mt_out + 8]
    xor     rdx, 0x22
    or      rcx, rdx
    mov     rdx, [g_mt_out + 16]
    xor     rdx, 0x33
    or      rcx, rdx
    setnz   al
    movzx   eax, al
.t4:xor     edx, edx
    lea     rsi, [nm_4]
    call    mt_check

    mov     edi, ebp                    ; 5 client has no RECV right
    mov     rsi, [g_mt_cname]
    lea     rdx, [g_mt_out]
    call    mach_msg_recv
    mov     edx, MACH_INVALID_RIGHT
    lea     rsi, [nm_5]
    call    mt_check

    mov     edi, ebp                    ; 6 client cannot mint send-once
    mov     rsi, [g_mt_cname]
    mov     edx, r12d
    mov     ecx, RIGHT_SONCE
    call    mach_port_insert_right
    mov     edx, MACH_INVALID_RIGHT
    lea     rsi, [nm_6]
    call    mt_check

    mov     edi, ebx                    ; 7 server mints send-once for guest
    mov     rsi, [g_mt_sname]
    mov     edx, r12d
    mov     ecx, RIGHT_SONCE
    call    mach_port_insert_right
    mov     [g_mt_gname], rdx
    mov     edi, r12d
    mov     rsi, [g_mt_gname]
    lea     rdx, [g_mt_msg]
    call    mach_msg_send
    xor     edx, edx
    lea     rsi, [nm_7a]
    call    mt_check

    mov     edi, r12d                   ; 8 second send: right consumed
    mov     rsi, [g_mt_gname]
    lea     rdx, [g_mt_msg]
    call    mach_msg_send
    mov     edx, MACH_INVALID_NAME
    lea     rsi, [nm_7b]
    call    mt_check

    mov     qword [g_mt_cnt], 0         ; 9 fill queue (1 already queued)
.fill:
    mov     edi, ebp
    mov     rsi, [g_mt_cname]
    lea     rdx, [g_mt_msg]
    call    mach_msg_send
    test    eax, eax
    jnz     .filled
    inc     qword [g_mt_cnt]
    jmp     .fill
.filled:
    mov     edx, MACH_QUEUE_FULL
    lea     rsi, [nm_8a]
    call    mt_check
    mov     eax, [g_mt_cnt]
    mov     edx, MACH_QLEN - 1
    lea     rsi, [nm_8b]
    call    mt_check

    mov     edi, ebx                    ; 10 destroy receive right
    mov     rsi, [g_mt_sname]
    call    mach_port_destroy
    xor     edx, edx
    lea     rsi, [nm_9a]
    call    mt_check

    mov     edi, ebp                    ; 11 send to dead port
    mov     rsi, [g_mt_cname]
    lea     rdx, [g_mt_msg]
    call    mach_msg_send
    mov     edx, MACH_DEAD_NAME
    lea     rsi, [nm_9b]
    call    mt_check

    lea     rdi, [msg_mt_res]
    call    console_write_cstr
    mov     rdi, [g_mt_pass]
    call    console_write_dec
    lea     rdi, [msg_mt_of]
    call    console_write_cstr
    call    mach_reset
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
msg_mt_hdr:  db "[mach] task/port-right/IPC self-test (kernel-internal)...", 10, 0
msg_mt_pass: db "  [PASS] ", 0
msg_mt_fail: db "  [FAIL] ", 0
msg_mt_res:  db "[mach] RESULT: ", 0
msg_mt_of:   db "/12 PASSED", 10, 0
nm_1:  db "allocate port -> receive right, name 1", 10, 0
nm_2:  db "copy send right server->client", 10, 0
nm_3:  db "client send via send right", 10, 0
nm_4:  db "server receive, payload intact", 10, 0
nm_5:  db "client receive denied (no RECV right)", 10, 0
nm_6:  db "client cannot mint send-once (no RECV)", 10, 0
nm_7a: db "guest send via send-once right", 10, 0
nm_7b: db "send-once right consumed (2nd send = INVALID_NAME)", 10, 0
nm_8a: db "bounded queue returns QUEUE_FULL", 10, 0
nm_8b: db "queue accepted exactly 7 more (cap 8)", 10, 0
nm_9a: db "destroy receive right", 10, 0
nm_9b: db "send to dead port = DEAD_NAME", 10, 0

section .bss
align 64
g_mach_state:
g_task_active: resb MACH_MAX_TASKS
g_names:       resb MACH_MAX_TASKS * MACH_NAMES * 16
g_ports:       resb MACH_MAX_PORTS * 256
g_mach_state_end:
g_mt_pass:  resq 1
g_mt_cnt:   resq 1
g_mt_sname: resq 1
g_mt_cname: resq 1
g_mt_gname: resq 1
g_mt_msg:   resq 3
g_mt_out:   resq 3
g_mach_user_valid: resq 1
g_mach_user_task:  resq 1
g_mach_utask_tmp:  resq 1
g_mach_ktask:      resq 1
g_mach_svc:        resq 1
g_mach_ubuf:       resq 3
