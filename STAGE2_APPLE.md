# Stage 2 — Apple-side roadmap for Zero-App OS

Goal: give Zero-App OS an XNU-style core (Mach tasks/ports) and a path to Intel Mac (UEFI) and Apple Silicon / iOS-class (AArch64) hardware.
Sources used: public Intel SDM, Apple's open-source XNU and public IOKit docs (concepts only, no code copied), Asahi/m1n1 public notes. No copyrighted book text was used.

## ADR
- Model: separation-minded hybrid. Mach-style port-right IPC is the only authority mechanism; sandbox ABI stays at 5 primitives until the trap is added.
- Done (Stage 2a): `src/mach.asm` — 8 tasks, 64 ports, 32 names/task, 8-deep bounded queues, rights RECV/SEND/SEND_ONCE, dead-name on receiver destroy. Shell command `mach` = 12 checks. All 12 pass when run natively against a Linux NASM harness; the full kernel ELF builds (113 KB). NOT yet booted in QEMU (not installed in the build sandbox).
- TCB added: ~250 instructions, static tables, no allocation, no user pointers.

## Assumptions / attack surface
- Kernel-internal only: no trap exposes it, so no user-reachable surface yet. The trap is where validation bugs will appear.
- Send rights are not enumerated on destroy (lazy dead-name). Port slots are not reused after death (64 total) — a DoS limit to fix with refcounts.
- No right-transfer inside messages yet (Mach's core feature); messages are 3 raw qwords.

## Roadmap
2b. `int 0x81` Mach trap: (op, name, msg ptr) with copy-in/out from the ABI page only; selftest from Ring 3.
2c. IOKit-style matching: driver personalities (class + property match + probe score) over the existing PCI/PS2/VBE drivers; each driver owns a receive right.
3.  Intel Mac: replace Multiboot entry with a UEFI app (GOP framebuffer, memory map, ACPI RSDP, ExitBootServices), keep the long-mode core. Needs T2 Secure Boot off; Apple EFI quirks (GOP-only video, no legacy PS/2/VGA/COM) mean serial/PS2/BGA drivers need USB-HID and GOP replacements.
4.  AArch64 (Apple Silicon / checkm8-class iOS devices): new kernel; NASM cannot target ARM, so this needs GNU as (or another ARM assembler). AVX2 inference becomes NEON/(AMX is undocumented, avoid). Boot via m1n1. Stock iPhones cannot run it (locked boot chain).

## Self-critique
Mach layer is small but unverified; invariants worth proving first: (1) at most one RECV holder per port, (2) no operation without a matching right, (3) a consumed send-once cannot be reused.

## Stage 2b status (done): Ring-3 Mach trap
- `int 0x81` (IDT vector 0x81, DPL=3) -> `isr_mach_trap` in `src/mach.asm`. ops: 1 ALLOC, 2 SEND, 3 RECV, 4 DESTROY. rax=err, rdx=new name.
- Sandbox is task U; kernel service is task K. U's name 1 = bootstrap send right to K's port.
- User pointers must lie wholly in user scratch (0x10100000, 1 MiB) or stack (0x10300000, 64 KiB); messages bounce through a kernel buffer.
- Shell: `mach user` assembles `demo_mach_src` with uasm, runs it in Ring 3, then K verifies payload. 11 in-sandbox checks.
- Verified natively: the uasm output of the exact program was executed against the real ISR through a fake iret frame (11/11 + payload verify; a deliberately broken expectation was detected). Not yet booted under QEMU/KVM.

## Stage 2c status (done): IOKit-style registry (`src/iokit.asm`)
- nubs (PCI bus-0 scan or synthetic) x personalities (vendor/device/masked-class + probe/start/power hooks).
- score = base + 1000/vendor + 1000/device + 100/class-byte; probe may veto/boost; start failure falls back to next best, failed attempt torn down.
- every started driver = its own Mach task owning the RECEIVE right to a private port; `io_service_open` mints a SEND right, PUBLIC personalities or kernel task only (default deny).
- late registration re-matches unbound nubs; `io_terminate` = hot-unplug (clients see DEAD_NAME); power hook per driver.
- Shell: `iokit` = 14-check self-test (verified natively 14/14), `lsio` = real PCI scan + registry dump (not yet run on QEMU/hardware).
- Known limits: PCI bus 0 only (no bridges/ECAM/MSI/BARs), dead port slots never recycled (needs generation counters), matching is single-threaded, hooks run in Ring 0 (a malicious driver IS the TCB — Ring-3 drivers over the port + DMA-via-IOMMU is the next hardening step).
