# Runtime Display-Mode Change — Phases & Verification

Branch: feature/runtime-display-mode

## Design choice (minimal / fixed-pitch)

Pitch and VIRT_WIDTH stay 1024 (stride = 4096). Only the visible XRES/YRES
change. This preserves:

- every existing FB_STRIDE row calculation
- the 736-page sandbox framebuffer mapping
- the ABI size/stride fields published to Ring-3 apps

Smaller modes simply show the top-left w×h of the 1024×768 buffer.
Full variable-pitch (changing VIRT_WIDTH and rebuilding sandbox page tables)
is deferred; it would require coordinated edits to sandbox.asm and many
draw sites and is higher risk.

## Phase 1 — Hardware path + command (COMPLETE)

- `fb_set_res(w,h)` implements the SPEC hardware sequence
- Console command `mode 640|800|1024`
- Verification: assembles, links, boots under QEMU -vga std to shell prompt

## Phase 2 — SPEC state model (COMPLETE)

- `g_fb_w`, `g_fb_h`, `g_fb_prev_w`, `g_fb_prev_h`
- `g_draw_lock` quiesce flag
- Same-mode no-op
- Hardware-failure rollback restores previous XRES/YRES (R7)

## Phase 3 — Documentation & gates (COMPLETE)

- PROVENANCE.md (public docs only)
- PHASES.md (this file)
- Build + boot verification passed

## Remaining against full SPEC (explicit)

- R2 full variable pitch / derived values (clip, row tables)
- R3 driver routine / color-depth table swap (only 32 bpp used)
- R5 live-app invalidate + repaint while apps keep running
- R6 app-launch preferred-mode hint
- HUD/console still assume 1024×768 coordinates at smaller modes

## Verification log

| Gate                         | Result |
|------------------------------|--------|
| nasm + ld + objcopy          | PASS   |
| QEMU boot -vga std           | PASS (LFB 0xFD000000, shell) |
| Interactive visual crop      | Pending human VNC check |
