# PROVENANCE — feature/runtime-display-mode

## External documents consulted (public only)

1. Bochs VBE / Dispi interface (public documentation of the Bochs Graphics Adapter)
   - Index port 0x01CE, data port 0x01CF
   - Indexes: ID=0, XRES=1, YRES=2, BPP=3, ENABLE=4, BANK=5,
     VIRT_WIDTH=6, VIRT_HEIGHT=7, X_OFFSET=8, Y_OFFSET=9
   - ENABLE bits: 0x01=enabled, 0x40=linear framebuffer
   - Sequence used: disable → write XRES/YRES/BPP/VIRT_* → enable with LFB;
     read-back XRES to confirm success.

2. PCI configuration mechanism #1 (public PCI Local Bus Specification)
   - Address port 0xCF8, data port 0xCFC
   - Address format 0x80000000 | (bus<<16) | (dev<<11) | (func<<8) | (reg & 0xFC)
   - Target: vendor 0x1234 / device 0x1111 (Bochs/QEMU std VGA), BAR0 = LFB base.

## Source code provenance

- No third-party display-driver source code was consulted or copied.
- Implementation derived solely from:
  - display_mode_SPEC_nocode.md (functional requirements R1–R7 + hardware notes)
  - Existing zero repository sources (drivers.asm, constants.inc, kernel.asm)
  - The two public hardware interfaces listed above

## Legal note

The functional idea of runtime display-mode change while applications continue
running is associated with the US 5,420,605 family (continuations US 5,648,795
and US 5,767,834). Public databases list these patents as expired; that is an
assumption, not a legal conclusion. No legal claims are made in code or commit
messages. **Needs counsel review** before any commercial use.

The temporary “zoom then snap back” subject matter of US 5,767,834 is
deliberately out of scope and is not implemented.
