# Runtime display-mode change (feature/runtime-display-mode)

## Summary

Adds a safe, fixed-pitch runtime resolution switch for the Bochs/QEMU std VGA
path already present in zero.

- New `fb_set_res` in drivers.asm
- Console command `mode 640|800|1024`
- Current/previous geometry state + hardware rollback on failure
- Pitch remains 4096 so the existing sandbox mapping stays valid

## Legal / provenance

See PROVENANCE.md. The functional idea is associated with the US 5,420,605
family. Public databases list the patents as expired; that is an assumption,
not a legal conclusion. **Needs counsel review** before commercial use.
The temporary zoom feature of US 5,767,834 is out of scope and not implemented.

No third-party display-driver source was consulted.

## Test plan

1. `make`
2. `qemu-system-x86_64 -cpu qemu64 -m 256M -vga std -display none -serial stdio -kernel build/zero-app-os.elf`
3. At `zero-app>`: `mode 800` then `mode 1024`
4. Visual confirmation of the visible window requires VNC or a screenshot.
