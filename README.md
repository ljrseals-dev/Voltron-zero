# 06 · Zero-App Ephemeral OS (113 KB Pure x86-64 NASM)

> **0 preinstalled apps. 0 GB disk. 0 lines of C. 0 `gcc` calls. 115,160 bytes of handwritten x86-64 NASM that boots a 2.5B LLM on bare-metal CPU, writes playable x86-64 assembly apps at runtime, and self-heals Ring-0 `#PF`/`#UD` faults in ~0.3s.**

- **Pre-trained weights (`BF16`, `Q8_0` GGUF, bare-metal NVDIMM `.zappm`) + ready-to-boot 12 MB ISO:** [`huggingface.co/alesha-pro/I-Deleted-Linux-ZeroApp-2B`](https://huggingface.co/alesha-pro/I-Deleted-Linux-ZeroApp-2B)
- **Kernel ELF:** `115,160` bytes (`113 KB`) across `19,138` lines of handwritten x86-64 NASM (`src/*.asm`, `src/*.inc`)
- **Base model:** `openbmb/MiniCPM5-2B` fine-tuned with SFT + 120-step live QEMU KVM GRPO + `v2.1` arcade pass

---

## Voltron-Zero: Concept Renders

A local-first, air-gapped microkernel OS with a built-in Voltron language model: isolated processes, zero telemetry, and a boot-to-shell experience that stays on your machine.

| Security & isolation monitor | Dev workspace + hardware telemetry |
| :---: | :---: |
| ![Voltron-Zero process isolation and zero-telemetry firewall dashboard](assets/voltron_zero_security.jpg) | ![Voltron-Zero code editor, thread utilization and build terminal](assets/voltron_zero_dev.jpg) |
| **Secure boot console** | **Tiled desktop (offline mode)** |
| ![Voltron-Zero secure boot sequence](assets/voltron_zero_boot.jpg) | ![Voltron-Zero tiled desktop with file tree, diagnostics and process monitor](assets/voltron_zero_desktop.jpg) |

> These four images are design concept renders, not captures from a running build. The shipping shell is the plain `zero-app>` console described below.

---

## `llm.asm` - the Voltron-Equation-Lab hybrid model, W = B + UV^T + S

`src/llm.asm` runs the Voltron-Equation-Lab model natively in the kernel. It is a byte-level GPT (4 layers, d=192,
4 heads, 128-byte context) whose attention and MLP weights are **never stored densely**. The embedded blob
(`src/llm_weights.bin`, 2.6 MB) keeps only the lab's hybrid representation for every linear layer:

| Part | Stored as | Rebuilt in asm by |
|------|-----------|-------------------|
| `B(theta)` equation base | 4 cosine terms: amp, fi, fj, phase | x87 `fsincos`, folded into a rank-8 product |
| `U V^T` low-rank | rank-32 factors | rank-(2K+r) dot product |
| `S` sparse residual | 5 % of entries as (index, value) | scatter-add |

`llm_init()` rebuilds the 1.77M dense weights into `.bss` on first use (a few ms), then inference is plain float32 SSE2 -
no AVX, so it runs on any x86-64 CPU/QEMU model. The linear layers are stored at **32 %** of their dense size.

```
zero-app> llm def fibonacci(n):     # sampled, T=0.7
zero-app> llmg import os            # greedy / deterministic
```

Measured (`lab/runs/hybrid_r32/metrics.json`, byte-level, 12 MB of Python stdlib, single seed):
hybrid val loss **1.373** nats/byte vs **1.343** for the dense baseline - but the hybrid run got more compute
(4,616 steps on 2 threads vs 1,925 steps on 1 thread), so this shows the hybrid form *can* match dense here, not that it is
equally efficient to train.

- Verify: `make test-llm` links the same `llm.asm` into a Linux harness and compares against golden output from the
  **PyTorch hybrid model** (`tests/golden/`): logits agree to ~1e-5 and 60-byte greedy completions are byte-identical.
- One-command pipeline: `make llm-all` (export `lab/runs/hybrid_r32/model.pt` -> rebuild kernel -> verify vs PyTorch); `make llm-train MINUTES=24` retrains with the vendored lab code first. The lab repo has the matching `scripts/export_to_os.sh`.
- Retrain / re-export manually: `lab/voltron_lab` is the lab's training code (`python -m voltron_lab.train --linear hybrid --rank 32 --density 0.05`),
  then `python3 scripts/export_llm.py <model.pt>` and `scripts/make_golden.py`.
- It is a toy model: output is Python-flavoured text, not working code, and it is unrelated to the MiniCPM engine in `zapp_llm.asm`.
- The kernel build and the harness tests were run; **booting the `llm` shell command in QEMU has not been tested** (no QEMU in the build sandbox).

## Build From Source (Pure NASM, Zero `gcc`)

Requires `nasm` and GNU `binutils` (`ld`, `objcopy`). Optional for ISO: `grub-mkrescue`, `xorriso`, `mtools`.

```bash
cd 06-zero-app-os
make          # builds build/zero-app-os.elf (115,160 bytes)
make iso      # builds build/zero-app-os.iso (11.6 MB bootable GRUB2 ISO)
```

---

## Boot in QEMU KVM (10 Seconds)

### 1. Download bare-metal `Q8_0` weights (~2.50 GiB)

```bash
hf download alesha-pro/I-Deleted-Linux-ZeroApp-2B \
  zappm/minicpm5-2b-zeroapp-v21-q8_0.zappm \
  --local-dir .
```

### 2. Boot with NVDIMM weight mapping (0 GB disk, 0% GPU)

Requires an x86-64 CPU with **AVX2 + FMA + F16C**:

```bash
qemu-system-x86_64 -enable-kvm -cpu host \
  -machine pc,nvdimm=on \
  -smp 16 \
  -m 3G,slots=2,maxmem=8G \
  -vga std \
  -object memory-backend-file,id=zmodel,mem-path=zappm/minicpm5-2b-zeroapp-v21-q8_0.zappm,size=2684620800,readonly=on \
  -device nvdimm,id=nv1,memdev=zmodel,unarmed=on \
  -kernel build/zero-app-os.elf
```

To boot through GRUB2 instead of `-kernel`, replace `-kernel build/zero-app-os.elf` with `-cdrom build/zero-app-os.iso`.

### 3. Boot on Proxmox VE (Diskless VM, 0 GB Storage)

Copy `minicpm5-2b-zeroapp-v21-q8_0.zappm` and `zero-app-os.elf` to `/var/lib/vz/zero-app-os/` on the Proxmox host, create a VM with **0 GB disk**, `cpu: host`, `cores: 16`, `memory: 3072`, `vga: std`, `bios: seabios`, and add:

```ini
args: -machine type=pc+pve0,nvdimm=on -m 3G,slots=2,maxmem=8G -object memory-backend-file,id=zmodel,mem-path=/var/lib/vz/zero-app-os/minicpm5-2b-zeroapp-v21-q8_0.zappm,size=2684620800,readonly=on -device nvdimm,id=nv1,memdev=zmodel,unarmed=on -kernel /var/lib/vz/zero-app-os/zero-app-os.elf
```

### 4. Interactive Console (`zero-app>`)

- **Zero-shot generated games:** type `flappy bird`, `tetris`, `arkanoid`, `pong`, `dino`, or `falling sand` and press Enter. The model streams raw x86-64 assembly into the Ring-0 micro-assembler (`src/uasm.asm`) and executes it inside a hardware-isolated Ring-3 `W^X/NX` sandbox (`src/sandbox.asm`).
- **Instant Ring-0 `#PF`/`#UD`/`#DE` self-healing demos:** press `1` through `5` + Enter (Ocean Waves, 27-color Emerald Mandelbrot, Cyan Matrix Rain, 28-color Blue Mandelbrot, Canary Crossing).
- **Flappy Bird without the LLM (no weights, no NVDIMM needed):** type `run160 flappy` and press Enter. This runs the shipped, pre-written `apps160/flappy_bird.uasm` (1,074 B, assembled live by `uasm`) in the Ring-3 sandbox. Flap with `W` / `Up` / `Space` / mouse click. The screenshot above is what the LLM generated; `run160 flappy` is the same game running from the bundled source. Rendered frames from an emulator run of this exact binary: `assets/flappy_native_frames.png`.
- Press **`ESC`** at any time to kill the sandbox and return to `zero-app>`.

---

## Pure NASM vs GCC `-O3` & Prefix KV-Cache

Porting the final 3 C modules (`zapp_smp`, `zapp_llm`, `zapp_ai`) to handwritten NASM shrank the kernel by **37.6%** (`181 KB` -> `115,160 B`), matched C greedy output **byte-for-byte**, beat `GCC -O3` on both prefill and decode, and added a bare-metal Longest-Common-Prefix (LCP) KV-Cache.

![Pure NASM vs GCC -O3 and Prefix KV-Cache speedup](assets/02_pure_asm_vs_gcc_kvcache.png)

| Benchmark (20T AMD EPYC 7642, `Q8_0`, 0% GPU) | C+ASM (`GCC -O3`) | 100% Pure NASM | Delta |
| :--- | :---: | :---: | :---: |
| Kernel ELF size | `181 KB` | **`115,160 B` (`113 KB`)** | **`-37.6%`** |
| Prefill throughput | `248.7 tok/s` | **`277.6 tok/s`** | **`+11.6%`** |
| Decode throughput | `34.3 tok/s` | **`37.6 tok/s`** | **`+9.6%`** |
| 2,354-token Prefix KV-Cache (cold -> warm) | `13,277 ms` | **`93 ms`** | **`142.8x faster`** |

---

## RL Training (4x RTX 3090 + 16 Live QEMU KVM Oracles)

Pure SFT collapsed on held-out prompts (`0/32` compiled) due to unrolled memory-loop repetition. Running 120 steps of GRPO against 16 live QEMU KVM oracles (verifying assembly, 60-frame Ring-3 survival, multicolor animation, and input response) plus a `v2.1` QEMU-verified arcade pass fixed both zero-shot generation and surgical Ring-0 `PATCH` repair.

![Zero-App OS RL and GRPO training metrics](assets/01_rl_grpo_metrics.png)

- Held-out 0-shot `compile_ok`: `0.0%` (SFT) -> **`56.2%`** (GRPO step 90)
- Validation closed-loop `pass@6`: `0.0%` -> **`24.7%`** across 73 prompts
- Ring-0 surgical `PATCH@1`: **`100%`** on `#DE` divide-by-zero and `#PF` null deref, **`87.5%`** on `#UD` and `#PF` framebuffer guard (avg `11.8` tokens, ~0.3s)
- `v2.1` arcade pass: validation `PATCH@1 = 90.0%` (`18/20`), token accuracy **`93.04%`** (`eval_loss = 0.2427`)

---

## Source Layout

- `src/boot.asm`, `src/ap_trampoline.asm`, `src/zapp_smp.asm` - Multiboot entry, 64-bit Long Mode, APIC SMP wake-up, 64B cache-line barrier, idle `HLT`
- `src/zapp_llm.asm`, `src/avx_asm.asm` - 5,647-line pure NASM `MiniCPM5-2B` `Q8_0` AVX2+FMA+F16C inference engine with LCP Prefix KV-Cache
- `src/zapp_ai.asm`, `src/zapp_demos_broken.inc` - NVDIMM loader, split-screen HUD, 6-step Ring-0 `PATCH` loop, presets `1..7`
- `src/uasm.asm`, `src/sandbox.asm` - In-kernel x86-64 micro-assembler + Ring-3 `W^X/NX` hardware sandbox and `#PF`/`#UD`/`#DE` trap handler
- `src/kernel.asm`, `src/drivers.asm`, `src/frame160.asm`, `src/demos.asm` - Shell, PS/2 keyboard/mouse, VGA/framebuffer, 160x120 4x scaler
- `scripts/` - GRUB2 ISO builder (`mkiso.sh`), NVDIMM weight packer (`pack_zapp_model.py`), QEMU verification suite (`verify_qemu.py`, `verify_stage3.py`, `qemu_validator.py`)
- `train/` - SFT & QEMU-oracle GRPO training scripts and YAML configs
