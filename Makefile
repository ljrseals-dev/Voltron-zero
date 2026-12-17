NASM    := nasm
LD      := ld
OBJCOPY := objcopy

SRC_DIR := src
BUILD   := build
AFLAGS  := -f elf64 -I$(SRC_DIR)/
LDFLAGS := -m elf_x86_64 -T linker.ld --gc-sections -s -z max-page-size=0x1000 -z noexecstack

ELF64   := $(BUILD)/zero-app-os.elf64
ELF     := $(BUILD)/zero-app-os.elf
ISO     := $(BUILD)/zero-app-os.iso
MODEL   ?= minicpm5-2b-zeroapp-v21-q8_0.zappm

OBJS := \
	$(BUILD)/boot.o \
	$(BUILD)/avx_asm.o \
	$(BUILD)/ap_trampoline.o \
	$(BUILD)/drivers.o \
	$(BUILD)/sandbox.o \
	$(BUILD)/uasm.o \
	$(BUILD)/demos.o \
	$(BUILD)/mach.o \
	$(BUILD)/iokit.o \
	$(BUILD)/frame160.o \
	$(BUILD)/zapp_smp.o \
	$(BUILD)/zapp_llm.o \
	$(BUILD)/zapp_ai.o \
	$(BUILD)/llm.o \
	$(BUILD)/kernel.o

RAM     ?= 256M
VNC     ?= :1
CMDLINE ?=

.PHONY: all iso iso-full check run vnc test clean

all: $(ELF)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: $(SRC_DIR)/%.asm $(SRC_DIR)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(ELF64): $(OBJS) linker.ld
	$(LD) $(LDFLAGS) $(OBJS) -o $@

$(ELF): $(ELF64)
	$(OBJCOPY) -O elf32-i386 $< $@
	@ls -lh $@

iso: $(ELF) scripts/mkiso.sh
	bash scripts/mkiso.sh $(ELF) $(ISO)

iso-full: $(ELF) scripts/mkiso.sh
	bash scripts/mkiso.sh $(ELF) $(ISO) $(MODEL)

check: $(ELF)
	ls -la $(ELF)
	file $(ELF)
	readelf -S $(ELF)
	readelf -d $(ELF) || true

run: $(ELF)
	qemu-system-x86_64 -enable-kvm -cpu host -m $(RAM) -smp 1 \
		-vga std -display none -serial stdio \
		-kernel $(ELF) -append "$(CMDLINE)"

vnc: $(ELF)
	qemu-system-x86_64 -enable-kvm -cpu host -m $(RAM) -smp 1 \
		-vga std -vnc $(VNC) -serial stdio \
		-kernel $(ELF) -append "$(CMDLINE)"

test: $(ELF)
	python3 scripts/verify_qemu.py --kernel $(ELF)

clean:
	rm -rf $(BUILD)

$(BUILD)/demos.o: apps/*.uasm apps160/*.uasm
$(BUILD)/zapp_ai.o: $(SRC_DIR)/zapp_demos_broken.inc
$(BUILD)/llm.o: $(SRC_DIR)/llm_weights.bin $(SRC_DIR)/llm_layout.inc

# ---- Voltron-Equation-Lab -> kernel pipeline -----------------------------------
#   make llm-train [MINUTES=24]  train a hybrid (B + UV^T + S) model with lab/voltron_lab
#   make llm-export              checkpoint -> src/llm_weights.bin + src/llm_layout.inc + tests/golden
#   make llm-all                 export, rebuild the kernel, verify llm.asm against PyTorch
LAB_CKPT ?= lab/runs/hybrid_r32/model.pt
MINUTES  ?= 24
LAB_ENV  := PYTHONPATH=lab

.PHONY: llm-train llm-export llm-all test-llm
llm-train:
	$(LAB_ENV) python3 -m voltron_lab.train --linear hybrid --rank 32 --density 0.05 --minutes $(MINUTES) --threads 2 --out $(dir $(LAB_CKPT))

llm-export:
	python3 scripts/export_llm.py $(LAB_CKPT)
	$(LAB_ENV) python3 scripts/make_golden.py $(LAB_CKPT)

llm-all: llm-export all test-llm

test-llm: $(BUILD)
	$(NASM) -f elf64 -I$(SRC_DIR)/ $(SRC_DIR)/llm.asm -o $(BUILD)/llm_test.o
	gcc -no-pie -O1 tests/llm_harness.c $(BUILD)/llm_test.o -o $(BUILD)/llm_harness
	bash tests/test_llm.sh
