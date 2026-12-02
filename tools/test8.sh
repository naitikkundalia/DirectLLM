#!/bin/bash
# M8: self-test reference (hosted, clang core) -> GPT/FAT32 disk image (EFI\BOOT\BOOTX64.EFI + \DLM\) ->
# boot it in QEMU + OVMF as a USB stick (KVM, 4 cores) -> one PASS/FAIL line per self-test check.
#   bash tools/test8.sh model.dlm      env: NGEN, PROMPT, MEM (QEMU RAM, default 2G), PART (split size, 200M), NOBOOT=1
DLM=$1; W=${M8DIR:-$HOME/m8}; IMG=$W/usb.img
[ -f "$DLM" ] || { echo "missing $DLM FAIL"; exit 1; }
rm -rf $W/parts; mkdir -p $W/parts
./build/mkselftest "$DLM" $W/SELFTEST.BIN "${PROMPT:-The capital of France is}" ${NGEN:-16} 4 2>&1 | grep -E "greedy|FAIL|failed" | sed 's/^/ref: /'
[ -f $W/SELFTEST.BIN ] || { echo "mkselftest FAIL"; exit 1; }
# EXT_WEIGHTS .dlm: the GGUF it points to, split into parts (FAT32 < 4 GiB per file; small parts test the reader)
G=$(python3 -c "import struct,sys;d=open(sys.argv[1],'rb').read();o=struct.unpack_from('<Q',d,248)[0]
print(d[o:d.index(b'\0',o)].decode() if struct.unpack_from('<I',d,68)[0]&4 else '')" "$DLM")
FILES=("$DLM" $W/SELFTEST.BIN)
if [ -n "$G" ]; then
  split -b ${PART:-200M} -d -a 3 "$G" "$W/parts/$(basename "$G")."
  FILES+=($W/parts/*)
fi
MB=$(du -cm "${FILES[@]}" | tail -1 | cut -f1)
SZ=$((MB + MB / 50 + 80))                            # MiB, FAT32 overhead + slack
SEC=$((SZ * 2048 - 2048 - 64))                       # partition sectors (1 MiB start, backup GPT at the end)
rm -f $IMG; truncate -s ${SZ}M $IMG
printf 'label: gpt\nstart=2048, size=%d, type=C12A7328-F81F-11D2-BA4B-00A0C93EC93B\n' $SEC | sfdisk -q $IMG
mformat -i $IMG@@1M -F -T $SEC -v DIRECTLLM :: && mmd -i $IMG@@1M ::/EFI ::/EFI/BOOT ::/DLM \
 && mcopy -i $IMG@@1M build/efi/BOOTX64.EFI ::/EFI/BOOT/ && mcopy -i $IMG@@1M "$DLM" ::/DLM/MODEL.DLM \
 && mcopy -i $IMG@@1M $W/SELFTEST.BIN ::/DLM/ || { echo "image FAIL"; exit 1; }
[ -n "$G" ] && { mcopy -i $IMG@@1M $W/parts/* ::/DLM/ || { echo "image FAIL"; exit 1; }; }
rm -rf $W/parts
echo "image: $IMG ${SZ} MiB PASS"
[ -n "$NOBOOT" ] && exit 0
OV=/usr/share/OVMF; CODE=$OV/OVMF_CODE_4M.fd; VARS=$OV/OVMF_VARS_4M.fd
[ -f $CODE ] || { CODE=$OV/OVMF_CODE.fd; VARS=$OV/OVMF_VARS.fd; }
[ -f $CODE ] || { echo "no OVMF (apt install ovmf) FAIL"; exit 1; }
[ -w /dev/kvm ] || { echo "no /dev/kvm access (usermod -aG kvm) FAIL"; exit 1; }
cp $VARS $W/vars.fd
timeout ${TMO:-900} qemu-system-x86_64 -machine q35 -enable-kvm -cpu host -smp 4 -m ${MEM:-2G} \
  -display none -serial stdio -monitor none -no-reboot \
  -drive if=pflash,format=raw,readonly=on,file=$CODE -drive if=pflash,format=raw,file=$W/vars.fd \
  -drive if=none,id=usb,format=raw,file=$IMG -device qemu-xhci -device usb-storage,drive=usb,bootindex=0 \
  < /dev/null > $W/serial.raw 2>&1
echo "qemu: exit $?"
tr -d '\r' < $W/serial.raw | sed 's/\x1b\[[0-9;?]*[A-Za-z]//g' > $W/serial.log
grep -E "PASS|FAIL|^speed|^memory|^model|skipped" $W/serial.log
grep -q "selftest: ALL PASS" $W/serial.log && echo "test8 PASS" || echo "test8 FAIL (log: $W/serial.log)"
