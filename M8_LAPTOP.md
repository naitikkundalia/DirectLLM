# M8 — boot the 27B from a USB stick (tested on an HP ENVY x360 13, i7-1165G7, 16 GB RAM; stick is E: here)

Print or photograph this page first. Nothing is written to the SSD; Windows is untouched.

## Before (in Windows)
1. Save the BitLocker recovery key (Windows may ask for it after Secure Boot changes):
   Admin PowerShell `manage-bde -protectors -get C:` → write down the 48-digit Recovery Password
   (also at https://account.microsoft.com/devicesrecovery).
2. Suspend BitLocker for two reboots: `manage-bde -protectors -disable C: -RebootCount 2`
3. Prepare the stick as in the README, section "Make a bootable USB stick" (copying 14.5 GB to a USB 2 stick takes
   ~20-30 min).
4. Eject E: safely, then shut down (Shift + Shut down = full shutdown).

## Boot
5. Power on, tap **Esc** → **F10** (BIOS Setup) → Advanced (or Security) → **Secure Boot Configuration**
   → Secure Boot **off** (legacy support stays off: we boot UEFI) → F10 save and exit.
   If HP asks to type a 4-digit code to confirm the change: type it and press Enter.
6. Stick in, power on, tap **Esc** → **F9** (Boot Device Options) → pick the **USB stick** entry.
7. Wait. Loading 14.5 GB from a USB 2 stick takes **8-12 min**; progress prints every 512 MiB.
8. Photograph the screen when `selftest:` and `press any key` appear. Lines to copy here afterwards:
   `cpu:`, `memory:` (both), `load:`, `model:`, `checksum:`, `tokenizer:`, `greedy:` (both), `speed:`, `selftest:`.
9. Press a key within 10 s for chat (Esc stops a reply, `/off` powers off), or wait 10 s: it powers off.

## After
10. F10 → Secure Boot back **on** → save. Windows boots normally (BitLocker key if asked).

## If something goes wrong
- Stick not in the F9 list: the stick must be FAT32 with `EFI\BOOT\BOOTX64.EFI`; check Secure Boot is off.
- "Secure Boot violation" message: Secure Boot is still on (step 5).
- Black screen / hang / reboot: photograph the last lines; hold power 10 s to switch off.
- `memory: not enough RAM FAIL`: copy the `memory:` line here (firmware leaves less RAM than estimated).
