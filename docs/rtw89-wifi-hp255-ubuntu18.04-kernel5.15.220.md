# Working RTL8852BE (rtw89) WiFi on HP 255 15.6" G10

**Hardware:** HP 255 15.6-inch G10 Notebook PC  
**OS:** Ubuntu 18.04.6 (dual-boot)  
**Kernel:** 5.15.220-0515220-generic (mainline)  
**Chipset:** Realtek RTL8852BE (PCI ID 10ec:b852)  
**Date verified:** 2026-12-23

## Why this matters
This laptop is used to flash Jetson TX1 boards. JetPack / SDK Manager downloads are large (~24 GB). USB tethering was not viable for that volume of data. Without working onboard WiFi the only practical path to get the Jetson flash files was blocked. Getting a stable WiFi driver on this machine was the critical blocker for the TX1 work.

## Problem
Stock Ubuntu 18.04 + mainline 5.15 kernel has no working driver for the RTL8852BE. The mainline `lwfinger/rtw89` builds load but hang the system on any real use (`ip link`, `dmesg`, etc.).

## Solution that worked
Use the **a5a5aa555oo/rtw89** fork (explicitly maintained for kernels 5.15–6.5 and tested with RTL8852BE).

### Prerequisites
- Mainline kernel 5.15.220 already installed and booting (with AMD GPU firmware fixed if needed).
- WiFi modules currently blacklisted or not loaded so the system is stable.
- Firmware already present in `/lib/firmware/rtw89/` (see notes below).

### Full rebuild sequence (jammy chroot)

```bash
# Recreate chroot if needed
sudo debootstrap --variant=minbase jammy /tmp/jammy-chroot http://archive.ubuntu.com/ubuntu
sudo chroot /tmp/jammy-chroot /bin/bash

# Inside chroot
apt update
apt install -y wget build-essential git
cd /tmp
wget https://kernel.ubuntu.com/mainline/v5.15.220/amd64/linux-headers-5.15.220-0515220_5.15.220-0515220.202609030015_all.deb
wget https://kernel.ubuntu.com/mainline/v5.15.220/amd64/linux-headers-5.15.220-0515220-generic_5.15.220-0515220.202609030015_amd64.deb
apt install -y ./linux-headers-*.deb

cd /root
git clone https://github.com/a5a5aa555oo/rtw89.git
cd rtw89
make
mkdir -p /root/rtw89-a5
cp *.ko /root/rtw89-a5/
exit
```

### On the host — copy and install

```bash
mkdir -p ~/rtw89-a5
sudo sh -c 'cp /tmp/jammy-chroot/root/rtw89-a5/*.ko ~/rtw89-a5/'
sudo chown $USER:$USER ~/rtw89-a5/*.ko

sudo rm -f /lib/modules/$(uname -r)/extra/rtw*.ko
sudo mkdir -p /lib/modules/$(uname -r)/extra
sudo cp ~/rtw89-a5/*.ko /lib/modules/$(uname -r)/extra/
sudo depmod -a
```

### Load (note the `_git` module names)

```bash
sudo modprobe rtw89_core_git
sudo modprobe rtw89_pci_git
sudo modprobe rtw89_8852b_git
timeout 15 sudo modprobe rtw89_8852be_git

lsmod | grep rtw
ls /sys/class/net/          # should show wlo1
timeout 10 sudo ip link set wlo1 up
nmcli device                # wlo1 should appear as wifi
```

### Connect

```bash
nmcli device wifi list
nmcli device wifi connect "YourSSID" password "YourPassword"
```

## Notes
- Module names in this fork end with `_git` (`rtw89_8852be_git.ko`, etc.).
- Keep a permanent copy in `~/rtw89-a5/` so you never lose them on reboot.
- If the system hangs on next boot, add to GRUB linux line:  
  `modprobe.blacklist=rtw89pci,rtw89core,rtw_8852be,rtw_8852b,rtw89_8852be_git,rtw89_core_git`

### Firmware
Earlier in the troubleshooting we downloaded and installed the required firmware. These files were already present when the final working driver was loaded, so no additional download was needed at the successful step. If they are missing on a fresh system, place them with:

```bash
sudo mkdir -p /lib/firmware/rtw89
cd /tmp
wget https://git.kernel.org/pub/scm/linux/kernel/git/firmware/linux-firmware.git/plain/rtw89/rtw8852b_fw.bin
wget https://git.kernel.org/pub/scm/linux/kernel/git/firmware/linux-firmware.git/plain/rtw89/rtw8852b_fw-1.bin
sudo cp rtw8852b_fw*.bin /lib/firmware/rtw89/
```

This sequence produced a stable, usable WiFi interface, which unblocked downloading the large JetPack packages needed to flash the Jetson TX1.