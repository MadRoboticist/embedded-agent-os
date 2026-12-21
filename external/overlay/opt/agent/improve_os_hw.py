#!/usr/bin/env python3
"""Let the agent modify OS and hardware configuration."""
import sys
from os_hardware import OSHardware

def main():
    if len(sys.argv) < 2:
        print("Usage: improve_os_hw.py <command> [args]")
        print("Commands: dtoverlay, modprobe, persist_module, install, unit, cmdline, status")
        sys.exit(1)
    hw = OSHardware()
    cmd = sys.argv[1]
    if cmd == "dtoverlay" and len(sys.argv) > 2:
        print(hw.add_dtoverlay(sys.argv[2]))
    elif cmd == "modprobe" and len(sys.argv) > 2:
        print(hw.load_module(sys.argv[2]))
    elif cmd == "persist_module" and len(sys.argv) > 2:
        print(hw.persist_module(sys.argv[2]))
    elif cmd == "install" and len(sys.argv) > 2:
        print(hw.install_package(sys.argv[2]))
    elif cmd == "cmdline" and len(sys.argv) > 2:
        print(hw.set_kernel_cmdline(" ".join(sys.argv[2:])))
    elif cmd == "status":
        print(hw.status())
    else:
        print("Unknown or missing args")
        sys.exit(1)

if __name__ == "__main__":
    main()
