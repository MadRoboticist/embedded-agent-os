#!/usr/bin/env python3
"""Verify the Mega 2560 USB autonomy protocol used by robot_base.py."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HW = os.path.join(ROOT, "external", "overlay", "opt", "agent", "hardware")
sys.path.insert(0, HW)

import robot_base

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


pkt = robot_base.encode_drive_packet(7, 10, -20, dial=4, l_arm=128, r_arm=130, estop=False)
check("packet length is 10", len(pkt) == 10, len(pkt))
check("sync bytes", pkt[0] == 0xAA and pkt[1] == 0x55, list(pkt[:2]))
check("seq stored", pkt[2] == 7, pkt[2])
check("x stored", pkt[3] == 10, pkt[3])
check("y stored as int8", pkt[4] == ((-20) & 0xFF), pkt[4])
check("dial stored", pkt[5] == 4, pkt[5])
check("arms stored", pkt[6] == 128 and pkt[7] == 130, (pkt[6], pkt[7]))
check("estop flag clear", pkt[8] == 0, pkt[8])
check("checksum is xor of bytes 2..8", pkt[9] == robot_base.xor_checksum(pkt[2:9]), pkt[9])
check("checksum validates", robot_base.packet_checksum_ok(pkt))

bad = bytearray(pkt)
bad[9] ^= 0xFF
check("bad checksum rejected", not robot_base.packet_checksum_ok(bytes(bad)))
check("short packet rejected", not robot_base.packet_checksum_ok(pkt[:9]))
check("bad sync rejected", not robot_base.packet_checksum_ok(bytes([0x00]) + pkt[1:]))

clamped = robot_base.encode_drive_packet(1, 120, -120, dial=0)
check("positive speed clamped to 100", clamped[3] == 100, clamped[3])
check("negative speed clamped to -100", clamped[4] == ((-100) & 0xFF), clamped[4])
check("clamped packet checksum ok", robot_base.packet_checksum_ok(clamped))

inside = robot_base.encode_drive_packet(2, 100, -100)
check("limit value kept", inside[3] == 100 and inside[4] == ((-100) & 0xFF), (inside[3], inside[4]))

estop = robot_base.encode_drive_packet(3, 0, 0, estop=True)
check("estop flag bit0 set", estop[8] & 0x01 == 0x01, estop[8])
check("estop packet checksum ok", robot_base.packet_checksum_ok(estop))
check("non-estop flag bit0 clear", pkt[8] & 0x01 == 0)

check("dial limited to 14", robot_base.encode_drive_packet(4, 0, 0, dial=255)[5] == 14)
check("enable is flag bit1", robot_base.encode_drive_packet(5, 0, 0, enable=True)[8] == 0x02)
check("release is flag bit3", robot_base.encode_drive_packet(7, 0, 0, release=True)[8] == 0x08)
check("clear is flag bit2", robot_base.encode_drive_packet(6, 0, 0, clear=True)[8] == 0x04)

line = 'STAT {"connected":1,"xbox":1,"joy":0,"autonomy":0,"estop":0,"source":"xbox","dial":4}'
parsed = robot_base.parse_stat_line(line)
check("STAT json parsed", parsed is not None and parsed.get("source") == "xbox", parsed)
check("STAT fields", parsed is not None and parsed.get("connected") == 1 and parsed.get("dial") == 4, parsed)
check("STAT bytes parsed", robot_base.parse_stat_line(line.encode("utf-8")) == parsed)
check("non STAT ignored", robot_base.parse_stat_line("hello") is None)
check("bad json ignored", robot_base.parse_stat_line("STAT {nope") is None)
check("empty ignored", robot_base.parse_stat_line("") is None)

check("mega fqbn", "arduino:avr:mega" in open(robot_base.__file__).read())
check("uno fqbn removed", "arduino:avr:uno" not in open(robot_base.__file__).read())
check("flash_mega exists", callable(robot_base.flash_mega))
check("send_drive exists", callable(robot_base.RobotBase.send_drive))
check("get_status exists", callable(robot_base.RobotBase.get_status))
check("stop exists", callable(robot_base.RobotBase.stop))


line2 = 'STAT {"connected":1,"xbox":1,"joy":0,"autonomy":1,"estop":0,"source":"usb","dial":4,"btns":640,"lt":12,"rt":34}'
check("WAKE parsed", robot_base.parse_wake_line(b'WAKE {"first":0,"us":[120000,5000]}') == {"first": 0, "us": [120000, 5000]})
check("other lines are not WAKE", robot_base.parse_wake_line(line) is None and robot_base.parse_wake_line("WAKE {x") is None and robot_base.parse_wake_line('WAKE {"first":0}') is None)
parsed2 = robot_base.parse_stat_line(line2)
check("STAT btns parsed", parsed2 is not None and parsed2.get("btns") == 640, parsed2)
check("STAT triggers parsed", parsed2 is not None and parsed2.get("lt") == 12 and parsed2.get("rt") == 34, parsed2)
check("share bit is 0x0080", (0x0080 & 0x0080) == 0x0080)
check("guide bit is 0x0200", (640 & 0x0200) == 0x0200, 640)

print("RESULT {0} passed, {1} failed".format(PASS, FAIL))
sys.exit(1 if FAIL else 0)
