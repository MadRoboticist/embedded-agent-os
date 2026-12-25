#!/usr/bin/env python3
"""move_to_ssd.py on two small disk images. Needs root and loop devices, else it skips."""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


def sh(cmd):
    return subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


T = os.path.realpath(tempfile.mkdtemp(prefix="ssdmove-"))
R, SSD = T + "/root", T + "/ssd"


def tool(*args):
    p = subprocess.run([sys.executable, HERE + "/move_to_ssd.py", "--ssd", SSD] + list(args), cwd="/",
                       env=dict(os.environ, MOVE_TEST_ROOT=R), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode()


def write(path, mb, seed=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        for i in range(mb):
            f.write((seed + str(i).encode()).ljust(1048576, b"."))


try:
    os.makedirs(R), os.makedirs(SSD)
    ok = os.geteuid() == 0
    for name, size in (("root", "900M"), ("ssd", "7G")):
        ok = ok and sh("truncate -s {1} {2}/{0}.img && mkfs.ext4 -q -F {2}/{0}.img && mount -o loop {2}/{0}.img {2}/{0}".format(name, size, T)).returncode == 0
    if not ok:
        print("SKIP needs root and loop mounts")
        sys.exit(0)
    H = R + "/home/ubuntu"
    os.makedirs(R + "/etc")
    open(R + "/etc/fstab", "w").write("# keep me\n/dev/root / ext4 defaults 0 1")
    write(H + "/my proj/build/big.bin", 120)
    os.chmod(H + "/my proj/build/big.bin", 0o750)
    os.chown(H + "/my proj", 1000, 1000)
    os.link(H + "/my proj/build/big.bin", H + "/my proj/hard")
    write(H + "/small/tool", 1)
    os.symlink("../small/tool", H + "/my proj/out")                    # relative, leaves the folder
    os.symlink("../../" + os.path.basename(H) + "/my proj/build", H + "/small/in")
    os.symlink(H + "/my proj/build/big.bin", H + "/abs")
    os.symlink("nowhere", H + "/dangling")
    os.symlink(H + "/my proj/build", SSD + "/from-ssd")
    write(H + "/busy/data", 101)
    write(H + "/model.gguf", 105)
    write(H + "/.config/stays", 101)
    write(R + "/usr/local/cuda-10.2/lib64/libcuda.so.1", 101)
    os.symlink("cuda-10.2", R + "/usr/local/cuda")
    os.symlink("libcuda.so.1", R + "/usr/local/cuda-10.2/lib64/libcuda.so")
    write(R + "/usr/lib/aarch64-linux-gnu/libx_static.a", 25)
    write(R + "/var/hid/old", 60)
    sh("mount --bind {0}/small {1}/var/hid".format(H, R))
    snapshot = sh("cd {0} && find . -xdev -printf '%p %y %m %U %l\\n' | sort; cat etc/fstab".format(R)).stdout

    code, out = tool()
    check("the plan lists folders, files and hidden data", code == 0 and all(x in out for x in
          ("/home/ubuntu/my proj", "/home/ubuntu/model.gguf", "/usr/local/cuda-10.2", "libx_static.a", "Hidden", "/var/hid")), out)
    check("and leaves settings alone", ".config" not in out.split("Other big")[0])
    check("the plan changes nothing", snapshot == sh("cd {0} && find . -xdev -printf '%p %y %m %U %l\\n' | sort; cat etc/fstab".format(R)).stdout)

    holder = subprocess.Popen(["sleep", "100"], cwd=H + "/busy")
    code, out = tool("--go")
    print(out)
    check("moves", code == 0 and ", 0 broken" in out)
    check("a folder in use is skipped", "in use by sleep" in out and not os.path.ismount(H + "/busy") and os.path.getsize(H + "/busy/data") > 1e8)
    check("the folder is on the SSD at its old path", os.path.ismount(H + "/my proj") and os.stat(H + "/my proj").st_dev == os.stat(SSD).st_dev)
    check("links work in both directions", all(os.path.exists(p) for p in
          (H + "/my proj/out", H + "/small/in/big.bin", H + "/abs", R + "/usr/local/cuda/lib64/libcuda.so")))
    st = os.stat(H + "/my proj/build/big.bin")
    check("permissions, owners and hard links are kept", st.st_mode & 0o777 == 0o750 and st.st_nlink == 2 and os.stat(H + "/my proj").st_uid == 1000)
    check("a big file is a link", os.path.islink(H + "/model.gguf") and os.path.getsize(H + "/model.gguf") == 105 * 1048576)
    tab = open(R + "/etc/fstab").read()
    check("fstab keeps its lines and gains the mounts", tab.startswith("# keep me\n/dev/root / ext4 defaults 0 1\nUUID=") and
          "my\\040proj none bind,nofail" in tab and os.path.exists(R + "/etc/fstab.before-ssd"), tab)
    olds = lambda: [d + "/" + n for d in (H, R + "/usr/local", R + "/usr/lib/aarch64-linux-gnu") for n in os.listdir(d) if n.endswith(".before-ssd")]
    check("nothing is deleted yet", len(olds()) == 4 and os.path.getsize(H + "/my proj.before-ssd/build/big.bin") == 120 * 1048576
          and os.path.getsize(H + "/model.gguf.before-ssd") == 105 * 1048576, olds())
    code, out = tool()
    check("the plan says what waits for --finish", code == 0 and "not deleted yet" in out and ".before-ssd" not in out, out)

    code, out = tool("--undo")
    check("undo", code == 0 and not olds() and not os.path.ismount(H + "/my proj") and not os.path.islink(H + "/model.gguf")
          and "moved" not in open(R + "/etc/fstab").read(), out)
    check("undo brings back exactly the same", [l for l in snapshot.split(b"# keep")[0].splitlines() if b"/etc/" not in l] == [l for l in
          sh("cd {0} && find . -xdev -printf '%p %y %m %U %l\\n' | sort".format(R)).stdout.splitlines() if b"/etc/" not in l])
    code, out = tool("--finish")
    check("finish has nothing to do then", code != 0 and "no originals" in out, out)
    code, out = tool("--go")
    check("and it can be done again", code == 0 and len(olds()) == 4, out)

    before = sh("cd {0} && find . -printf '%p %y %m %U %s %l\\n' | sort; find {1} -printf '%p %s %l\\n' | sort; cat etc/fstab".format(R, SSD)).stdout
    code, out = tool("--check")
    check("check passes", code == 0 and "links are correct" in out and ", 0 broken" in out and ", 0 on another disk" in out and " 0 differ" in out, out)
    n = int(out.split(" of them lead into")[0].split()[-1])
    check("it looks at the links into the moved folders", n >= 5, out)
    check("check changes nothing", before == sh("cd {0} && find . -printf '%p %y %m %U %s %l\\n' | sort; find {1} -printf '%p %s %l\\n' | sort; cat etc/fstab".format(R, SSD)).stdout)
    with open(H + "/my proj/build/big.bin", "r+b") as f:
        f.seek(5000000)
        f.write(b"!")
    code, out = tool("--check")
    check("one changed byte is found, under both hard links", "2 differ" in out and "build/big.bin" in out, out)
    with open(H + "/my proj/build/big.bin", "r+b") as f:
        f.seek(5000000)
        f.write(b".")
    sh("umount '{0}/my proj' && mount --bind '{0}/my proj.before-ssd' '{0}/my proj'".format(H))
    code, out = tool("--check")
    check("links that land on the wrong disk are found", code == 1 and "WRONG DISK" in out and "FAIL" in out and "PROBLEMS" in out, out)
    sh("umount '{0}/my proj' && mount -T {1}/etc/fstab '{0}/my proj'".format(H, R))
    os.rename(SSD + "/moved/home/ubuntu/my proj/build", SSD + "/moved/home/ubuntu/my proj/build2")
    code, out = tool("--finish")
    check("a broken link stops the deletion", code != 0 and "BROKEN" in out and "Nothing was deleted" in out and len(olds()) == 4, out)
    code, out = tool("--check")
    check("check finds the broken link", code == 1 and "BROKEN" in out, out)
    os.rename(SSD + "/moved/home/ubuntu/my proj/build2", SSD + "/moved/home/ubuntu/my proj/build")
    sh("umount {0}/usr/local/cuda-10.2".format(R))
    code, out = tool("--finish")
    check("a missing mount stops the deletion", code != 0 and "NOT ON THE SSD" in out and len(olds()) == 4, out)
    sh("mount -T {0}/etc/fstab {0}/usr/local/cuda-10.2".format(R))
    code, out = tool("--finish")
    check("finish deletes the originals", code == 0 and not olds() and os.path.exists(H + "/small/in/big.bin") and os.path.getsize(H + "/abs") == 120 * 1048576, out)

    # a reboot, as fstab has it
    sh("umount '{0}/my proj' {1}/usr/local/cuda-10.2".format(H, R))
    check("without the SSD there is a note", os.listdir(H + "/my proj") == ["SSD-NOT-MOUNTED.txt"])
    write(H + "/my proj/written", 110)
    code, out = tool()
    check("a folder that belongs on the SSD is never moved over its copy", "my proj" not in out.split("Other big")[0], out)
    os.remove(H + "/my proj/written")
    r = sh("mount -T {0}/etc/fstab '{1}/my proj' && mount -T {0}/etc/fstab {0}/usr/local/cuda-10.2".format(R, H))
    check("fstab mounts it again", r.returncode == 0 and os.path.exists(H + "/my proj/hard"), r.stdout)

    holder.kill()
    holder.wait()
    # power cut after the rename
    os.rename(H + "/busy", H + "/busy.before-ssd")
    os.mkdir(H + "/busy")
    open(H + "/busy/SSD-NOT-MOUNTED.txt", "w").close()
    code, out = tool("--go")
    check("a cut short move is undone and done again", code == 0 and "Undoing" in out and os.path.ismount(H + "/busy")
          and os.path.getsize(H + "/busy/data") == 101 * 1048576, out)
    write(H + "/linked/a", 101)
    write(H + "/linked/b", 101)
    os.link(H + "/linked/a", H + "/twin")
    code, out = tool("--go")
    check("hard links out of a folder are not broken", "hard links" in out and os.stat(H + "/twin").st_nlink == 2, out)
    code, out = tool("--go")
    check("running it again is harmless", code == 0 and os.path.exists(H + "/my proj/hard"))
finally:
    for m in sorted([l.split()[1].replace("\\040", " ") for l in open("/proc/mounts") if T in l.split()[1]], key=len, reverse=True):
        subprocess.call(["umount", m])
    if not any(T in l for l in open("/proc/mounts")):
        shutil.rmtree(T, ignore_errors=True)
print("RESULT %d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
