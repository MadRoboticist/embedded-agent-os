#!/usr/bin/env python3
"""
Move big folders from the TX1's internal disk to the SSD without changing any path.

  sudo python3 jetson-native/move_to_ssd.py            show what would move. Changes nothing
  sudo python3 jetson-native/move_to_ssd.py --go       copy, switch over, check all links. Deletes nothing
  sudo python3 jetson-native/move_to_ssd.py --check    test the links and copies again. Changes nothing
  sudo python3 jetson-native/move_to_ssd.py --finish   check again, then delete the originals
  sudo python3 jetson-native/move_to_ssd.py --undo     or put the originals back

Each folder is copied to /mnt/ssd/moved/<same path>, compared byte by byte, and mounted at its old
path (a bind mount, kept across reboots in /etc/fstab). Programs, relative links and absolute links
see the same paths as before. Big single files become symbolic links. The original stays next to it
as <name>.before-ssd. Every link that worked before must lead to the same place afterwards; if one
does not, --finish refuses to delete anything. If the power fails half way, run --go again.

Moved: big folders in /home, CUDA, /opt (not the parts used at boot) and static libraries.
Not moved: anything the system needs to start, and anything a program has open.

Python 3.6 compatible, needs only what Ubuntu has.
"""
import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import time

ROOT = os.environ.get("MOVE_TEST_ROOT", "")     # tests only
MIN_MB = 100
KEEP_FREE_MB = 5000             # on the SSD
OLD = ".before-ssd"
NOTE = "SSD-NOT-MOUNTED.txt"
HOME_STAYS = (".ssh", ".gnupg", ".config", ".dbus", ".cups")
MB = 1048576.0


class Skip(Exception):
    pass


def run(*cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", "replace").strip()
    if p.returncode:
        raise Skip("%s failed: %s" % (cmd[0], text[-300:]))
    return text


def esc(path):
    return path.replace("\\", "\\134").replace(" ", "\\040").replace("\t", "\\011")


def unesc(path):
    return path.replace("\\040", " ").replace("\\011", "\t").replace("\\134", "\\")


def mounts():
    """{mount point: (source, type, options)}, the last mount wins."""
    with open("/proc/mounts") as f:
        rows = [line.split() for line in f]
    return dict((unesc(r[1]), (unesc(r[0]), r[2], r[3].split(","))) for r in rows)


def fstab():
    try:
        with open(ROOT + "/etc/fstab") as f:
            return f.read()
    except IOError:
        return ""


def in_fstab(path):
    rows = [line.split() for line in fstab().splitlines() if line.strip() and not line.strip().startswith("#")]
    return any(len(r) > 1 and unesc(r[1]) == path for r in rows)


def add_fstab(line):
    path, text = ROOT + "/etc/fstab", fstab()
    if text and not os.path.exists(path + OLD):
        shutil.copy2(path, path + OLD)
    with open(path + ".new", "w") as f:
        f.write(text + ("" if not text or text.endswith("\n") else "\n") + line + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.chmod(path + ".new", 0o644)
    os.rename(path + ".new", path)


def drop_fstab(path):
    keep = [l for l in fstab().splitlines(True) if l.strip().startswith("#") or len(l.split()) < 2 or unesc(l.split()[1]) != path]
    with open(ROOT + "/etc/fstab.new", "w") as f:
        f.writelines(keep)
    os.chmod(ROOT + "/etc/fstab.new", 0o644)
    os.rename(ROOT + "/etc/fstab.new", ROOT + "/etc/fstab")


# ----------------------------------------------------------------- looking

def scan(view):
    """Sizes of all folders and big files on the internal disk, and its symbolic links.
    view is a second mount of the disk, which also shows what other mounts hide."""
    sizes, links, seen = {}, [], set()

    def walk(d, rel):
        total = 0
        try:
            entries = list(os.scandir(d))
        except OSError:
            return 0
        for e in entries:
            name = rel + "/" + e.name
            try:
                st = e.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode):
                links.append(name)
            elif stat.S_ISDIR(st.st_mode):
                total += walk(e.path, name)
                continue
            if st.st_nlink > 1:
                if st.st_ino in seen:
                    continue
                seen.add(st.st_ino)
            size = st.st_blocks * 512
            if size > 20 * MB:
                sizes[name] = size
            total += size
        sizes[rel or "/"] = total
        return total

    walk(view, "")
    return sizes, links


def candidates(sizes, hidden):
    """[(path, size)] that is safe to move, biggest first."""
    out = []

    def children(d):
        try:
            return [d.rstrip("/") + "/" + n for n in sorted(os.listdir(ROOT + d))]
        except OSError:
            return []

    def consider(p, least=MIN_MB):
        full = ROOT + p
        if sizes.get(p, 0) >= least * MB and not os.path.islink(full) and not p.endswith(OLD) \
                and not any(p == h or p.startswith(h + "/") for h in hidden) and not in_fstab(full):
            out.append((p, sizes[p]))

    for home in children("/home"):
        for p in children(home):
            if os.path.basename(p) not in HOME_STAYS:
                consider(p)
    for p in children("/opt"):
        if p != "/opt/nvidia":
            consider(p)
    for p in children("/opt/nvidia"):
        if not os.path.basename(p).startswith("l4t"):       # used at boot
            consider(p)
    for p in children("/usr/local"):
        if os.path.basename(p).startswith("cuda"):
            consider(p)
    for p in children("/usr/lib/aarch64-linux-gnu"):
        if p.endswith(".a") and os.path.isfile(ROOT + p):   # only used by compilers
            consider(p, 20)
    return sorted(out, key=lambda x: -x[1])


def users_of(path):
    """Names of programs that have something under path open."""
    found = set()
    inside = lambda p: p == path or p.startswith(path + "/")
    for pid in [p for p in os.listdir("/proc") if p.isdigit() and int(p) != os.getpid()]:
        base = "/proc/" + pid
        try:
            used = [os.readlink(base + "/" + x) for x in ("cwd", "exe")]
        except OSError:
            used = []
        try:
            for fd in os.listdir(base + "/fd"):
                try:
                    used.append(os.readlink(base + "/fd/" + fd))
                except OSError:
                    pass
            with open(base + "/maps") as f:
                used += [line.split(None, 5)[5].rstrip("\n") for line in f if "/" in line]
            if any(inside(u) for u in used):
                with open(base + "/comm") as f:
                    found.add("%s (%s)" % (f.read().strip(), pid))
        except (OSError, IOError, IndexError):
            continue
    return sorted(found)


# ----------------------------------------------------------------- comparing

def same_bytes(a, b):
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(4194304), fb.read(4194304)
            if x != y:
                return False
            if not x:
                return True


def compare(a, b):
    """Raise Skip unless b is a complete copy of a. Also finds hard links that lead out of a."""
    inodes = {}

    def check(x, y):
        s, t = os.lstat(x), os.lstat(y)
        if (s.st_mode, s.st_uid, s.st_gid) != (t.st_mode, t.st_uid, t.st_gid):
            raise Skip("the copy of %s has different permissions" % x)
        if stat.S_ISLNK(s.st_mode):
            if os.readlink(x) != os.readlink(y):
                raise Skip("the link %s was not copied right" % x)
        elif stat.S_ISREG(s.st_mode):
            if s.st_nlink > 1:
                n, twin = inodes.get(s.st_ino, (0, t.st_ino))
                if twin != t.st_ino:
                    raise Skip("the hard link %s was not copied right" % x)
                inodes[s.st_ino] = (n + 1, twin)
                if n:
                    return
            if s.st_size != t.st_size or int(s.st_mtime) != int(t.st_mtime) or not same_bytes(x, y):
                raise Skip("%s changed while it was copied" % x)
        elif stat.S_ISDIR(s.st_mode):
            names = sorted(os.listdir(x))
            if names != sorted(os.listdir(y)):
                raise Skip("%s changed while it was copied" % x)
            for n in names:
                check(x + "/" + n, y + "/" + n)

    try:
        check(a, b)
    except OSError as e:
        raise Skip("could not compare: %s" % e)


def hard_links_out(path):
    count, need = {}, {}
    for d, _, files in os.walk(path):
        for f in files:
            st = os.lstat(os.path.join(d, f))
            if st.st_nlink > 1:
                count[st.st_ino] = count.get(st.st_ino, 0) + 1
                need[st.st_ino] = st.st_nlink
    return any(count[i] != need[i] for i in count)


# ----------------------------------------------------------------- moving

def copy(full, dest):
    if os.path.lexists(dest):
        raise Skip("%s already exists. Look at what it is first" % dest)
    partial = dest + ".partial"
    if os.path.isdir(partial) and not os.path.islink(partial):
        shutil.rmtree(partial)
    elif os.path.lexists(partial):
        os.remove(partial)
    os.makedirs(os.path.dirname(dest), 0o755, exist_ok=True)
    try:
        run("cp", "-a", "-x", "-T", full, partial)
        os.sync()
        try:
            with open("/proc/sys/vm/drop_caches", "w") as f:
                f.write("1")            # so that the comparison reads the disk
        except (OSError, IOError):
            pass
        print("      comparing...")
        compare(full, partial)
    except Skip:
        if os.path.isdir(partial):
            shutil.rmtree(partial, ignore_errors=True)
        elif os.path.exists(partial):
            os.remove(partial)
        raise
    os.rename(partial, dest)


def check_unused(full):
    busy = users_of(full)
    if busy:
        raise Skip("in use by %s. Close that and run this again" % ", ".join(busy[:5]))


def move_file(full, dest):
    if os.lstat(full).st_nlink > 1:
        raise Skip("it has hard links elsewhere, which a move would break")
    copy(full, dest)
    os.symlink(dest, full + ".link")
    os.rename(full, full + OLD)
    os.rename(full + ".link", full)


def move_dir(full, dest, ssd):
    if hard_links_out(full):
        raise Skip("it has hard links to files elsewhere, which a move would break")
    copy(full, dest)
    try:
        check_unused(full)
    except Skip:
        shutil.rmtree(dest)
        raise
    st = os.lstat(full)
    os.rename(full, full + OLD)
    try:
        os.mkdir(full)
        os.chown(full, st.st_uid, st.st_gid)
        os.chmod(full, stat.S_IMODE(st.st_mode))
        with open(full + "/" + NOTE, "w") as f:
            f.write("This folder is on the SSD, in %s.\nYou see this file because the SSD is not mounted.\n" % dest)
        add_fstab("%s %s none bind,nofail,x-systemd.requires-mounts-for=%s,x-gvfs-hide 0 0" % (esc(dest), esc(full), esc(ssd)))
        run("mount", "-T", ROOT + "/etc/fstab", full)       # the same line that is used at boot
        if not on_ssd(full):
            raise Skip("the mount does not show the copy")
    except (Skip, OSError, IOError) as e:
        put_back(full)
        shutil.rmtree(dest, ignore_errors=True)
        raise Skip("%s. Put back as it was" % e)
    os.sync()


def dest_of(full):
    return SSD_DIR + full[len(ROOT):]


def on_ssd(full):
    """Is the copy on the SSD what one sees at this path, now and after a reboot?"""
    dest = dest_of(full)
    if os.path.islink(full):
        return os.readlink(full) == dest and os.path.isfile(dest)
    if not os.path.isdir(dest) or not os.path.isdir(full):
        return False
    a, b = os.stat(full), os.stat(dest)
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino) and in_fstab(full)


def put_back(full):
    if os.path.islink(full):
        os.remove(full)
    if full in mounts():
        run("umount", full)
    if in_fstab(full):
        drop_fstab(full)
    if os.path.isdir(full):
        if os.path.exists(full + "/" + NOTE):
            os.remove(full + "/" + NOTE)
        os.rmdir(full)                  # fails if anything else is in there
    os.rename(full + OLD, full)


def kept():
    """Paths whose original is still on the internal disk."""
    places = ["/opt", "/opt/nvidia", "/usr/local", "/usr/lib/aarch64-linux-gnu"] + \
        ["/home/" + n for n in (os.listdir(ROOT + "/home") if os.path.isdir(ROOT + "/home") else [])]
    return [ROOT + d + "/" + n[:-len(OLD)] for d in places if os.path.isdir(ROOT + d)
            for n in sorted(os.listdir(ROOT + d)) if n.endswith(OLD)]


def recover():
    """Undo a move that was cut short."""
    for full in kept():
        if on_ssd(full):
            continue
        if in_fstab(full) and full not in mounts():
            sys.exit("%s should be on the SSD but is not mounted. Run: sudo mount -a   and try again." % full)
        print("Undoing an earlier, unfinished move of %s" % full)
        put_back(full)
        dest = dest_of(full)
        if os.path.isdir(dest):
            shutil.rmtree(dest)
        elif os.path.exists(dest):
            os.remove(dest)


# ----------------------------------------------------------------- links

def known_links():
    try:
        with open(SSD_DIR + "/links.json") as f:
            return json.load(f)
    except (OSError, IOError, ValueError):
        return {}


def note_links(links):
    """{link: [its text, where it leads]} for the links that work. Remembered until --finish."""
    path = SSD_DIR + "/links.json"
    known = known_links()
    for l in links:
        if os.path.exists(l):
            known.setdefault(l, [os.readlink(l), os.path.realpath(l)])
    with open(path, "w") as f:
        json.dump(known, f)
    return known


def broken_links(known, strict):
    """[(link, problem)]. strict: links that are gone or were changed count too."""
    bad = []
    moved = kept()
    for l, (text, real) in sorted(known.items()):
        if not os.path.islink(l) or os.readlink(l) != text:
            if strict and not any(l == m for m in moved):
                bad.append((l, "changed"))
            continue
        if not os.path.exists(l):
            bad.append((l, "leads nowhere"))
            continue
        now = os.path.realpath(l)
        if now != real and now != dest_of(real) and any(real == m or real.startswith(m + "/") for m in moved):
            bad.append((l, "leads to %s instead of %s" % (now, real)))
    return bad


def report_links(known, strict):
    bad = broken_links(known, strict)
    print("\nLinks: %d checked, %d broken." % (len(known), len(bad)))
    for l, why in bad[:20]:
        print("  BROKEN  %s: %s" % (l, why))
    return bad


def differences(a, b):
    """(files compared, [what differs in b])"""
    count, diff = 0, []
    for d, dirs, files in os.walk(a):
        for n in dirs + files:
            x = os.path.join(d, n)
            y = b + x[len(a):]
            try:
                s, t = os.lstat(x), os.lstat(y)
                same = s.st_mode == t.st_mode and (s.st_uid, s.st_gid) == (t.st_uid, t.st_gid)
                if stat.S_ISLNK(s.st_mode):
                    same = same and os.readlink(x) == os.readlink(y)
                elif stat.S_ISREG(s.st_mode):
                    count += 1
                    same = same and s.st_size == t.st_size and same_bytes(x, y)
            except OSError:
                same = False
            if not same:
                diff.append(y)
    return count, diff


def check(ssd):
    """Test everything again without changing anything. Returns the exit code."""
    moved = kept()
    if not moved:
        sys.exit("Nothing is waiting for --finish, so there is nothing to compare with.")
    ssd_dev = os.stat(ssd).st_dev
    problems = 0
    print("1. Folders: is the SSD what you see at the old path?")
    for p in moved:
        good = on_ssd(p) and os.stat(p).st_dev == ssd_dev and os.lstat(p + OLD).st_dev != ssd_dev
        problems += not good
        print("  %s  %s" % ("OK  " if good else "FAIL", p))
    print("\n2. Links: does each one lead where it did before the move?")
    known = known_links()
    if not known:
        problems += 1
        print("  FAIL  the list of links made before the move is missing")
    problems += len(report_links(known, False))
    into = [l for l, (_, real) in known.items() if any(real == p or real.startswith(p + "/") for p in moved)]
    wrong = [l for l in into if os.path.exists(l) and os.stat(l).st_dev != ssd_dev]
    problems += len(wrong)
    print("  %d of them lead into the moved folders. %d land on the SSD, %d on another disk." %
          (len(into), len([l for l in into if os.path.exists(l)]) - len(wrong), len(wrong)))
    for l in wrong[:20]:
        print("  WRONG DISK  %s -> %s" % (l, os.path.realpath(l)))
    print("\n3. Files: is every byte the same as in the original? (a few minutes)")
    for p in moved:
        if os.path.isdir(p + OLD):
            count, diff = differences(p + OLD, p)
        else:
            count, diff = 1, [] if same_bytes(p + OLD, p) else [p]
        print("  %s  %s: %d files compared, %d differ" % ("OK  " if not diff else "LOOK", p, count, len(diff)))
        for d in diff[:10]:
            print("          " + d)
        if diff:
            print("        Normal for files a program has written since the move. Otherwise do not finish.")
    print("\nResult: %s" % ("%d PROBLEMS. Do not finish. To go back: --undo" % problems if problems else "folders and links are correct."))
    print("Nothing was changed.")
    return 1 if problems else 0


def finish():
    moved = kept()
    if not moved:
        sys.exit("There are no originals to delete. Run --go first.")
    wrong = [p for p in moved if not on_ssd(p)]
    for p in wrong:
        print("  NOT ON THE SSD  %s" % p)
    bad = report_links(known_links(), False)
    if wrong or bad:
        sys.exit("Nothing was deleted. To put the originals back: --undo")
    before = free_mb(ROOT or "/")
    for p in moved:
        print("Deleting the original of %s" % p)
        old = p + OLD
        if os.path.isdir(old) and not os.path.islink(old):
            shutil.rmtree(old)
        else:
            os.remove(old)
    os.remove(SSD_DIR + "/links.json")
    print("\nFreed %s. The internal disk now has %s free." % (gb((free_mb(ROOT or "/") - before) * MB), gb(free_mb(ROOT or "/") * MB)))
    return 0


def undo():
    code = 0
    for p in kept():
        dest = dest_of(p)
        try:
            if p in mounts():
                check_unused(p)
            put_back(p)
            if os.path.exists(dest):
                os.rename(dest, "%s.undone-%d" % (dest, time.time()))
            print("Put back: %s" % p)
        except (Skip, OSError) as e:
            code = 1
            print("NOT put back: %s: %s" % (p, e))
    print("The copies stay in %s, in case something changed in them since the move." % SSD_DIR)
    if not code and os.path.exists(SSD_DIR + "/links.json"):
        os.remove(SSD_DIR + "/links.json")
    return code


def free_mb(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / MB


def gb(n):
    return "%.1f GB" % (n / MB / 1024) if n >= 1000 * MB else "%d MB" % (n / MB)


SSD_DIR = ""


def main():
    global SSD_DIR
    ap = argparse.ArgumentParser(description="Move big folders to the SSD without changing any path.")
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--go", action="store_true", help="copy and switch over. Deletes nothing")
    what.add_argument("--check", action="store_true", help="test the links and copies again. Changes nothing")
    what.add_argument("--finish", action="store_true", help="check everything again, then delete the originals")
    what.add_argument("--undo", action="store_true", help="put the originals back")
    ap.add_argument("--ssd", default="/mnt/ssd")
    args = ap.parse_args()
    if os.geteuid() != 0:
        sys.exit("Run it with sudo.")
    ssd = os.path.realpath(args.ssd)
    SSD_DIR = ssd + "/moved"
    os.chdir("/")
    root = ROOT or "/"

    mnt = mounts()
    if ssd not in mnt:
        sys.exit("%s is not mounted." % ssd)
    source, kind, options = mnt[ssd]
    if kind not in ("ext4", "ext3", "xfs", "btrfs"):
        sys.exit("The SSD is formatted as %s, which can't keep Linux permissions and links. It needs ext4." % kind)
    bad = [o for o in options if o in ("noexec", "ro")]
    if bad:
        sys.exit("The SSD is mounted with %s, so programs would not run from it. Change that in /etc/fstab first." % ",".join(bad))
    if os.stat(ssd).st_dev == os.stat(root).st_dev:
        sys.exit("%s is on the internal disk, not on the SSD." % ssd)
    if args.check:
        return check(ssd)
    if args.finish:
        return finish()
    if args.undo:
        return undo()
    if args.go:
        recover()

    print("Looking at the internal disk (a minute or two)...")
    view = "/run/move-to-ssd-view"
    os.makedirs(view, exist_ok=True)
    run("mount", "--bind", root, view)
    try:
        sizes, links = scan(view)
    finally:
        run("umount", view)
        os.rmdir(view)
    print("Looking for links on the SSD...")
    links = [ROOT + l for l in links] + [ssd + l for l in scan(ssd)[1] if not l.startswith("/moved/")]
    hidden = [m[len(ROOT):] for m in mounts() if m != root and m.startswith(ROOT + "/")]
    todo = candidates(sizes, hidden)

    print("\nInternal disk: %s used, %d MB free.  SSD: %.0f GB free.\n" % (gb(sizes["/"]), free_mb(root), free_mb(ssd) / 1024))
    print("%s:" % ("Moving to the SSD" if args.go else "Would move to the SSD"))
    for p, size in todo:
        print("  %8s  %s" % (gb(size), p))
    print("  %8s  total" % gb(sum(s for _, s in todo)))

    shadow = [(h, sizes[h]) for h in hidden if sizes.get(h, 0) > 50 * MB]
    if shadow:
        print("\nHidden on the internal disk under something mounted on top (not touched):")
        for h, size in shadow:
            print("  %8s  %s" % (gb(size), h))
    originals = [(p, sizes.get(p, 0)) for p in (k[len(ROOT):] + OLD for k in kept())]
    if originals:
        print("\nAlready on the SSD, original not deleted yet (that is what --finish does):")
        for p, size in originals:
            print("  %8s  %s" % (gb(size), p[:-len(OLD)]))
    moving = [p for p, _ in todo + originals]
    rest = [(p, s) for p, s in sizes.items() if s > 300 * MB and p != "/" and p.count("/") <= 3 and
            not any(p == m or p.startswith(m + "/") or m.startswith(p + "/") for m in moving)]
    if rest:
        print("\nOther big things, which stay:")
        for p, size in sorted(rest, key=lambda x: -x[1])[:15]:
            print("  %8s  %s" % (gb(size), p))

    if not args.go:
        print("\nNothing was changed. To move: add --go")
        return 0
    if not todo:
        print("\nNothing more to move.")
        return 0

    if not in_fstab(ssd):
        uuid = run("blkid", "-s", "UUID", "-o", "value", source)
        if not uuid:
            sys.exit("The SSD is not in /etc/fstab and has no UUID, so it would be missing after a reboot.")
        add_fstab("UUID=%s %s %s defaults,nofail 0 2" % (uuid, esc(ssd), kind))
        print("\nAdded the SSD to /etc/fstab, so it is mounted at every boot.")
    os.makedirs(SSD_DIR, 0o711, exist_ok=True)
    known, skipped = note_links(links), []
    for p, size in todo:
        full = ROOT + p
        print("\n%s (%s)" % (p, gb(size)))
        t0 = time.time()
        try:
            if free_mb(ssd) - size / MB < KEEP_FREE_MB:
                raise Skip("not enough room on the SSD")
            check_unused(full)
            print("      copying...")
            if os.path.isdir(full):
                move_dir(full, SSD_DIR + p, ssd)
            else:
                move_file(full, SSD_DIR + p)
            print("      done in %d s" % (time.time() - t0))
        except (Skip, OSError) as e:
            skipped.append(p)
            print("      SKIPPED, unchanged: %s" % e)
    subprocess.call(["systemctl", "daemon-reload"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) if shutil.which("systemctl") else None

    bad = report_links(known, True)
    if skipped:
        print("Skipped %d, see the reasons above." % len(skipped))
    print("\nNothing was deleted: the originals are still there, with %s added to their names." % OLD)
    if bad:
        print("Do NOT finish. Put everything back with: --undo")
        return 1
    print("Reboot, run this with --check, try everything, then free the space with: --finish   (or go back with: --undo)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
