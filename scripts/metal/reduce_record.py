"""Reduce a window_ab.sh run directory to what a published record keeps.

    python3 scripts/metal/reduce_record.py <run-dir>

host.txt and host-end.txt become machine.txt and machine-end.txt: OS, Xcode and Metal
versions, machine model, memory, chip, load average, thermal and power state, the frames
tree hash, the run settings and each arm's build.txt. Process lists, environment, user
and path details are dropped, and the raw files are deleted.
"""
import re
import sys
from pathlib import Path

KEEP = re.compile(r"^(ProductName|ProductVersion|BuildVersion|Darwin|Xcode|Build version|Apple metal|"
                  r"hw\.model|hw\.memsize|machdep\.cpu\.brand_string|vm\.loadavg|"
                  r"Note: No thermal|CPU_Speed_Limit|.*thermal level|frames tree sha256|lanes=|"
                  r"== |build: |source: |patch: |Apple clang|shaders: |tools: |[0-9a-f]{64}  \S+$|"
                  r"\s*(lowpowermode|powermode|Connected|Charging|Wattage|AC Power|Battery Power|"
                  r"Chipset Model|Total Number of Cores|Metal Support)\b)")
PATHS = re.compile(r"(lock|frames)=\S+")


def reduce(src, dst):
    out = []
    for line in src.read_text().splitlines():
        if line.startswith(("Sun ", "Mon ", "Tue ", "Wed ", "Thu ", "Fri ", "Sat ")) and "UTC" in line:
            out.append(line)
            continue
        if not KEEP.match(line):
            continue
        line = PATHS.sub(lambda m: f"{m.group(1)}=<{m.group(1)}>", line)
        line = re.sub(r"^([0-9a-f]{64})  \S*/([^/\s]+)$", r"\1  \2", line)
        out.append(line.strip() if line.strip().startswith(("lowpowermode", "Chipset", "Total", "Metal")) else line)
    dst.write_text("\n".join(out) + "\n")
    src.unlink()


def main(run):
    run = Path(run)
    for name, new in (("host.txt", "machine.txt"), ("host-end.txt", "machine-end.txt")):
        if (run / name).exists():
            reduce(run / name, run / new)
    load = run / "load.txt"
    if load.exists():
        load.write_text("".join(l for l in load.open() if "users" in l or "load" in l
                                or l.startswith(("Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"))
                                or "thermal" in l.lower() or "CPU_" in l))


if __name__ == "__main__":
    main(sys.argv[1])
