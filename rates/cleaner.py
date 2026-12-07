import re
import os
import sys

if len(sys.argv) < 2:
    sys.exit(f"usage: {sys.argv[0]} <input.log> [output.log]")
SRC = sys.argv[1]
if len(sys.argv) > 2:
    DST = sys.argv[2]
else:
    base, ext = os.path.splitext(SRC)
    DST = base + ".cleaned" + (ext or ".log")

PATTERN = re.compile(
    r"^\d+(\.\d+)?s \d+ .+ \| level \d+% \| \d+/\d+ matches"
    r" \| win \d+(\.\d+)?% \| draw \d+(\.\d+)?% \| loss \d+(\.\d+)?%$"
)

kept = 0
with open(SRC, "r", errors="replace", newline="") as f:
    content = f.read()

# Files contain \r\r\n and bare \r; split on any of them.
lines = re.split(r"[\r\n]+", content)

with open(DST, "w") as out:
    for line in lines:
        line = line.strip()
        if PATTERN.match(line):
            out.write(line + "\n")
            kept += 1

print(f"Kept {kept} of {len(lines)} lines -> {DST}")
