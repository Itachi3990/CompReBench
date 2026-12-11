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

PATTERNS = [
    # 157.2s 11 name | level 50% | 500/9604 matches | win 85.20% | draw 0.00% | loss 14.80%
    re.compile(
        r"^\d+(\.\d+)?s \d+ .+ \| level \d+% \| \d+/\d+ matches"
        r" \| win \d+(\.\d+)?% \| draw \d+(\.\d+)?% \| loss \d+(\.\d+)?%$"
    ),
    # 666.7s 12 name | evaluator 50% | 1000/12736 matches | W 66.3%  D 33.7%  L 0.0%
    re.compile(
        r"^\d+(\.\d+)?s \d+ .+ \| evaluator \d+% \| \d+/\d+ matches"
        r" \| W \d+(\.\d+)?%\s+D \d+(\.\d+)?%\s+L \d+(\.\d+)?%(\s+\(level complete\))?$"
    ),
]

kept = 0
with open(SRC, "r", errors="replace", newline="") as f:
    content = f.read()

# Files contain \r\r\n and bare \r; split on any of them.
lines = re.split(r"[\r\n]+", content)

with open(DST, "w") as out:
    for line in lines:
        line = line.strip()
        if any(p.match(line) for p in PATTERNS):
            out.write(line + "\n")
            kept += 1

print(f"Kept {kept} of {len(lines)} lines -> {DST}")
