#!/usr/bin/env sh
# Usage: sh scripts/set_demo_url.sh https://your-app.onrender.com
# Adds a "Live demo" line to README.md after deployment.
set -e
[ -n "$1" ] || { echo "usage: sh scripts/set_demo_url.sh <url>"; exit 1; }
python3 - "$1" <<'PY'
import sys
url = sys.argv[1].rstrip("/")
p = "README.md"
s = open(p).read()
marker = "**Run it locally:**"
line = f"**Live demo:** {url} (free tier: first load can take 30-60 s)\n\n"
if "**Live demo:**" in s:
    import re
    s = re.sub(r"\*\*Live demo:\*\*.*\n\n", line, s, count=1)
else:
    s = s.replace(marker, line + marker, 1)
open(p, "w").write(s)
print("README updated with", url)
PY
