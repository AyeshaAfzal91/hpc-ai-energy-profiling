#!/bin/bash
# Re-score every method at the nearest measured clock instead of interpolating between clocks (Table III footnote).
# Copies this folder, patches core.regret to snap the chosen clock to the measured grid, and reruns step3, step6, step8.
set -e
SRC=$(cd "$(dirname "$0")" && pwd); DST=${1:-/tmp/snap/analysis}
rm -rf "$DST"; mkdir -p "$DST"; cp -r "$SRC"/. "$DST"
grep -l "." "$DST"/*.py | xargs sed -i "s#.#$DST#g"
python3 - "$DST/core.py" <<'PY'
import sys; p=sys.argv[1]; s=open(p).read()
s=s.replace("def regret(f,E,x): return interp_E(f,E,x)/E.min()-1",
"def regret(f,E,x):\n    x=float(np.clip(x,np.min(f),np.max(f))); x=float(np.asarray(f)[np.argmin(np.abs(np.asarray(f)-x))])\n    return interp_E(f,E,x)/E.min()-1")
open(p,'w').write(s)
PY
cd "$DST"; python3 step3.py >/dev/null; python3 step6.py >/dev/null; python3 step8.py >/dev/null
echo "snapped results in $DST/numbers*.json"
