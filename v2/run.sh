#!/usr/bin/env bash
# Launch Flash-Next v2 from a ServeProfile JSON (supports --dry-run, --profile, and --set key=val).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILE="${SCRIPT_DIR}/profiles/tp2pp2-3090.json"
DRY_RUN=0
ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --profile) PROFILE="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

exec python3 - "$PROFILE" "$DRY_RUN" "${ARGS[@]}" <<'PY'
import json, os, shlex, subprocess, sys

profile, dry_run = sys.argv[1], sys.argv[2] == "1"
extra = sys.argv[3:]
rendered = json.loads(subprocess.check_output(
    [sys.executable, "-m", "flash_next.profile", "--profile", profile, *extra], text=True
))
env = {**os.environ, **{k: str(v) for k, v in rendered["env"].items()}}
argv = [str(a) for a in rendered["argv"]]
if dry_run:
    for k, v in rendered["env"].items():
        print(f"export {k}={shlex.quote(str(v))}")
    print("exec", " ".join(shlex.quote(a) for a in argv))
    sys.exit(0)
os.execvpe(argv[0], argv, env)
PY
