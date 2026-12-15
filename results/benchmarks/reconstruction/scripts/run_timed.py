#!/usr/bin/env python3
"""Run a command, record wall / CPU / peak RSS via os.wait4 into a JSON file.
usage: run_timed.py META.json LOG.txt -- cmd args..."""
import json, os, subprocess, sys, time

meta, log = sys.argv[1], sys.argv[2]
cmd = sys.argv[sys.argv.index("--") + 1:]
t0 = time.monotonic()
with open(log, "w") as f:
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    _, status, ru = os.wait4(p.pid, 0)
wall = time.monotonic() - t0
rec = {"command": cmd, "exit_code": os.waitstatus_to_exitcode(status), "wall_s": round(wall, 3),
       "user_cpu_s": round(ru.ru_utime, 3), "sys_cpu_s": round(ru.ru_stime, 3),
       "peak_rss_mb": round(ru.ru_maxrss / 1024, 1), "started_unix": round(time.time() - wall, 1)}
os.makedirs(os.path.dirname(os.path.abspath(meta)), exist_ok=True)
json.dump(rec, open(meta, "w"), indent=1)
print(json.dumps(rec))
sys.exit(rec["exit_code"])
