"""Run the recovery test in shards of 25 replicates, at most MAXJOBS at a time (memory-bound)."""
import os
import subprocess
import sys
import time

MAXJOBS = int(os.environ.get("MAXJOBS", 5))
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "..", "work")
queue = [(s, s + 25) for s in range(0, 200, 25)]
running = []
while queue or running:
    running = [(p, s) for p, s in running if p.poll() is None]
    while queue and len(running) < MAXJOBS:
        a, b = queue.pop(0)
        env = dict(os.environ, REP0=str(a), REP1=str(b))
        log = open(os.path.join(WORK, f"log_recovery_{a:03d}.txt"), "w")
        p = subprocess.Popen([sys.executable, "-u", "06_recovery_test.py"], cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
        running.append((p, a))
        print("started shard", a, b, flush=True)
    time.sleep(30)
print("all shards finished", flush=True)
