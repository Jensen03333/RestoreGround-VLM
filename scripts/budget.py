"""Guard the project's foreground process against the user's actual rental rate and start time."""
import argparse
import datetime as dt
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

FILE = Path("runs/cloud/budget.json")


def finite(value):
    result = float(value)
    if not math.isfinite(result):
        raise argparse.ArgumentTypeError("Expected a finite number")
    return result


def remaining(cfg, at):
    elapsed = max(0, at - cfg["start_timestamp"])
    return (cfg["cap_rmb"]-cfg["reserve_rmb"])*3600/cfg["hourly_rmb"]-elapsed


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="action",required=True)
    init=sub.add_parser("init")
    init.add_argument("--hourly-rmb",required=True,type=finite)
    init.add_argument("--cap-rmb",type=finite,default=50)
    init.add_argument("--reserve-rmb",type=finite,default=2)
    init.add_argument("--billing-start",required=True,help="Actual instance start, ISO-8601 with timezone")
    sub.add_parser("status")
    run=sub.add_parser("run")
    run.add_argument("cmd",nargs=argparse.REMAINDER)
    a=ap.parse_args()
    if a.action=="init":
        start=dt.datetime.fromisoformat(a.billing_start)
        if start.tzinfo is None or start.timestamp()>time.time()+10:
            ap.error("Billing start must include timezone and cannot be in the future")
        if not (a.hourly_rmb>0 and 0<=a.reserve_rmb<a.cap_rmb<=100):
            ap.error("Check price, reserve and cap (project maximum 100 RMB)")
        cfg=dict(hourly_rmb=a.hourly_rmb,cap_rmb=a.cap_rmb,reserve_rmb=a.reserve_rmb,start_timestamp=start.timestamp())
        if FILE.exists() and json.loads(FILE.read_text())!=cfg:
            ap.error("Budget already initialized with different terms; check the existing instance ledger")
        FILE.parent.mkdir(parents=True,exist_ok=True)
        FILE.write_text(json.dumps(cfg),encoding="utf-8")
    if not FILE.exists():
        ap.error("Initialize the budget with the platform's real billing start and price first")
    cfg=json.loads(FILE.read_text(encoding="utf-8"))
    left=remaining(cfg,time.time())
    print(f"Remaining compute allowance {max(0,left)/3600:.2f} h at {cfg['hourly_rmb']} RMB/h",flush=True)
    if a.action!="run":
        return
    if not a.cmd or left<=0:
        ap.error("No command or budget exhausted; stop the instance in its console")
    cmd=a.cmd[1:] if a.cmd[0]=="--" else a.cmd
    child=subprocess.Popen(cmd,start_new_session=(os.name=="posix"))
    tracked = "restoreground.training" in cmd or "restoreground.inference" in cmd
    last_progress = time.time()
    next_check = last_progress
    def stop():
        if child.poll() is None:
            if os.name=="posix":
                os.killpg(child.pid,signal.SIGINT)
            else:
                child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                if os.name=="posix": os.killpg(child.pid,signal.SIGTERM)
                else: child.kill()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if os.name=="posix": os.killpg(child.pid,signal.SIGKILL)
                    else: child.kill()
                    child.wait()
    try:
        while child.poll() is None:
            if remaining(cfg,time.time())<=0:
                print("BUDGET STOP. Save outputs and power off the rental in the platform console.",flush=True)
                stop()
                raise SystemExit(75)
            if tracked and time.time()>=next_check:
                stage = "training" if "restoreground.training" in cmd else "inference"
                root = Path("runs")/stage
                for pattern in ("loss.jsonl","events.jsonl","progress.jsonl","predictions.sqlite"):
                    for file in root.rglob(pattern):
                        last_progress=max(last_progress,file.stat().st_mtime)
                next_check=time.time()+20
                if time.time()-last_progress>1200:
                    print("STALL STOP: no training or prediction writes for 20 minutes. Inspect the GPU and the last checkpoint.",flush=True)
                    stop()
                    raise SystemExit(76)
            time.sleep(min(5,max(.1,remaining(cfg,time.time()))))
    finally:
        stop()
    raise SystemExit(child.returncode)


if __name__=="__main__":
    main()
