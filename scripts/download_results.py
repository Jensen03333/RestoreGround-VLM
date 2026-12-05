"""Download verified Results stages over OpenSSH. Local Python needs only the standard library."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import time

from result_bundle import LIMIT, STAGES, atomic_bytes, checksum, json_bytes, read, read_index, require_space, unpack, verify_files


def remote_path(value):
    p=PurePosixPath(value)
    if not p.is_absolute() or ".." in p.parts or any(c in value for c in '"\r\n\0*?[]\\'):
        raise ValueError("Use an absolute remote project path without wildcards or control characters")
    return p


@contextmanager
def destination_lock(root):
    directory=root.parent/".results-download"
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/(root.name+".lock")).open("a+b") as lock:
        if os.name=="nt":
            import msvcrt
            if lock.tell()==0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_LOCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        yield


def fetch_verified_archive(part, remote, receipt, options, host):
    if any(c in part.as_posix() for c in '"\r\n\0'):
        raise ValueError("Invalid local transfer path")
    size=receipt["archive_bytes"]
    for attempt in range(2):
        existing=part.stat().st_size if part.is_file() else 0
        if attempt or existing>size:
            # The cache path includes the expected archive digest and only holds this transfer.
            with part.open("wb"):
                pass
            existing=0
        if existing!=size:
            action="reget" if existing else "get"
            batch=f'{action} "{remote}" "{part.as_posix()}"\n'
            subprocess.run(["sftp","-b","-",*options,host],input=batch.encode("utf-8"),check=True)
        if part.stat().st_size==size and checksum(part)==receipt["sha256"]:
            return
    raise ValueError("Remote and local archive checksums differ after a fresh download")


def connection(args):
    cfg=["-F",str(args.ssh_config.resolve())] if args.ssh_config else []
    return [*cfg,"-o","BatchMode=yes","-o","ConnectTimeout=10"]


def call_exporter(args, *arguments):
    project=remote_path(args.remote_project)
    command="cd "+shlex.quote(str(project))+" && "+shlex.join([args.remote_python,"scripts/result_bundle.py",*arguments])
    response=subprocess.run(["ssh",*connection(args),args.host,command],stdout=subprocess.PIPE,check=True)
    return json.loads(response.stdout)


def get_stage(stage,args):
    root=args.results.resolve()
    receipts=root/"provenance/transfers"
    saved=receipts/(stage+".json")
    if saved.is_file():
        record=read(saved)
        if record["receipt"]["stage"]!=stage or record["receipt"]["files"]!=len(record["files"]):
            raise ValueError(f"Invalid saved transfer receipt: {stage}")
        verify_files(root, record["files"])
        print(f"{stage} already verified, skipped network transfer",flush=True)
        return record["receipt"]

    project=remote_path(args.remote_project)
    archives=project.parent/"result-exports"
    options=connection(args)
    receipt=call_exporter(args,"stage",stage,"--archives",str(archives),"--limit-bytes",str(args.limit_bytes))
    if receipt["stage"]!=stage or receipt["archive"]!=stage+".zip" or not 0<receipt["archive_bytes"]<=args.limit_bytes:
        raise ValueError("Invalid remote stage receipt")
    if not 0<receipt["content_bytes"]<=args.limit_bytes:
        raise ValueError("Invalid remote unpacked size")

    previous=[read(p)["receipt"] for p in receipts.glob("*.json")]
    total_wire=sum(r["archive_bytes"] for r in previous)+receipt["archive_bytes"]
    current_size=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) if root.exists() else 0
    if total_wire>args.limit_bytes or current_size+receipt["content_bytes"]>args.limit_bytes:
        raise ValueError("Cumulative Results transfer or local content would exceed the configured size limit")
    cache=(args.cache or root.parent/".results-download").resolve()
    if root==cache or root in cache.parents:
        raise ValueError("Keep transfer scratch space outside Results")
    free=require_space(root,receipt["archive_bytes"]+receipt["content_bytes"]+2_000_000)
    require_space(cache,receipt["archive_bytes"]+2_000_000)
    print(f"{stage}: {receipt['archive_bytes']:,} bytes to download, {receipt['content_bytes']:,} bytes unpacked, {free:,} bytes free",flush=True)
    cache.mkdir(parents=True,exist_ok=True)
    digest=receipt["sha256"]
    if len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Malformed remote archive digest")
    part=cache/(stage+"-"+digest[:16]+".zip.part")
    fetch_verified_archive(part,archives/receipt["archive"],receipt,options,args.host)
    manifest=read_index(part,args.limit_bytes)
    if manifest["stage"]!=stage or len(manifest["files"])!=receipt["files"]:
        raise ValueError("Stage manifest does not match its receipt")
    unpack(part,root,args.limit_bytes)
    atomic_bytes(saved,json_bytes({"receipt":receipt,"free_before_transfer_bytes":free,"files":manifest["files"]}))
    part.unlink()
    print(f"Verified {stage}: {receipt['files']} files. Cloud originals retained.",flush=True)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host",required=True,help="SSH hostname or configured alias")
    p.add_argument("--ssh-config",type=Path)
    p.add_argument("--remote-project",required=True,help="Absolute uploaded repo directory")
    p.add_argument("--remote-python",default="python3",help="Remote Python 3.11+ executable")
    p.add_argument("--results",type=Path,default=Path("Results"))
    p.add_argument("--cache",type=Path)
    p.add_argument("--limit-bytes",type=int,default=LIMIT)
    p.add_argument("--watch",action="store_true",help="Collect each requested stage once the remote run finishes it")
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--stage",choices=STAGES)
    g.add_argument("--all",action="store_true")
    a=p.parse_args()
    if not 0<a.limit_bytes<=LIMIT or a.host.startswith("-") or any(c.isspace() for c in a.host):
        p.error("Invalid byte limit or SSH destination")
    stages=list(STAGES if a.all else [a.stage])
    if not a.watch:
        with destination_lock(a.results.resolve()):
            for stage in stages:
                get_stage(stage,a)
        return
    with destination_lock(a.results.resolve()):
        for stage in list(stages):
            if (a.results/"provenance/transfers"/(stage+".json")).is_file():
                get_stage(stage,a)
                stages.remove(stage)
    while stages:
        ready=set(call_exporter(a,"status")["ready"])
        for s in list(stages):
            if s in ready or (a.results/"provenance/transfers"/(s+".json")).is_file():
                with destination_lock(a.results.resolve()):
                    get_stage(s,a)
                stages.remove(s)
        if stages:
            time.sleep(45)


if __name__=="__main__":
    main()
