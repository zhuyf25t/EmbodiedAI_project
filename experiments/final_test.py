"""Evaluate distinct final candidates and package one verified result archive per task/policy."""
import argparse
import itertools
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from evaluation.metrics import paired, save_success_plot
from evaluation.protocol import PROTOCOLS, independent, read_protocol
from evaluation.select import checkpoint_path
from evaluation.sweep import evaluate_checkpoint
from training.files import atomic_json, file_digest, read_json
from experiments.report import POLICIES, write_csv


def wilson(wins, n):
    z=1.959963984540054
    p=wins/n
    denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return max(0.,center-radius), min(1.,center+radius)


def check_same_weights(first, second):
    if first==second:
        return
    import torch
    def weights(path):
        saved=torch.load(path,map_location="cpu",weights_only=True)
        return saved.get("ema_model",saved["model"])
    left,right=weights(first),weights(second)
    if left.keys()!=right.keys() or any(not torch.equal(left[k],right[k]) for k in left):
        raise ValueError("Two candidates from the same epoch have different inference weights")


def finalize(out,task,policy,scratch):
    run=Path("output")/policy/out/task
    evaluation=Path("output/eval")/out
    target=evaluation/"final"/task/policy
    target.mkdir(parents=True,exist_ok=True)
    download=Path("output/downloads")/out
    download.mkdir(parents=True,exist_ok=True)
    protocol=read_protocol(PROTOCOLS/"sim_test.yaml")
    independent(read_protocol(PROTOCOLS/"sim_val.yaml"),protocol)
    runtime=read_json(run/"runtime.json")
    selected=read_json(run/"sim_val/selection.json")["rollout_best"]
    candidates=[("best_loss",runtime["best_epoch"]),("last",runtime["epoch"]),("rollout_best",selected["epoch"])]
    final=download/f"{policy}-{task}.zip"
    receipt=target/"package.json"
    sizes_ok=False
    if final.is_file() and receipt.is_file():
        saved=read_json(receipt)
        sizes_ok=(final.stat().st_size==saved["bytes"] and file_digest(final)==saved["sha256"]
                  and saved["protocol"]==protocol)
    tested={}
    rows=[]
    for kind,epoch in candidates:
        path=checkpoint_path(run,kind)
        if kind=="last":
            candidate=checkpoint_path(run,"every",epoch)
            check_same_weights(path,candidate)
            path=candidate
        if kind=="rollout_best" and file_digest(path)!=selected["checkpoint_sha256"]:
            raise ValueError("Selected validation checkpoint changed")
        folder=target/f"epoch_{epoch:03d}"
        folder.mkdir(exist_ok=True)
        part=folder/"episodes.zip"
        if epoch in tested:
            check_same_weights(tested[epoch],path)
        else:
            tested[epoch]=path
            if (not part.exists() and not sizes_ok) or not (folder/"summary.json").exists():
                with TemporaryDirectory(dir=scratch) as tmp:
                    raw=Path(tmp)
                    report=evaluate_checkpoint(path,task,protocol,raw)
                    if report["epoch"]!=epoch or report["policy"]!=policy:
                        raise ValueError("Final candidate identity mismatch")
                    if {p.name for p in raw.glob("*.json")}!={f"seed-{e['seed']}.json" for e in report["episodes"]}:
                        raise ValueError("Missing episode traces")
                    if {p.name for p in raw.glob("*.mp4")}!=set(report["videos"]) or len(report["videos"])!=protocol["video_seeds"]:
                        raise ValueError("Missing requested videos")
                    tmpzip=part.with_suffix(".partial")
                    with ZipFile(tmpzip,"w",compression=ZIP_DEFLATED,compresslevel=4) as archive:
                        for f in sorted(raw.iterdir()):
                            archive.write(f,f.name,compress_type=ZIP_STORED if f.suffix==".mp4" else ZIP_DEFLATED)
                    with ZipFile(tmpzip) as archive:
                        if archive.testzip() is not None:
                            raise OSError("Corrupted episode archive")
                    tmpzip.replace(part)
                    if task=="lift":
                        report["seed_subsets"]=[]
                        for start,end in ((1000,1099),(1100,1499)):
                            subset=[e for e in report["episodes"] if start<=e["seed"]<=end]
                            if subset:
                                wins=sum(e["success"] for e in subset)
                                report["seed_subsets"].append(dict(seed_start=start,seed_end=end,successes=wins,
                                                               total=len(subset),success_rate=wins/len(subset)))
                    save_success_plot(report,folder/"success_by_tick.png")
                    atomic_json(folder/"summary.json",report)
            else:
                report=read_json(folder/"summary.json")
                if report["checkpoint_sha256"]!=file_digest(path) or report["evaluation_protocol"]!=protocol:
                    raise ValueError("Existing final results are from a different experiment")
        report=read_json(folder/"summary.json")
        lo,hi=wilson(report["successes"],report["total"])
        rows.append(dict(task=task,policy=policy,checkpoint_kind=kind,epoch=epoch,successes=report["successes"],
                         total=report["total"],success_rate=report["success_rate"],wilson_95_low=lo,wilson_95_high=hi,
                         mean_success_ticks=report["mean_success_ticks"]))
    atomic_json(target/"candidates.json",rows)
    if not sizes_ok:
        pending=final.with_suffix(".partial")
        with ZipFile(pending,"w",compression=ZIP_DEFLATED) as archive:
            for f in sorted(run.rglob("*")):
                if f.is_file() and f.suffix in (".json",".csv"):
                    archive.write(f,"training/"+f.relative_to(run).as_posix())
            for f in sorted(target.rglob("*")):
                if f.is_file():
                    archive.write(f,"final/"+f.relative_to(target).as_posix(),compress_type=ZIP_STORED if f.suffix==".zip" else ZIP_DEFLATED)
            for f in sorted((evaluation/"reports"/task).glob(f"{policy}.*")):
                archive.write(f,"figures/"+f.name)
        with ZipFile(pending) as archive:
            if archive.testzip() is not None:
                raise OSError("Invalid final archive")
        pending.replace(final)
        atomic_json(receipt,dict(sha256=file_digest(final),bytes=final.stat().st_size,protocol=protocol))
    for epoch in tested:
        (target/f"epoch_{epoch:03d}"/"episodes.zip").unlink(missing_ok=True)
    tables=sorted((evaluation/"final").glob("*/*/candidates.json"))
    write_csv(evaluation/"final_table.csv",[row for t in tables for row in read_json(t)])
    if all((target.parent/p/"candidates.json").exists() for p in POLICIES):
        reports={}
        for p in POLICIES:
            chosen=read_json(target.parent/p/"candidates.json")
            for r in chosen:
                reports[(p,r["checkpoint_kind"])]=read_json(target.parent/p/f"epoch_{r['epoch']:03d}"/"summary.json")
        comparisons={}
        for a,b in itertools.combinations(reports,2):
            if a[0]==b[0] or a[1]==b[1]:
                comparisons[f"{a[0]}/{a[1]} vs {b[0]}/{b[1]}"]=paired(reports[a],reports[b])
        atomic_json(evaluation/f"paired_{task}.json",comparisons)
    source = Path("ops/source.json")
    if source.is_file():
        atomic_json(evaluation / "source.json", read_json(source))
    return final


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    parser.add_argument("--task",required=True)
    parser.add_argument("--policy",choices=POLICIES,required=True)
    parser.add_argument("--scratch",type=Path)
    args=parser.parse_args()
    print(finalize(args.out,args.task,args.policy,args.scratch))
