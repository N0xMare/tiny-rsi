#!/usr/bin/env python3
"""Run a Track C Stage 2+3 fraction shard locally on RTX 5060 Ti using the exact pretrained ssl_backbone.pt."""
import argparse, json, os, subprocess, time
from pathlib import Path

JL = Path(os.environ.get("TINY_RSI_ROOT", str(Path(__file__).resolve().parents[2]))) / "src"
PY = str(JL / ".venv/bin/python")
SP = str(JL / "models/ssl_pretrain.py")
LANCE = str(JL / "data/traces.lance")
SPLITS = str(JL / "data/splits.json")
VIRGIN = str(JL / "data/virgin_ood_traces.lance")
LOCK = str(JL / "data/track_c_virgin_corpus/virgin_ood_lock.json")

METHODS = [
    ("JEPA_SSL_probe", "probe", "jepa"),
    ("JEPA_SSL_finetune", "finetune", "jepa"),
    ("JEPA_scratch", "scratch", "jepa"),
    ("B2_AB2_scratch", "scratch", "supervised"),
]

def epochs_for(frac: float, base: int = 40) -> int:
    return int(round(base * min(2.0, (1.0 / frac) ** 0.5)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fracs", default="0.25")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--out-dir", type=Path, default=JL / "runs/track_c/local_f025")
    ap.add_argument("--backbone", type=Path, default=JL / "runs/track_c/local_f025/ssl/ssl_backbone.pt")
    ap.add_argument("--lance", default=LANCE, help="traces.lance path for training and val/test_ood uncertainty")
    ap.add_argument("--parallel", type=int, default=2)
    a = ap.parse_args()

    fracs = [float(x) for x in a.fracs.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    out = a.out_dir.resolve()
    sweep = out / "sweep"
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    sweep.mkdir(parents=True, exist_ok=True)
    assert a.backbone.exists(), f"missing backbone {a.backbone}"

    jobs = []
    for frac in fracs:
        ep = epochs_for(frac, 40)
        for seed in seeds:
            for name, mode, kind in METHODS:
                tag = f"{name}_f{frac:g}_s{seed}"
                cmd = [PY, SP, "--mode", mode, "--lance", a.lance, "--splits", SPLITS,
                       "--out-dir", str(sweep), "--device", "cuda", "--label-frac", str(frac),
                       "--seed", str(seed), "--epochs", str(ep)]
                if mode in ("probe", "finetune"):
                    cmd += ["--backbone", str(a.backbone.resolve())]
                else:
                    cmd += ["--kind", kind]
                ck = str(sweep / tag / f"best_{tag}.pt")
                jobs.append((tag, name, kind, ck, cmd))

    todo = [j for j in jobs if not (sweep / j[0] / "summary.json").exists()]
    running, failed = [], []
    done_n = len(jobs) - len(todo)
    t0 = time.time()
    print(f"[local_shard] fracs={fracs} seeds={seeds} todo={len(todo)}/{len(jobs)} parallel={a.parallel}", flush=True)

    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4")
    env.pop("CUDA_VISIBLE_DEVICES", None)

    while todo or running:
        while todo and len(running) < a.parallel:
            tag, name, kind, ck, cmd = todo.pop(0)
            lf = open(logs / f"{tag}.log", "w")
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(JL), env=env)
            running.append((p, tag, time.time(), lf))
            print(f"[local_shard +{time.time()-t0:.0f}s] start {tag}", flush=True)
        time.sleep(5)
        for item in list(running):
            p, tag, ts, lf = item
            if p.poll() is not None:
                running.remove(item); lf.close(); done_n += 1
                if p.returncode != 0: failed.append(tag)
                sm_p = sweep / tag / "summary.json"
                extra = ""
                if sm_p.exists():
                    d = json.loads(sm_p.read_text())
                    vr = d.get("val", {}).get("rollout_regret")
                    oreg = d.get("test_ood", {}).get("rollout_regret")
                    orho = d.get("test_ood", {}).get("spearman")
                    extra = f" val_reg={vr:.4f} ood_reg={oreg:.4f} ood_rho={orho:.4f}"
                print(f"[local_shard +{time.time()-t0:.0f}s] done {tag} rc={p.returncode} ({done_n}/{len(jobs)}){extra}", flush=True)

    print(f"[local_shard] Stage 2 done. failed={failed}. Starting Stage 3 (virgin OOD + uncertainty)...", flush=True)
    ledger = str(out / "virgin_eval_ledger.json")
    for tag, name, kind, ck, _ in jobs:
        if not Path(ck).exists(): continue
        ev = out / "final_eval" / tag
        ev.mkdir(parents=True, exist_ok=True)
        if kind == "jepa":
            r1 = subprocess.run([PY, SP, "--mode", "uncertainty", "--lance", a.lance, "--splits", SPLITS,
                                 "--checkpoint", ck, "--out-dir", str(ev), "--device", "cuda",
                                 "--virgin-lance", VIRGIN, "--virgin-lock", LOCK, "--final-virgin-eval",
                                 "--ledger", ledger], cwd=str(JL), env=env, capture_output=True, text=True)
            print(f"  uncertainty {tag} rc={r1.returncode}", flush=True)
        r2 = subprocess.run([PY, SP, "--mode", "evaluate", "--checkpoint", ck, "--out-dir", str(ev),
                             "--device", "cuda", "--virgin-lance", VIRGIN, "--virgin-lock", LOCK,
                             "--final-virgin-eval", "--ledger", ledger], cwd=str(JL), env=env, capture_output=True, text=True)
        print(f"  virgin_eval {tag} rc={r2.returncode}", flush=True)

    print(f"[local_shard] ALL DONE in {time.time()-t0:.0f}s!", flush=True)

if __name__ == "__main__":
    main()
