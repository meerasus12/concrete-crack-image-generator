"""Collect runs/*/eval.json into a results table and plots (saved to results/).

    python summarize.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path("runs")
OUT = Path("results")


def label(r):
    if r["gamma"] == 0:
        return "baseline DDPM"
    names = {"const": "const", "inc": "increasing", "dec": "decreasing"}
    return f"DDPM-IP {names[r['schedule']]} γ={r['gamma']}"


def main():
    OUT.mkdir(exist_ok=True)
    evals = []
    for p in sorted(RUNS.glob("*/eval.json")):
        r = json.loads(p.read_text())
        r["dir"] = p.parent
        evals.append(r)
    if not evals:
        raise SystemExit("No runs/*/eval.json found. Run evaluate.py first.")
    evals.sort(key=lambda r: (r["gamma"] != 0, r["schedule"] != "const", r["gamma"], r["schedule"]))

    steps = sorted({int(s) for r in evals for s in r["fid"]}, reverse=True)
    header = ["Run"] + [f"FID@{s}" for s in steps] + [f"ms/img@{s}" for s in steps] + ["mean |gap|", "train min"]
    rows = []
    for r in evals:
        row = [label(r)]
        row += [f"{r['fid'][str(s)]:.2f}" if str(s) in r["fid"] else "-" for s in steps]
        row += [f"{r['latency_ms_per_image'][str(s)]:.1f}" if str(s) in r["latency_ms_per_image"] else "-" for s in steps]
        row += [f"{r['gap']['mean_abs_gap']:.4f}", f"{r.get('train_time_s', 0) / 60:.1f}"]
        rows.append(row)

    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    n = evals[0]["n_samples"]
    md += ["", f"FID uses {n} generated and {n} real images per value, so compare runs with each other only."]
    (OUT / "results.md").write_text("\n".join(md))
    print("\n".join(md))

    # FID vs number of sampling steps
    plt.figure(figsize=(6, 4))
    for r in evals:
        xs = [s for s in steps if str(s) in r["fid"]]
        plt.plot(xs, [r["fid"][str(s)] for s in xs], marker="o", label=label(r))
    plt.xscale("log")
    plt.xticks(steps, [str(s) for s in steps])
    plt.xlabel("sampling steps")
    plt.ylabel("FID (lower is better)")
    plt.legend(fontsize=7)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "fid_vs_steps.png", dpi=150)
    plt.close()

    # exposure-bias diagnostic
    plt.figure(figsize=(6, 4))
    for r in evals:
        plt.plot(r["gap"]["t"], r["gap"]["abs_gap"], label=label(r), linewidth=1)
    plt.xlabel("step t (t = 999 is pure noise, t = 0 is the clean image)")
    plt.ylabel("|E[eps_pred² on generated] − E[eps_pred² on true]|")
    plt.legend(fontsize=7)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "exposure_gap.png", dpi=150)
    plt.close()

    # training loss
    plt.figure(figsize=(6, 4))
    for r in evals:
        log = r["dir"] / "train_log.csv"
        if not log.exists():
            continue
        with open(log) as f:
            data = list(csv.DictReader(f))
        xs = [int(d["step"]) for d in data]
        ys = [float(d["loss"]) for d in data]
        plt.plot(xs, ys, label=label(r), linewidth=1)
    plt.yscale("log")
    plt.xlabel("training step")
    plt.ylabel("training loss (MSE on the noise)")
    plt.legend(fontsize=7)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "training_loss.png", dpi=150)
    plt.close()
    print(f"saved tables and plots to {OUT}/")


if __name__ == "__main__":
    main()
