"""Evaluate one trained run: FID at several sampling-step counts, inference latency, exposure-bias gap.

    python evaluate.py --run runs/baseline --data data --n_samples 2000 --steps 250 100 50

Writes runs/<name>/eval.json and sample grids. FID uses the Inception features from torchmetrics
(weights are downloaded on first use, so run this where there is internet, e.g. Colab).
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from src.data import load_images, to_float
from src.diffusion import GaussianDiffusion
from src.model import build_model


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--n_samples", type=int, default=2000, help="generated images per FID value (also used as real images)")
    p.add_argument("--steps", type=int, nargs="+", default=[250, 100, 50], help="sampling step counts to evaluate")
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--latency_batch", type=int, default=16)
    p.add_argument("--gap_steps", type=int, default=250, help="chain length used for the exposure-bias diagnostic")
    p.add_argument("--gap_n", type=int, default=256)
    p.add_argument("--cache", default="cache")
    p.add_argument("--skip_fid", action="store_true", help="skip FID (no internet / debugging)")
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def main():
    args = get_args()
    run = Path(args.run)
    ck = torch.load(run / "final.pt", map_location="cpu")
    cfg = ck["config"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg["img_size"], cfg["base_ch"]).to(device)
    model.load_state_dict(ck["ema"])
    model.eval()
    diffusion = GaussianDiffusion(T=cfg["T"], gamma=cfg["gamma"], schedule=cfg["gamma_schedule"]).to(device)

    real_all = load_images(args.data, cfg["img_size"], cfg.get("limit"), args.cache)
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(real_all.shape[0], generator=g)
    n = min(args.n_samples, real_all.shape[0])
    real = real_all[perm[:n]]

    result = {"run": run.name, "gamma": cfg["gamma"], "schedule": cfg["gamma_schedule"],
              "n_samples": n, "fid": {}, "latency_ms_per_image": {}}
    tt = run / "train_time.json"
    if tt.exists():
        result["train_time_s"] = json.loads(tt.read_text())["seconds"]

    # ---- FID at each step count ----
    torch.manual_seed(args.seed)
    if not args.skip_fid:
        from torchmetrics.image.fid import FrechetInceptionDistance
        fid = FrechetInceptionDistance(feature=2048, normalize=True, reset_real_features=False).to(device)
        for i in range(0, n, args.batch):
            fid.update((to_float(real[i:i + args.batch].to(device)) + 1) / 2, real=True)
    for s in args.steps:
        fakes = []
        for i in range(0, n, args.batch):
            x, _ = diffusion.sample(model, min(args.batch, n - i), steps=s, img_size=cfg["img_size"], device=device)
            fakes.append(x)
        fakes = torch.cat(fakes)
        save_image(fakes[:64], run / f"samples_{s}steps.png", nrow=8, normalize=True, value_range=(-1, 1))
        if not args.skip_fid:
            for i in range(0, n, args.batch):
                fid.update((fakes[i:i + args.batch] + 1) / 2, real=False)
            result["fid"][str(s)] = float(fid.compute())
            fid.reset()  # keeps the real-image statistics
            print(f"{run.name}: FID@{s} steps = {result['fid'][str(s)]:.2f}")

    # ---- latency (ms per image, batch of latency_batch) ----
    diffusion.sample(model, args.latency_batch, steps=5, img_size=cfg["img_size"], device=device)  # warm-up
    for s in args.steps:
        sync(device)
        t0 = time.time()
        diffusion.sample(model, args.latency_batch, steps=s, img_size=cfg["img_size"], device=device)
        sync(device)
        result["latency_ms_per_image"][str(s)] = (time.time() - t0) / args.latency_batch * 1000

    # ---- exposure-bias diagnostic ----
    # At each visited step t compare the mean squared predicted noise on the generated input x_hat_t
    # with the same quantity on a true forward-noised real image x_t. They should match; a large
    # difference means the network sees inputs at sampling time that differ from training.
    _, gen = diffusion.sample(model, args.gap_n, steps=args.gap_steps, img_size=cfg["img_size"],
                              device=device, track_eps=True)
    x0 = to_float(real[:args.gap_n].to(device))
    ts, gen_v, true_v = [], [], []
    for t in sorted(gen):
        eps = torch.randn_like(x0)
        tb = torch.full((x0.shape[0],), t, device=device, dtype=torch.long)
        xt = diffusion.q_sample(x0, tb, eps)
        pred = model(xt, tb).float()
        ts.append(t)
        gen_v.append(gen[t])
        true_v.append(pred.pow(2).mean().item())
    gaps = [abs(a - b) for a, b in zip(gen_v, true_v)]
    result["gap"] = {"t": ts, "generated": gen_v, "true": true_v, "abs_gap": gaps,
                     "mean_abs_gap": sum(gaps) / len(gaps), "chain_steps": args.gap_steps}
    print(f"{run.name}: mean |gap| over the chain = {result['gap']['mean_abs_gap']:.4f}")

    (run / "eval.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
