"""Train a baseline DDPM (gamma=0) or DDPM-IP (gamma>0, optional gamma_t schedule) on crack images.

Examples
    python train.py --data data --out runs/baseline --gamma 0
    python train.py --data data --out runs/ip_g0.1 --gamma 0.1
    python train.py --data data --out runs/ip_inc_g0.1 --gamma 0.1 --gamma_schedule inc

Every run uses the same seed, data, network and number of steps, so gamma is the only difference.
"""
import argparse
import copy
import csv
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
    p.add_argument("--data", required=True, help="folder with the crack images (the Positive folder is found automatically)")
    p.add_argument("--out", required=True, help="output folder for this run")
    p.add_argument("--gamma", type=float, default=0.0, help="input perturbation strength (0 = baseline DDPM)")
    p.add_argument("--gamma_schedule", default="const", choices=["const", "inc", "dec"])
    p.add_argument("--steps", type=int, default=15000, help="number of training steps (same for all runs)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--img_size", type=int, default=64)
    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--limit", type=int, default=None, help="use only the first N images (debugging)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--ckpt_every", type=int, default=2500)
    p.add_argument("--cache", default="cache", help="folder for the resized-image cache")
    return p.parse_args()


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm, 1.0 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


def main():
    args = get_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    cfg = vars(args)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    data = load_images(args.data, args.img_size, args.limit, args.cache).to(device)
    n = data.shape[0]
    print(f"{n} images, device={device}, gamma={args.gamma} ({args.gamma_schedule})")

    model = build_model(args.img_size, args.base_ch).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    diffusion = GaussianDiffusion(T=args.T, gamma=args.gamma, schedule=args.gamma_schedule).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    step, elapsed = 0, 0.0
    ckpt_path = out / "ckpt.pt"
    if ckpt_path.exists():  # resume after a disconnected session
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step, elapsed = ck["step"], ck["elapsed"]
        print(f"resumed from step {step}")

    log_path = out / "train_log.csv"
    new_log = not log_path.exists() or step == 0
    log_f = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["step", "loss", "elapsed_s"])

    model.train()
    loss_acc, loss_cnt = torch.zeros((), device=device), 0
    t0 = time.time()
    while step < args.steps:
        idx = torch.randint(0, n, (args.batch,), device=device)
        x = to_float(data[idx])
        flip = torch.rand(args.batch, device=device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)

        lr = args.lr * min(1.0, (step + 1) / 500)  # warm-up
        for g in opt.param_groups:
            g["lr"] = lr

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            loss = diffusion.training_loss(model, x)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema_update(ema, model, min(args.ema, (1 + step) / (10 + step)))

        step += 1
        loss_acc += loss.detach()
        loss_cnt += 1
        if step % args.log_every == 0:
            if device.type == "cuda":
                torch.cuda.synchronize()
            total = elapsed + time.time() - t0
            avg = (loss_acc / loss_cnt).item()
            log.writerow([step, f"{avg:.5f}", f"{total:.1f}"])
            log_f.flush()
            loss_acc, loss_cnt = torch.zeros((), device=device), 0
            if step % (args.log_every * 10) == 0:
                print(f"step {step}/{args.steps}  loss {avg:.4f}  {total / 60:.1f} min")
        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "step": step, "elapsed": elapsed + time.time() - t0}, ckpt_path)

    if device.type == "cuda":
        torch.cuda.synchronize()
    total = elapsed + time.time() - t0
    log_f.close()
    torch.save({"ema": ema.state_dict(), "config": cfg}, out / "final.pt")
    (out / "train_time.json").write_text(json.dumps(
        {"steps": args.steps, "seconds": total, "sec_per_step": total / max(args.steps, 1)}, indent=2))

    imgs, _ = diffusion.sample(ema, 64, steps=100, img_size=args.img_size, device=device)
    save_image(imgs, out / "samples.png", nrow=8, normalize=True, value_range=(-1, 1))
    print(f"done in {total / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
