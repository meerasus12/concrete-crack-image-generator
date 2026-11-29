"""Phase 4 demo: generate synthetic concrete-crack images with the baseline DDPM and DDPM-IP side by side.

    pip install gradio
    python app/gradio_app.py --runs runs
Needs runs/<name>/final.pt for each model (written by train.py).
"""
import argparse
import base64
import io
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.diffusion import GaussianDiffusion  # noqa: E402
from src.model import build_model  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE = {}


def list_runs(root):
    return sorted(p.parent.name for p in Path(root).glob("*/final.pt"))


def load(root, name):
    if name not in CACHE:
        ck = torch.load(Path(root) / name / "final.pt", map_location="cpu")
        cfg = ck["config"]
        model = build_model(cfg["img_size"], cfg["base_ch"]).to(DEVICE)
        model.load_state_dict(ck["ema"])
        model.eval()
        diff = GaussianDiffusion(T=cfg["T"], gamma=cfg["gamma"], schedule=cfg["gamma_schedule"]).to(DEVICE)
        CACHE[name] = (model, diff, cfg)
    return CACHE[name]


def to_pil(x):
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(x)


@torch.no_grad()
def generate(root, name, n, steps, seed):
    model, diff, cfg = load(root, name)
    torch.manual_seed(int(seed))  # same seed -> both models start from the same noise
    t0 = time.time()
    x, _ = diff.sample(model, int(n), steps=int(steps), img_size=cfg["img_size"], device=DEVICE)
    sec = time.time() - t0
    imgs = [to_pil(i).resize((192, 192), Image.NEAREST) for i in x]
    return imgs, sec


def to_html(imgs):
    """Embed the images in the page itself (works in Colab, where gallery file links are blocked)."""
    tags = []
    for im in imgs:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        tags.append(f'<img src="data:image/png;base64,{b64}" width="160" style="border:1px solid #888;border-radius:4px">')
    return '<div style="display:flex;flex-wrap:wrap;gap:8px">' + "".join(tags) + "</div>"


def make_app(root):
    runs = list_runs(root)
    if not runs:
        raise SystemExit(f"No runs/*/final.pt found under {root}")
    base_default = "baseline" if "baseline" in runs else runs[0]
    ip_default = next((r for r in runs if r.startswith("ip_const")), runs[-1])

    def run_one(name, n, steps, seed):
        imgs, sec = generate(root, name, n, steps, seed)
        return to_html(imgs), f"{name}: {sec:.1f} s for {int(n)} images at {int(steps)} steps ({sec / int(n) * 1000:.0f} ms/image on {DEVICE.type})"

    def run_both(a, b, n, steps, seed):
        ia, ta = run_one(a, n, steps, seed)
        ib, tb = run_one(b, n, steps, seed)
        return ia, ta, ib, tb

    with gr.Blocks(title="Crack image generator: DDPM vs DDPM-IP") as demo:
        gr.Markdown("# Synthetic concrete-crack generator\n"
                    "Compare a baseline DDPM with DDPM-IP (input perturbation, which reduces exposure bias). "
                    "Both models start from the **same noise**, so differences come from the model only. "
                    "Fewer sampling steps is faster but lower quality; DDPM-IP is meant to degrade less.")
        with gr.Row():
            a = gr.Dropdown(runs, value=base_default, label="Model A")
            b = gr.Dropdown(runs, value=ip_default, label="Model B")
        with gr.Row():
            n = gr.Slider(1, 16, value=8, step=1, label="Number of images")
            steps = gr.Slider(10, 250, value=50, step=10, label="Sampling steps")
            seed = gr.Number(value=0, precision=0, label="Seed")
        go = gr.Button("Generate", variant="primary")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Model A")
                ga = gr.HTML()
                ta = gr.Markdown()
            with gr.Column():
                gr.Markdown("### Model B")
                gb = gr.HTML()
                tb = gr.Markdown()
        go.click(run_both, [a, b, n, steps, seed], [ga, ta, gb, tb])
    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--share", action="store_true", help="public link (use in Colab)")
    args = p.parse_args()
    make_app(args.runs).launch(share=args.share)