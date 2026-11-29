## Overcoming Exposure Bias in Diffusion Models with Input Perturbation (crack image generation)

# 

# GenAI CAC 2. A baseline DDPM is compared with DDPM-IP (input perturbation, Ning et al., ICML 2023) on concrete crack images, plus one extension: a step-dependent perturbation strength gamma\_t.

# 

# \## Idea in two lines

# 

# Standard DDPM trains on `x\_t = sqrt(abar\_t) x0 + sqrt(1-abar\_t) eps` but samples from its own imperfect outputs (exposure bias). DDPM-IP trains on `y\_t = sqrt(abar\_t) x0 + sqrt(1-abar\_t) (eps + gamma\_t xi)`, `xi \~ N(0, I)`, with the target still `eps`. `gamma = 0` is the baseline exactly.

# 

# \## Repo layout

# 

# ```

# src/data.py        crack image loading (METU dataset, Positive folder), cached as uint8

# src/model.py       small U-Net (\~6.5M parameters at base\_ch=64)

# src/diffusion.py   DDPM / DDPM-IP training loss, gamma\_t schedules, respaced sampler

# train.py           trains one run (EMA, AMP, checkpoints, resume)

# evaluate.py        FID at several step counts, latency, exposure-bias diagnostic

# summarize.py       results table + plots from runs/\*/eval.json

# notebooks/         Implementation.ipynb (Phase 3: training, benchmark, plots)

# &#x20;                  Deployment.ipynb (Phase 4: Gradio demo)

# report/            Phase 1 comparative study and Phase 2 proposal (Word files)

# results/           results table (md, csv) and plots (FID vs steps, exposure gap, training loss)

# app/               gradio\_app.py and demo\_screenshot.png

# ```

# 

# \## Run it

# 

# Open `notebooks/Implementation.ipynb` in Colab (T4 GPU) and run the cells in order. It needs `cac2\_repo.zip` (this repo zipped) and `crack\_dataset.zip` (the dataset) in your Google Drive. Or from a terminal with a GPU:

# 

# ```bash

# pip install -r requirements.txt

# \# dataset: download "Concrete Crack Images for Classification" (Mendeley, DOI 10.17632/5y9wdsg2zt.2) and extract to data/

# python train.py --data data --out runs/baseline --gamma 0

# python train.py --data data --out runs/ip\_const\_g0.1 --gamma 0.1

# python train.py --data data --out runs/ip\_dec\_g0.1 --gamma 0.1 --gamma\_schedule dec

# python evaluate.py --run runs/baseline --data data --n\_samples 2000 --steps 250 100 50

# python summarize.py

# ```

# 

# \## Demo (Phase 4)

# 

# `app/gradio\_app.py` is a Gradio app that generates crack images from two trained models side by side, from the same starting noise. Run it with `pip install gradio` then `python app/gradio\_app.py --runs runs`, or use `notebooks/Deployment.ipynb` in Colab. It needs the trained `runs/<name>/final.pt` files.

# 

# !\<img width="1237" height="420" alt="demo_screenshot" src="https://github.com/user-attachments/assets/f1326225-a4b3-468b-b35f-1216c690aeb8" />
(app/demo\_screenshot.png)

# 

# The demo above ran on a free Colab CPU (about 15 s per image at 50 steps). On a T4 GPU the benchmark measures about 121 ms per image at 50 steps.

# 

# \## Fair comparison

# 

# All runs share the seed, data, network, optimiser, number of training steps and random stream, so gamma is the only difference. The sampler is identical for every model.

# 

# \## Metrics

# 

# | Metric and  What it is |


# | FID at 250 / 100 / 50 steps is the Frechet Inception Distance of generated vs real crack images (lower is better). Uses a few thousand images, so compare runs with each other only, not with published numbers. |

# | Latency is the Milliseconds per image at each sampling step count. Input perturbation only changes training, so latency should match the baseline. |

# | Exposure-bias gap is the At each sampling step t: absolute difference between the mean squared predicted noise on generated inputs and on true forward-noised real images. If sampling inputs match training inputs this is near zero. |

# | Training time is the Wall-clock minutes per run. |

# 

# \## Results

# 

# Setup: crack class of the METU dataset (20,000 images), 64x64, same small U-Net (6.47M parameters), 15,000 training steps, batch 64, seed 0, EMA 0.999. Only the training-time perturbation differs. FID uses 2,000 generated and 2,000 real images per value (lower is better), so compare runs with each other only.

# 

# | Run | FID@250 | FID@100 | FID@50 | ms/img@250 | mean gap | train min |

# | --- | --- | --- | --- | --- | --- | --- |

# | baseline DDPM | 28.34 | 39.86 | 53.55 | 613.4 | 0.0026 | 107.5 |

# | DDPM-IP constant gamma=0.1 | 25.92 | 36.95 | 49.14 | 605.6 | 0.0117 | 104.2 |

# | DDPM-IP decreasing gamma\_t (mean 0.1) | \*\*22.70\*\* | \*\*29.05\*\* | \*\*37.66\*\* | 603.9 | 0.0123 | 100.5 |

# 

# FID improvement over the baseline:

# 

# | Run | @250 | @100 | @50 |

# | --- | --- | --- | --- |

# | constant gamma=0.1 | -8.5% | -7.3% | -8.2% |

# | decreasing gamma\_t | -19.9% | -27.1% | -29.7% |

# 

# \### What the results show

# 

# \- Input perturbation lowers FID at every sampling length. The decreasing gamma\_t extension is clearly the best, and its advantage is largest with few sampling steps (about 30% at 50 steps), which is where exposure bias hurts most.

# \- Sampling speed is unchanged (about 604 to 613 ms per image at 250 steps), because the change affects training only. Training cost is the same.

# \- The exposure-bias gap diagnostic does \*\*not\*\* show the expected reduction. It is larger for both DDPM-IP models (0.0117 and 0.0123) than for the baseline (0.0026). A likely reason, not tested here, is that the diagnostic compares the noise predictions on generated inputs with predictions on clean forward-noised images, while DDPM-IP models are trained on perturbed inputs, so they are no longer matched to clean x\_t. A fairer diagnostic would compare against perturbed inputs. So the FID gain is measured; the claim that the gap is reduced is not supported by this metric.

# 

# \### Limits

# 

# \- One seed per run and 2,000 images for FID, so small differences (the constant gamma=0.1 gain of about 8%) may be within noise. The decreasing gamma\_t gain is larger, but also from a single run.

# \- Only gamma=0.1 was tested (gamma=0.05, 0.15 and the increasing schedule were dropped because of the free Colab GPU limits).

# \- Small model and 64x64 images; FID values are not comparable with published numbers.

# 

# \## References

# 

# \- Ning, M. et al. (2023). Input Perturbation Reduces Exposure Bias in Diffusion Models. ICML. https://arxiv.org/abs/2301.11706

# \- Ho, J., Jain, A., Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. NeurIPS.

# \- Ozgenel, C. F., Goenc Sorguc, A. (2018). Performance Comparison of Pretrained Convolutional Neural Networks on Crack Detection in Buildings. ISARC. Dataset: https://data.mendeley.com/datasets/5y9wdsg2zt

