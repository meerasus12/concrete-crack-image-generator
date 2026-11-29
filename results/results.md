| Run | FID@250 | FID@100 | FID@50 | ms/img@250 | ms/img@100 | ms/img@50 | mean |gap| | train min |
|---|---|---|---|---|---|---|---|---|
| baseline DDPM | 28.34 | 39.86 | 53.55 | 613.4 | 245.5 | 122.9 | 0.0026 | 107.5 |
| DDPM-IP const γ=0.1 | 25.92 | 36.95 | 49.14 | 605.6 | 242.2 | 121.1 | 0.0117 | 104.2 |
| DDPM-IP decreasing γ=0.1 | 22.70 | 29.05 | 37.66 | 603.9 | 241.9 | 120.9 | 0.0123 | 100.5 |

FID uses 2000 generated and 2000 real images per value, so compare runs with each other only.