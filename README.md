# SinSiLU

**SinSiLU** (`SinSiLU(u, v) = sin(u) · SiLU(v)`) is a drop-in, iso-parameter gated activation for Transformer FFNs. By replacing SwiGLU's unbounded gate with a bounded periodic sine gate, it cuts peak FFN activation outliers (`max|h|`) by **12–18×** and sharply reduces the validation NLL penalty under static per-layer INT8 fake-quantisation of `w_down` inputs, while matching or slightly beating SwiGLU on held-out validation loss without the saturation penalty of `tanh`.

![SinSiLU Activation Comparison](assets/activations.png)

## How It Works

Standard SwiGLU (`SiLU(u) · v`) multiplies two unbounded linear projections, producing quadratic growth (`~x²`) for large activations and severe outliers into `w_down`. Bounding the gate solves the outliers, but standard bounded gates saturate:

1. **Bounded Gate (`sin(u) ∈ [-1, 1]`)**: Caps the multiplicative gate identically to `tanh`, keeping the FFN hidden state within the linear `±|SiLU(v)|` envelope and preventing quadratic outlier blow-up.
2. **Non-Saturating Gradients (`|cos(u)|`)**: Unlike `tanh'(u) → 0` for `|u| > 2.5`, `sin(u)` retains active gradient flow past `±π/2`. In trained models, `21–26%` of gate pre-activations exceed `|u| > π/2` (`2.5–3.7%` exceed `π`), showing the FFN actively uses the non-monotonic folded regime.
3. **Drop-In Iso-Parameter FFN**: Uses the exact same 3-projection layout (`w_gate`, `w_up`, `w_down`) and parameter count as SwiGLU ([sinsilu.py](sinsilu.py)), with `< 3%` throughput overhead on a T4 GPU.

## Quick Usage

```python
import torch
from sinsilu import SinSiLU, SinSiLUFFN, sinsilu

x = torch.randn(2, 128, 512)

# Drop-in replacement for a SwiGLU Transformer FFN (default d_ff = 1408)
ffn = SinSiLUFFN(d_model=512)
y = ffn(x)

# Or use the elementwise activation directly
act = SinSiLU()
u, v = torch.randn(2, 128, 1408), torch.randn(2, 128, 1408)
h = act(u, v)          # equivalent to sinsilu(u, v)
```

## Benchmarks

Evaluated on single-epoch **FineWeb-Edu** (`sample-10BT`, GPT-2 BPE) using a QK-Norm + RoPE + RMSNorm causal Transformer (`L_train = 512`), comparing iso-parameter `SwiGLU`, bounded-gate control `TanhSiLU`, and `SinSiLU`:

| Setting | Arm | LR | Val NLL (`L=512`) | `L=2048` | Static INT8 `Δ` | Dynamic INT8 `Δ` | `max\|h\|` | Kurtosis | tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **33.5M / 50M tok** *(3 seeds)* | `SwiGLU` | `2.5e-3` | `4.3357 ± 0.0038` | `4.4217` | `+0.01781` | `+0.00057` | `227.1` | `338.6` | `26,064` |
| **33.5M / 50M tok** *(3 seeds)* | `TanhSiLU` | `2.0e-3` | `4.3538 ± 0.0060` | `4.4036` | `+0.00098` | `+0.00013` | `20.9` | `33.4` | `25,589` |
| **33.5M / 50M tok** *(3 seeds)* | **`SinSiLU`** | `4.0e-3` | **`4.3310 ± 0.0019`** | `4.4231` | **`+0.00077`** | **`+0.00010`** | **`19.5`** | **`32.0`** | `25,436` |
| **57.9M / 80M tok** *(seed 42)* | `SwiGLU` | `2.0e-3` | `4.0927` (`59.90`) | `4.2735` | `+0.05501` | `+0.00062` | `443.8` | `434.5` | `17,446` |
| **57.9M / 80M tok** *(seed 42)* | `TanhSiLU` | `2.0e-3` | `4.1164` (`61.34`) | `4.1639` | `+0.00114` | `+0.00016` | `31.6` | `35.5` | `17,094` |
| **57.9M / 80M tok** *(seed 42)* | **`SinSiLU`** | `3.5e-3` | **`4.0818`** (`59.25`) | **`4.1423`** | **`+0.00105`** | **`+0.00016`** | **`24.0`** | `49.7` | `16,936` |

![SinSiLU Benchmark Results](assets/results.png)

- **Verification Notebook**: [notebooks/SinSiLU_Verification_T4_v2.ipynb](notebooks/SinSiLU_Verification_T4_v2.ipynb) — Full self-contained Colab T4 run with paired seed-by-seed deltas (`SinSiLU − SwiGLU = −0.00468 ± 0.00230`, 3/3 seeds, `t = −3.53`; `SinSiLU − TanhSiLU = −0.02276 ± 0.00786`, `t = −5.02`), activation diagnostics, and raw JSON logs.
- **Notes & Scope**: INT8 deltas measure activation-only fake-quantisation of FFN `w_down` inputs (static: one scale per layer; dynamic: per-token). Practical impact depends on the quantiser: at `57.9M`, switching SwiGLU itself to dynamic per-token scaling cuts its penalty from `+0.05501` to `+0.00062` (vs `+0.00016` for SinSiLU). In the archived v2 notebook, the `65,536` static calibration tokens are the first quarter of the `262,144` scored validation tokens (disjoint calibration/eval slices should be used in follow-up runs), and `p99.9|h|` is omitted due to a stride bug (`step == d_ff`); `max|h|`, kurtosis, and INT8 deltas are exact over all elements. Larger-scale (`300M–1B+`), Chinchilla-optimal token budgets, and native FP8 training remain open to test.

## Citation

If you use SinSiLU in your work, please cite:

```bibtex
@software{lam2026sinsilu,
  author = {Lam, Hilbert},
  title  = {SinSiLU},
  year   = {2026},
  url    = {https://github.com/Chokyotager/SinSiLU}
}
```

## Licence

Released under the [MIT License](LICENSE).
