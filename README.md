# physics · *Warm Air, Thick Walls & Hidden Worlds*

[![ci](https://github.com/Scientia-finita/physics/actions/workflows/ci.yml/badge.svg)](https://github.com/Scientia-finita/physics/actions/workflows/ci.yml)

**Part of [Scientia Finita](https://github.com/Scientia-finita)** · **Proofs:** [Scientia-finita/proofs](https://github.com/Scientia-finita/proofs) · **Author:** [Zuhal Karadavut](https://zuhalsicimkaradavut.com)

### Four Real-World Questions Where Continuum Assumptions Break

1. **A Whisper in Warm Air (`precision_dynamics.py`):**
   Add a gentle `10 µK` ripple to `288 K` (`15 °C`) room air, or a `27 µK` fluctuation to the `2.725 K` cosmic microwave background, on a standard `float32` GPU. Because `10 µK` lies inside `288 K`'s `1/65536 K` (`15.26 µK`) half-ulp deadzone, naive `float32` loses **`83.9%–100.0%`** of sub-ulp perturbations regardless of GPU price tier (`RTX 3050`, `Tesla T4 16GB`, or `NVIDIA L4 24GB`). Subtract the background offset (`u = T - 288 K`) or run **1-sweep mixed-precision Conjugate Gradient defect correction**, and GPU `float32` reaches **`2.37e-11` relative error** on $1024 \times 1024$ Helmholtz solves (`1.34x–1.76x` faster than `float64`) while catching Ada Lovelace's `48 MB` L2 cache cliff on silicon (**`8.33 Gsites/s`** at $1024^2$ inside L2 vs **`1.75 Gsites/s`** at $4096^2$ in GDDR6 DRAM).
2. **Double the Thickness, Four Times the Wait (`thermal_scaling.py`):**
   Train a model on `1–3 mm` solidifying walls and test it on `5–8 mm` thick walls. A model fed raw millimeters and seconds fails at **`263.3%` MAPE** (and `int8` quantization introduces **4 strict Second-Law cooling reversals**). Feeding dimensionless Buckingham $\Pi$-groups ($\text{Bi}, \Theta_{\text{eject}} \mapsto \text{Fo} = \alpha t / s^2$) derived over exact rationals ($\mathbb{Q}$) drops thick-wall error to **`0.0346%` MAPE** with **`0` Second-Law violations**.
3. **Hiding a Star to See a World (`wave_optics.py`):**
   Cancellation-free Angular Spectrum diffraction conserves discrete Parseval optical energy to **`4.44e-16`** and designs a coronagraph phase mask suppressing central starlight by **`> 26.4 dB`** at `8-bit` lithography steps (gracefully quantifying degradation down to `4-bit` [`23.1 dB`] and `2-bit` [`14.3 dB`]).
4. **Aging Batteries, Quantum Gate Cancellation & Cross-Architecture `INT4` Roofline (`degradation_and_circuits.py`, `gpu_bench.py`, `colab_datacenter_bench.py`):**
   - Survival-free evaluation at cycle 50 across NASA Li-ion cells (`B0005`, `B0006`, `B0007`, `B0018`): recent-window Theil-Sen reaches **`8.75` cycles MAE** vs **`58.25` cycles MAE** for whole-history OLS.
   - Commutation-aware self-inverse gate cancellation preserves unitary equivalence to **`2.22e-16`**.
   - **Three NVIDIA Architectures (`Turing sm_75` · `Ampere sm_86` · `Ada sm_89`):** On datacenter **`NVIDIA L4 24GB`** (`sm_89`), cold-L2 fused `int4` `tinygemm` executes the **`28672 × 8192` Llama-70B FFN gate** (`M = 1`) in **`497.15 µs`** (**`251.14 GB/s`**, `83.7%` of `300 GB/s` peak DRAM, **`3.69x` faster** than `fp16` cuBLAS `1,833.47 µs` and **`56.8x` faster** than unfused Python `int4` dequantization `28,248.06 µs`), and **`4096 × 4096`** in **`47.10 µs`** (**`3.48x`** over `fp16`; vs **`88.06 µs`**, **`3.12x`** on `RTX 3050` `sm_86`, and **`257.19 GB/s`** `fp16` cuBLAS on `Tesla T4 16GB` `sm_75`).

| GPU Hardware | Arch / Compute | VRAM / L2 Cache | $1024^2$ Shifted `fp32` | $1024^2$ 1-Sweep CG Err | `70B` FFN (`28672×8192`) `int4` vs `fp16` | Artifact SHA-256 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **`NVIDIA L4`** | Ada `sm_89` | `24 GB` / `48 MB` | **`8.33 Gsites/s`** (`2.47x`) | **`2.37e-11`** (`1.34x`) | **`497.15 µs`** (`251.1 GB/s`, **`3.69x`**) | `78e94ab0f637...` |
| **`Tesla T4`** | Turing `sm_75` | `16 GB` / `4 MB` | **`1.61 Gsites/s`** (`1.84x`) | **`2.38e-11`** (`1.76x`) | `fp16` **`1,826.8 µs`** (`257.2 GB/s`, `80.4%` peak) | `8859f676b6f3...` |
| **`RTX 3050`** | Ampere `sm_86` | `4 GB` / `1.5 MB` | **`2.06 Gsites/s`** (`1.90x`) | **`1.40e-10`** (`512^2`, `1.67x`) | `7B` (`4096×4096`) **`88.06 µs`** (**`3.12x`**) | `eba5f39cdacc...` |

Every number above is SHA-256 verified in [`results/numerics_physics.json`](results/numerics_physics.json), [`results/rtx3050_gpu_profile.json`](results/rtx3050_gpu_profile.json), [`results/l4_24gb_gpu_profile.json`](results/l4_24gb_gpu_profile.json), and [`results/t4_16gb_gpu_profile.json`](results/t4_16gb_gpu_profile.json) by `scripts/verify_all.py`.

---

### Reproduce Locally or on Cloud GPUs (`Colab L4 / T4 / A100`)

```sh
uv sync
uv run pytest
uv run python scripts/verify_all.py
colab --auth=oauth2 run --gpu L4 scripts/colab_datacenter_bench.py
```
