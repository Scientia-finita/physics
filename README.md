# physics · *Warm Air, Thick Walls & Hidden Worlds*

[![ci](https://github.com/Scientia-finita/physics/actions/workflows/ci.yml/badge.svg)](https://github.com/Scientia-finita/physics/actions/workflows/ci.yml)

**Part of [Scientia Finita](https://github.com/Scientia-finita)** · **Proofs:** [Scientia-finita/proofs](https://github.com/Scientia-finita/proofs) · **Author:** [Zuhal Karadavut](https://zuhalsicimkaradavut.com)

### Four Real-World Questions Where Continuum Assumptions Break

1. **A Whisper in Warm Air (`precision_dynamics.py`):**
   Add a gentle `10 µK` ripple to `288 K` (`15 °C`) room air—or a `27 µK` fluctuation to the `2.725 K` cosmic microwave background—on a standard `float32` GPU. Because `10 µK` lies inside `288 K`'s `1/65536 K` (`15.26 µK`) half-ulp deadzone, standard `float32` **rounds 100.0% of the update to zero** (`rel_error = 1.0` on a $1024 \times 1024$ CUDA grid). Subtract the background offset or run **1-sweep mixed-precision defect correction**, and GPU `float32` reaches **`1.40e-10` relative error** at **`1.67x–1.90x` speedup** over `float64`.
2. **Double the Thickness, Four Times the Wait (`thermal_scaling.py`):**
   Train a model on `1–3 mm` solidifying walls and test it on `5–8 mm` thick walls. A model fed raw millimeters and seconds fails at **`263.3%` MAPE** (and `int8` quantization introduces **4 strict Second-Law cooling reversals**). Feeding dimensionless Buckingham $\Pi$-groups ($\text{Bi}, \Theta_{\text{eject}} \mapsto \text{Fo} = \alpha t / s^2$) derived over exact rationals ($\mathbb{Q}$) drops thick-wall error to **`0.0346%` MAPE** with **`0` Second-Law violations**.
3. **Hiding a Star to See a World (`wave_optics.py`):**
   Cancellation-free Angular Spectrum diffraction conserves discrete Parseval optical energy to **`4.44e-16`** and designs a coronagraph phase mask suppressing central starlight by **`> 26.4 dB`** at `8-bit` lithography steps (gracefully quantifying degradation down to `4-bit` [`23.1 dB`] and `2-bit` [`14.3 dB`]).
4. **Aging Batteries, Quantum Gate Cancellation & `INT4` CUDA Roofline (`degradation_and_circuits.py`, `gpu_bench.py`):**
   - Survival-free evaluation at cycle 50 across NASA Li-ion cells (`B0005`, `B0006`, `B0007`, `B0018`): recent-window Theil-Sen reaches **`8.75` cycles MAE** vs **`58.25` cycles MAE** for whole-history OLS.
   - Commutation-aware self-inverse gate cancellation preserves unitary equivalence to **`2.22e-16`**.
   - On `NVIDIA GeForce RTX 3050 Laptop GPU` (`sm_86`, Driver `621.40`), group-quantized `int4` GEMV (`4096 x 4096`, `M = 1`) runs in **`88.06 µs`** (**`101.4 GB/s`**, **`3.12x` faster** than `fp16` cuBLAS `274.43 µs`).

Every number above is SHA-256 verified in [`results/numerics_physics.json`](results/numerics_physics.json) and [`results/rtx3050_gpu_profile.json`](results/rtx3050_gpu_profile.json) by `scripts/verify_all.py`.

---

### Reproduce Locally or on Cloud GPUs (`Colab A100 / L4`)

```sh
uv sync
uv run pytest
uv run python scripts/verify_all.py
uv run python scripts/cloud_bench.py --out results/gpu_scaling_profile.json
```
