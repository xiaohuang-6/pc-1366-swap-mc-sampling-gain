# PC-1366: Machine-Learning Sampling Protocols vs. Swap Monte Carlo in a 3D Polydisperse Glass Former (Audited Partial Result)

This repository archives an audited, verified **partial computational result** for Physics Commons problem **PC-001366** (*Machine-learning sampling protocols that surpass swap Monte Carlo in generating ultrastable glasses*).

It audits a 512-replica C++17/OpenMP production dataset (`N ∈ {125, 216}`, `T ∈ {0.065, 0.090, 0.115, 0.140}`, 64 replicas per `(T, N)`, `127,730` sweeps per trial) comparing uniform swap MC (`p_swap ∈ {0.10, 0.25}`) against a frozen diameter-gap-learned label-pair proposal (`p_swap = 0.25`), verifies exact detailed balance and equilibrium observables via standalone C++ diagnostics (`diag_db.cpp.gz`), and fixes six audit findings in `solve_fixed.cpp.gz`—extending the check to `p_swap` optimization, a zero-training hard cutoff (`|Δσ| < 0.15`), extended equilibration at `T = 0.065`, and `N = 512` scaling with an exact `O(N)`-memory sampler.

> **Scope note:** Partial result showing that a frozen 16-bin diameter-gap proposal **preserves exact detailed balance** and raises expected squared diameter jump per swap attempt by `2.62×–3.37×`, yielding a modest **`1.09×–1.22×` sweep speedup** in the 512-replica archived shards (`τ_com` ratio at equal `p_swap` in `fixed_scale` at `T = 0.115`: `1.450 / 1.395 / 1.192×` at `p_swap = 0.10` and `1.131 / 1.325 / 1.293×` at `p_swap = 0.25` for `N = 125 / 216 / 512`), and `0.83×–1.04×` wall-clock `ESS/s` including training vs. `unif 0.10` in the archived shards—far short of surpassing swap MC in the sense of PC-001366. **Scope limit on tuned baselines:** tuned uniform swap (`p_swap = 0.20`) and the zero-training `|Δσ| < 0.15` cutoff were evaluated **only at `T = 0.090, N = 125` (`n = 16` replicas)**, where they are statistically indistinguishable from the learned sampler within wide paired-bootstrap 95% CIs (e.g., `unif_0.20 / lrn_0.25 = 1.060`, 95% CI `[0.788, 1.413]`, which does **not** rule out a `~20–30%` gain). Neither baseline was run at `N = 216` or `N = 512`, `T = 0.115`. Full `PC-001366` remains open.

## Key Verified Findings

1. **Detailed balance, potential, crystallinity, and overlap checks pass (`diag_db.json.gz`):**
   - Exact $C^2$ continuity at $r/\sigma_{ij} = 1.25$ (`v(rc)=0`, `v(rc-1e-4)=1.58e-11`, `v'(rc-1e-4)=-1.10e-6`, `v''(rc-1e-4)=0.01893` matching analytic $v'''(r_c)\cdot(-2h) = 0.01891$).
   - Symmetric, configuration-independent label-pair weights (`where[label[i]]`): `max_cdf_asym = 0.0`, `bijection_failures = 0`.
   - At `T = 0.140, N = 125`, `E/N` agrees across `noswap_0.00` (`0.44440`), `unif_0.10` (`0.44389`), `unif_0.25` (`0.44553`), and `learned_0.25` (`0.44431`), spread `0.00164`; pair correlation mean `|Δg(r)|` is `0.00594` (learned vs. uniform) and `0.00451` (learned vs. no-swap).
   - Strictly amorphous with zero overlaps: Steinhardt `Q6_g` scales as `~1/sqrt(N)` (`0.0468 → 0.0337 → 0.0226` for `N = 125 → 216 → 512` at `T = 0.115`, and `0.0297` at `T = 0.065, N = 216`); `min(r/σ) ≥ 0.926` everywhere.
2. **Archived 512-replica comparison (`results_0..3.json.gz`, 0 NaN/Inf, `t_max = 127,730`):**
   - Learned proposal boosts `E[Δσ² · P_acc]` by `2.62×–3.37×` and swap acceptance by `1.49×–1.79×`, yet `τ_α(unif 0.25) / τ_α(learned 0.25)` is only `1.087–1.220×` in sweeps and `1.074–1.207×` in steady-state wall time.
   - Counting `train_seconds` (`3.58–8.84 s`, `4.1–4.2%` of trial time) at budget `B = 127,730` sweeps, ratio-of-means `ESS/s(learned 0.25 / unif 0.25) = 1.029–1.158×`, while **against the cheaper-per-sweep `unif 0.10` baseline** `ESS/s(learned 0.25 / unif 0.10) = 0.831–0.927×` at `T = 0.065` and `0.960–1.044×` at `T = 0.090–0.140` (`unif 0.10` beats `unif 0.25` at all 8 state points: `ESS 1/0 = 0.795–0.976×`).
   - Thermodynamic consistency holds at equilibrated temperatures: `C_V^ex = N Var(E/N)/T²` matches `d⟨E/N⟩/dT` (`2.12–2.13` at `N = 125`, `2.08–2.24` at `N = 216` across `T = 0.090–0.140`).
3. **Six audit findings & fixes (`solve_fixed.cpp.gz`):**
   - **`T = 0.065` non-equilibration:** The 20,000-sweep prep is too short (`E_tail10(alg1) - E_ref = -0.00873` (`-6.64σ`) at `N = 125`, `-0.00819` (`-7.89σ`) at `N = 216`). Extended runs confirm monotonic aging: `0.29964 → 0.28603` at `N = 125` (`20k → 68k`) and `0.28516 → 0.28188 → 0.27823` at `N = 216` (`20k → 60k → 100k`).
   - **`L/2`-truncated `peak()` artifact:** Shifts `k = 6.50` (`N = 125`) vs. `k = 7.25` (`N = 216`), whereas reciprocal-lattice `S(q)` peaks at `6.875–7.125` for both sizes (biasing `τ_α(N=125)/τ_α(N=216)` by `~24%`).
   - **Single-particle MC center-of-mass drift and `T = 0.115` equal-`p_swap` ratios (`fixed_scale.json.gz`):** Fixed `k = 7.0` tests show `τ_com / τ_raw` shrinks as `~1 + c/N` from `1.25–1.36×` (`N = 125`) to `1.10–1.18×` (`N = 216`) to `1.04–1.13×` (`N = 512`) at `T = 0.115`; true `τ_com` is flat in `N` (`2606, 2603, 2461` for `unif_0.25`; `2303, 1965, 1903` for `lrn_0.25`). At equal `p_swap`, `fixed_scale` favors the learned proposal in `τ_com`: `τ_com(unif_0.10)/τ_com(lrn_0.10) = 1.450±0.220` (`[1.094, 1.940]`), `1.395±0.090` (`[1.230, 1.569]`), `1.192±0.073` (`[1.078, 1.352]`) and `τ_com(unif_0.25)/τ_com(lrn_0.25) = 1.131±0.127` (`[0.910, 1.392]`), `1.325±0.078` (`[1.180, 1.480]`), `1.293±0.098` (`[1.138, 1.499]`) for `N = 125, 216, 512` (paired bootstrap, `n_boot = 20,000`; `unif_0.20` and `|Δσ| < 0.15` were not run here).
   - **`O(N)` exact sampler (`ExactBinnedSampler`):** Replaces `solve.cpp`'s `O(N²)` CDF array with zero-bias 16-bin rejection sampling (`all_pairs_covered=true`, `max_weight_asym=0`, `tv_16bin = 0.00078` at `N = 125`, `0.00199` at `N = 216`; memory reduction `2.54× / 4.39× / 10.44×` at `N = 125 / 216 / 512`).
   - **`std::isfinite()` guard:** Closes `solve.cpp`'s substring miss of `:-nan` / `:-inf`.
   - **Independent train/test split + `p_swap` sweep + zero-training cutoff (`fixed_sweep.json.gz`, tested only at `T = 0.090, N = 125`, `n = 16`):** Simple `|Δσ| < 0.15` (`p_swap = 0.10`, zero training) achieves `2.48×` swap acceptance (`0.285` vs `0.115`) and `τ_com = 7090`, vs. `unif_0.20` (`6665`) and `lrn_0.10` / `lrn_0.20` / `lrn_0.25` (`7196` / `7002` / `6287`). Paired-bootstrap 95% CIs are wide: `unif_0.20/lrn_0.25 = 1.060 [0.788, 1.413]` and `cut0.15_0.10/lrn_0.25 = 1.128 [0.909, 1.413]`, excluding only `τ_com` reductions `> 29.2%` (`> 1.41×`) and not ruling out `~20–30%` gains. Neither `unif_0.20` nor `|Δσ| < 0.15` was run at `N = 216` or `N = 512`, `T = 0.115`.

## Reproducible Verification

```bash
./verify.sh
```

Pure Python 3 stdlib (zero external dependencies). Checks SHA-256 digests and sizes for all 13 `.gz` files in `data/manifest.json`, validates all physics invariants across the archived shards and extended diagnostics (including paired bootstrap 95% CIs for `fixed_sweep.json.gz` and `fixed_scale.json.gz`), and runs **10/10 fail-closed tamper tests**. Expected output is in [check_output.txt](check_output.txt) (byte-identical across repeated runs; SHA-256 `194ec34e45a94c0ed533b766f763a881c6729fdd59448c76eef0d77abc005734`).

## References

- A. Ninarello, L. Berthier, and D. Coslovich, *Phys. Rev. X* **7**, 021039 (2017), https://doi.org/10.1103/PhysRevX.7.021039 (`arXiv:1704.08864`)
- L. Berthier, E. Flenner, C. J. Fullerton, C. Scalliet, and M. Singh, *J. Stat. Mech.* 064004 (2019), https://doi.org/10.1088/1742-5468/ab1910 (`arXiv:1811.12837`)
- G. Jung, G. Biroli, and L. Berthier, *Mach. Learn.: Sci. Technol.* **5**, 035053 (2024), https://doi.org/10.1088/2632-2153/ad6ca0 (`arXiv:2404.09914`)
- L. Galliano, R. Rende, and D. Coslovich, *J. Chem. Phys.* **161**, 064503 (2024), https://doi.org/10.1063/5.0221221 (`arXiv:2407.03275`)
- F. Leoni, M. Ozawa, J. Russo, T. Yanagishima, A. Ninarello, et al., `arXiv:2605.02679` (2026), https://doi.org/10.1063/5.0341332
