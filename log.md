# Work Log — PC-1366

1. Confirmed no existing `PC-1366` or `PC-3928` issue on `OpenRSI-Foundation/physics-commons` from `xiaohuang-6`.
2. Retrieved posed problem statement `PC-001366` and performed line-by-line audit of `solve.cpp`:
   - Verified exact `D^-3` polydispersity (`σ_min/σ_max = 0.45`, `mean = 1.0`, `δ = 0.2293`), nonadditivity `0.2`, cutoff guard `(1.25 σ_max)^2 < 6.0`, and exact `C^2` inverse-12th-power smoothing at `r/σ = 1.25`.
   - Proved the learned frozen label-pair proposal (`where[label[i]]`) is strictly symmetric and configuration-independent, so detailed balance holds exactly (Hastings ratio `= 1`).
   - Flagged six bugs/limitations: non-equilibrated `T = 0.065` prep (`z = -6.64, -7.89`), `L/2`-truncated `peak()` shift (`6.50` vs `7.25`), single-particle MC COM drift in `F_s(k,t)`, `O(N^2)` CDF memory/build scaling, `:-nan`/`:-inf` miss in string NaN guard, and missing `p_swap` optimization / independent train-test split / `N > 216` scaling.
3. Verified all 4 archived production shards (`512` unique seeds, `0` NaN/Inf, `79` pts/trial to `t_max = 127,730`, `0/512` censored `τ_1/e`), acceptance decomposition, thermodynamic consistency (`Cv_ex` vs `d⟨E/N⟩/dT`), paired `τ_1/τ_2` and wall-clock `ESS/s` incl. `train_seconds`, and `E[Δσ^2 · P_acc]` gain (`2.62×–3.37×`).
4. Compiled and ran standalone C++17/OpenMP verification (`diag_db.cpp`): verified `max_cdf_asym = 0`, `bijection_failures = 0`, `E/N` and `g(r)` agreement vs. translational-only MC (`noswap_0.00`), amorphous `Q6_g`, zero overlaps (`min r/σ ≥ 0.926`), reciprocal-lattice `S(q)` peak (`6.875–7.125`), and `T = 0.065, N = 216` aging (`E_20k = 0.28516 → E_100k = 0.27823`).
5. Implemented `solve_fixed.cpp` (`std::isfinite()`, exact `O(N)` `ExactBinnedSampler`, fixed `k = 7.0`, COM-subtracted `F_s`, independent training replica) and ran `verify`, `sweep` (`T=0.090, N=125`, incl. `unif_0.20` and zero-training `cut0.15`), `eq65` (`T=0.065, N=125`), and `scale` (`N=125, 216, 512` at `T=0.115`).
   - Cleaned up one orphaned pre-restart `solve_fixed sweep` process; noted CPU-contention caveat for `sweep` `wall_s` in `proof.md`.
6. Verified five literature references directly from arXiv abstract pages (`1704.08864`, `1811.12837`, `2404.09914`, `2407.03275`, `2605.02679`).
7. Packaged 13 deterministic `.gz` files (`data/manifest.json`), built pure-stdlib `verify.py` + `verify.sh` (10/10 fail-closed tamper tests, byte-identical ×2 `check_output.txt`), wrote `summary.json`, `README.md`, `proof.md`, and top-level `manifest.json`.
