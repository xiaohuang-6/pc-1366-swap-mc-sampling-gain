# Technical Audit and Verification Report — PC-1366

## 1. Problem Statement and Scope

Problem **PC-001366** (*Machine-learning sampling protocols that surpass swap Monte Carlo in generating ultrastable glasses*) asks to construct, on a 2D or 3D bulk glass former equilibrated by swap Monte Carlo (MC), a learned sampler preserving exact Boltzmann statistics, and to test whether it yields more effectively independent equilibrium configurations per unit computational cost than **optimized** swap MC as system size grows, counting training and reference-data generation at a stated sampling budget.

This report audits a 512-replica exploratory C++17/OpenMP dataset (`data/solve.cpp.gz`, `data/results_0..3.json.gz`), performs standalone C++ differential checks (`data/diag_db.cpp.gz`), implements concrete fixes and extensions (`data/solve_fixed.cpp.gz`), and compares the results against the verified literature. **PC-001366 remains open:** in the archived 512-replica shards (`N ∈ {125, 216}`), the frozen 16-bin diameter-gap proposal yields `1.09–1.22×` sweep speedup over `unif_0.25` and `0.83–1.04×` wall-clock `ESS/s` (including training) vs. `unif_0.10`; in the smaller `fixed_scale` suite at `T = 0.115` (`N = 125, 216, 512`, `n = 16, 16, 8`), it favors the learned proposal in `τ_com` at equal `p_swap` by `1.19–1.45×` (`p_swap = 0.10`) and `1.13–1.32×` (`p_swap = 0.25`). Controlled comparisons against tuned uniform swap (`p_swap = 0.20`) and the zero-training `|Δσ| < 0.15` cutoff were run **only at `T = 0.090, N = 125` (`n = 16` replicas)**, where paired-bootstrap 95% CIs are wide (e.g., `unif_0.20/lrn_0.25 = 1.060 [0.788, 1.413]`, not ruling out a `~20–30%` gain); neither baseline was tested at `N = 216` or `N = 512`, `T = 0.115`.

---

## 2. Line-by-Line Audit of `solve.cpp`

### 2.1 Physical Model

- **Polydisperse diameters (`Sample` constructor):**
  `a[i] = 1 / sqrt(1 - (i + 0.5)/n * (1 - 0.45^2))`, then normalized to `mean(a) = 1.0`. This is the exact midpoint-quantile discretization of $P(\sigma) \propto \sigma^{-3}$ with $\sigma_{\min}/\sigma_{\max} = 0.45$, yielding polydispersity $\delta = 0.22928$ (`N=125`), $0.22929$ (`N=216`), $0.22930$ (`N=512, 1000`), matching the $\delta \approx 23\%$ continuous polydisperse model of Ninarello, Berthier, and Coslovich (2017).
- **Density and sizes:** `L = side`, `N = side^3` ($\rho = 1.0$), with `side = 5` ($N = 125$) and `side = 6` ($N = 216$).
- **Nonadditive mixing rule:** $\sigma_{ij} = \frac{1}{2}(\sigma_i + \sigma_j)(1 - 0.2|\sigma_i - \sigma_j|)$. Symmetric under exchanging labels $i \leftrightarrow j$, so the intra-pair energy $v(r_{ij}/\sigma_{ij})$ cancels identically in `exchange(i, j)` (`local(i,j) + local(j,i)` correctly skips the swapped partner).
- **Cutoff safety guard:** `if (y >= 6) return 0;` requires $(1.25 \sigma_{\max})^2 < 6$. Verified: $3.99291$ (`N=125`), $4.01913$ (`N=216`), $4.04021$ (`N=512`), $4.04778$ (`N=1000`).
- **Pair potential ($C^2$ cutoff at $r/\sigma = 1.25$, `c = 1.5625`):**
  $$v(r) = \left(\frac{\sigma}{r}\right)^{12} - r_c^{-12}\left(28 - 48 z + 21 z^2\right), \quad z = \frac{r^2}{r_c^2 \sigma^2}.$$
  Analytic check at $z = 1$: $f(1) = 1 - (28 - 48 + 21) = 0$, $f'(1) = -6 - (-48 + 42) = 0$, $f''(1) = 42 - 42 = 0$. Since $z$ is smooth in $r$, $v, v', v''$ all vanish continuously at $r/\sigma = 1.25$. Numerical backward-difference verification (`diag_db.json.gz`, $h = 10^{-4}$):
  `v(1.0) = 0.5958195256`, `v(rc) = 0`, `v(rc - h) = 1.5767e-11`, `v'(rc - h) = -1.1039e-6`, `v''(rc - h) = 0.018934` (analytic leading term $v'''(r_c)(-2h) = (-2688 / 1.25^{15})(-2 \times 10^{-4}) = 0.018915$).
- **Minimum-image / unwrapped coordinates:** `displacement()` updates `x[i]` without periodic wrapping, allowing exact unwrapped `F_s(k, t)`, while `diff()` uses `L * nearbyint(dx / L)` for arbitrary box crossings.
- **RNG and Metropolis test:** `un()` uses 53-bit `generate_canonical<double, 53>(rng)` on $[0, 1)$, so `1.0 - un() ∈ (0, 1]` and `-T * log(1.0 - un()) ∈ [0, ∞)` is always finite. Seeds `1366e9 + sh*1e6 + i` produce 512 distinct 64-bit seeds.

### 2.2 Detailed-Balance Proof for the Learned Label-Pair Proposal

The learned trial (`alg=2`, `p_swap=0.25`) freezes a 16-bin acceptance histogram from a copy of `b` evolved for `5000` sweeps at `p_swap=0.40`, with Laplace-smoothed estimates $\hat{p}_b = (c_{2b+1} + 1)/(c_{2b} + 2)$, and constructs weights over **label** pairs $(\ell_1, \ell_2) \in \{0, \dots, N-1\}^2$:
$$w(\ell_1, \ell_2) = 0.005 + 400 (a_{\ell_1} - a_{\ell_2})^2 \, \hat{p}_{b(\ell_1, \ell_2)}, \qquad b = \min\left(15, \lfloor 20 |a_{\ell_1} - a_{\ell_2}| \rfloor\right).$$
It then samples $m \sim w / Z$, maps `i = where[m / N]`, `j = where[m % N]`, and accepts the swap with standard Metropolis probability $\min(1, e^{-\Delta E / T})$, updating `where[label[i]] = i`, `where[label[j]] = j`.

Because `a` and `counts` are **frozen** and independent of particle positions and label assignments, $w(\ell_1, \ell_2) = w(\ell_2, \ell_1) > 0$ is strictly symmetric and configuration-independent. After exchanging labels $\ell_1 \neq \ell_2$ on particles $\{i, j\}$, the reverse move proposes the exact same unordered label pair $\{\ell_1, \ell_2\}$ with identical probability $(w(\ell_1, \ell_2) + w(\ell_2, \ell_1))/Z$. Hence the Hastings ratio is **identically $1$**, and detailed balance holds exactly. Diagonal proposals ($\ell_1 = \ell_2$, $i = j$) reject cleanly, preserving invariance.

### 2.3 Independent Equilibrium, Detailed-Balance, Crystallinity, and Overlap Verification

`diag_db.cpp.gz` tests all four protocols at `T = 0.140, N = 125` (16 replicas, protocol-specific burn-in, 20 snapshots/replica), including translational-only MC (`noswap_0.00`) as Boltzmann ground truth (`max_cdf_asym = 0.0`, `bijection_failures = 0`):

| Protocol | `E/N` | `Cv_ex` | `nn_\|da\|` | `Q6_g` | `q6_l` | `min(r/σ)` |
|---|---:|---:|---:|---:|---:|---:|
| `noswap_0.00` | 0.44440 | 2.060 | 0.31068 | 0.0466 | 0.3365 | 0.9377 |
| `unif_0.10` | 0.44389 | 2.137 | 0.31133 | 0.0456 | 0.3348 | 0.9323 |
| `unif_0.25` | 0.44553 | 2.063 | 0.30996 | 0.0451 | 0.3368 | 0.9260 |
| `learned_0.25` | 0.44431 | 1.996 | 0.31069 | 0.0462 | 0.3357 | 0.9293 |

Pair-correlation `g(r)` differences (50 bins on `[0, 2.5)`) are pure finite-sample noise: mean `|Δg|` is `0.00594` (max `0.0343`) for `learned_0.25 vs unif_0.25`, `0.00451` (`0.0341`) for `learned_0.25 vs noswap_0.00`, and `0.00508` (`0.0331`) for `unif_0.25 vs noswap_0.00`.

### 2.4 Six Bugs and Limitations Identified

1. **Non-equilibration at `T = 0.065` (critical caveat):** After `8,000` anneal + `12,000` constant-`T` sweeps, `E_tail10(alg1) - E_ref = -0.00873 ± 0.00131` (`z = -6.64`) at `N = 125` and `-0.00819 ± 0.00104` (`z = -7.89`) at `N = 216`. Extended runs confirm monotonic aging with zero crystallization (`Q6_g = 0.0297` at `N = 216`, `0.0409` at `N = 125`): `E_20k = 0.28516 → E_60k = 0.28188 → E_100k = 0.27823` (`N = 216`, 8 replicas) and `E_20k = 0.29964 → E_68k = 0.28603` (`N = 125`, 8 replicas). By contrast, `T = 0.115` and `0.140` satisfy `|z_eq| ≤ 0.70`, and `T = 0.090` has `z_eq = -0.65` (`N = 125`) and `-1.90` (`N = 216`).
2. **`L/2`-truncated `peak()` shift:** `solve.cpp` truncates its Debye sum at `r < L/2` (`2.5` for `N = 125`, `3.0` for `N = 216`), locking every replica to `k = 6.50` (`N = 125`) vs. `k = 7.25` (`N = 216`). True reciprocal-lattice `S(q)` peaks at `6.875–7.125` for **both** sizes (`S = 2.178, 2.175` at `N = 125`; `S = 2.630` at `7.125` for `N = 216`). Because $F_s \sim e^{-D k^2 t}$, $(7.25/6.50)^2 = 1.244$ accounts for the apparent `~24%` decrease in `τ_α` from `N = 125` to `N = 216` in the archived shards.
3. **Center-of-mass (COM) drift in single-particle MC `F_s(k, t)`:** Over `8,000` sweeps at `T = 0.140, N = 125`, `COM_MSD = 0.05829` (`rms = 0.2414`). With fixed `k = 7.0`, subtracting COM drift increases `τ_α` by `~1 + c/N`: `τ_com / τ_raw = 1.25–1.36` (`N = 125`), `1.10–1.18` (`N = 216`), `1.04–1.13` (`N = 512`) at `T = 0.115`.
4. **`O(N²)` CDF memory and build scaling:** `solve.cpp` stores an `N × N` `double` array (`125 KB`, `373 KB`, `2.10 MB` at `N = 125, 216, 512`; `800 MB` at `N = 10,000`).
5. **NaN/Inf substring check bug:** `s.find(":nan") || s.find(":inf")` misses `:-nan` and `:-inf`. (Verified directly: 0 non-finite values exist anywhere in the 512 archived replicas.)
6. **Missing `p_swap` optimization, independent train/test split, and `N > 216` scaling:** `solve.cpp` tests only `p_swap ∈ {0.10, 0.25}` (not `0.20`), trains on a copy of the same configuration `b`, and omits `N ≥ 512` and crystallinity/overlap diagnostics.

---

## 3. Audit of All 4 Archived Production Shards (512 Replicas)

All 4 shards have `pc = 1366`, `target = 128`, `len = 128`, 512 unique seeds, 0 NaN/Inf, 79 points/trial up to `t_max = 127,730` sweeps, and `0/512` censored `τ_1/e` crossings. Total acceptance matches `p_swap * acc_swap + (1 - p_swap) * acc_disp` to `< 0.003` across all 8 state points. Thermodynamic consistency: `d⟨E_end⟩/dT` (`alg=1`) is `2.122, 2.133` (`N = 125`) and `2.079, 2.236` (`N = 216`) over `[0.090, 0.115]` and `[0.115, 0.140]`, agreeing with `Cv_ex = N Var(E/N)/T²`.

| `T` | `N` | `k` | `E_ref` | `ΔE_eq (z)` | `Cv_ex` | `τ_0.10 / τ_0.25 / τ_lrn` | `τ₁/τ₂` | `wτ₁/wτ₂` | `ESS 2/1` | `ESS 2/0` | `ESS 1/0` | `E[Δσ²·P]` gain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.065* | 125 | 6.50 | 0.28961 | -0.00873 (-6.64) | 2.341 | 12230 / 12734 / 11504 | 1.107±0.097 | 1.093±0.095 | 1.046 | 0.831 | 0.795 | 3.147× |
| 0.065* | 216 | 7.25 | 0.28823 | -0.00819 (-7.89) | 2.906 | 12245 / 11904 / 10666 | 1.116±0.079 | 1.104±0.079 | 1.059 | 0.927 | 0.876 | 3.368× |
| 0.090 | 125 | 6.50 | 0.34003 | -0.00110 (-0.65) | 2.531 | 5967 / 5050 / 4648 | 1.087±0.070 | 1.074±0.069 | 1.029 | 1.004 | 0.976 | 2.923× |
| 0.090 | 216 | 7.25 | 0.34152 | -0.00228 (-1.90) | 1.983 | 4662 / 4773 / 3911 | 1.220±0.072 | 1.207±0.071 | 1.158 | 0.960 | 0.829 | 3.051× |
| 0.115 | 125 | 6.50 | 0.39259 | +0.00100 (+0.51) | 1.975 | 2830 / 2647 / 2210 | 1.198±0.063 | 1.186±0.062 | 1.137 | 1.011 | 0.889 | 2.754× |
| 0.115 | 216 | 7.25 | 0.39418 | +0.00099 (+0.70) | 1.549 | 2262 / 2023 / 1759 | 1.151±0.044 | 1.141±0.044 | 1.094 | 1.044 | 0.954 | 2.856× |
| 0.140 | 125 | 6.50 | 0.44283 | +0.00142 (+0.64) | 1.785 | 1742 / 1550 / 1362 | 1.138±0.046 | 1.129±0.046 | 1.081 | 1.012 | 0.937 | 2.618× |
| 0.140 | 216 | 7.25 | 0.44554 | -0.00012 (-0.07) | 1.829 | 1290 / 1180 / 1019 | 1.158±0.048 | 1.150±0.048 | 1.102 | 1.031 | 0.936 | 2.709× |

`*` Aging / non-equilibrated at `20,000`-sweep preparation. `ESS` ratios are ratio-of-means `(B / ⟨τ⟩) / (⟨wall_s⟩ + ⟨train_s⟩)` at budget `B = 127,730` sweeps (with `train_s = 3.58–8.84 s`, `4.1–4.2%` of total `alg=2` time). Because `solve.cpp` has no cell list, a swap evaluates `~4N` pairs vs. `~2N` for a displacement, so `unif 0.10` beats `unif 0.25` in `ESS/s` at **every** state point (`ESS 1/0 = 0.795–0.976`). Paired `E_tail10(alg2 - alg1)` agrees within `|z| ≤ 2.13` across all 8 state points (and `|z| ≤ 0.18` at `T = 0.065`).

---

## 4. Fixes and Extended Benchmarks (`solve_fixed.cpp.gz`)

`solve_fixed.cpp.gz` fixes all six items: `std::isfinite()` emission checks; exact `O(N)`-memory 16-bin rejection sampler (`ExactBinnedSampler`); fixed `k = 7.0` with COM-subtracted `F_s`; independent training replica; `p_swap` sweep + zero-training hard cutoff (`|Δσ| < 0.15`); `T = 0.065` extended equilibration; and `N = 125, 216, 512` scaling with `Q6_g` and `min(r/σ)`.

- **Exact `O(N)` sampler check (`exact_sampler_verify.json.gz`):** `EXACT_RANGE_COVER_N125: all_pairs_covered=true max_w_over_ub=1 max_weight_asym=0`. Empirical 16-bin TV error over `400,000` draws is `0.000777` (`N=125`, `rej_eff=0.521`) and `0.001994` (`N=216`, `rej_eff=0.511`). Memory shrinks by `2.54×` (`N=125`: `49,256 B` vs `125,000 B`), `4.39×` (`N=216`: `84,928 B` vs `373,248 B`), and `10.44×` (`N=512`: `200,960 B` vs `2,097,152 B`).
- **`p_swap` sweep & zero-training cutoff (`fixed_sweep.json.gz`, `T = 0.090, N = 125, k = 7.0`, 16 replicas):**
  *Caveat:* `wall_s` in this local sweep was affected by concurrent CPU contention from a terminated pre-restart duplicate run; we compare only the contention-free observables (`sw_acc`, `τ_raw`, `τ_com`, `E_end`, `Q6_g`) and take clean wall-clock timings from the dedicated archived shards above.

| Protocol | `p_swap` | `sw_acc` | `τ_raw` | `τ_com` | `cens_com` | `Q6_g` |
|---|---:|---:|---:|---:|---:|---:|
| `unif_0.05` | 0.05 | 0.1149 | 6003±896 | 13722±1085 | 2/16 | 0.0461 |
| `unif_0.10` | 0.10 | 0.1150 | 5703±692 | 9899±1155 | 0/16 | 0.0424 |
| `unif_0.15` | 0.15 | 0.1148 | 4065±463 | 7992±1067 | 0/16 | 0.0447 |
| `unif_0.20` | 0.20 | 0.1149 | 4534±396 | 6665±702 | 0/16 | 0.0483 |
| `unif_0.25` | 0.25 | 0.1149 | 4744±452 | 7191±638 | 0/16 | 0.0457 |
| `cut0.15_0.10` | 0.10 | 0.2854 | 4460±571 | 7090±770 | 0/16 | 0.0444 |
| `cut0.15_0.20` | 0.20 | 0.2853 | 4390±422 | 7261±631 | 0/16 | 0.0434 |
| `lrn_0.10` | 0.10 | 0.1829 | 3916±305 | 7196±692 | 0/16 | 0.0493 |
| `lrn_0.20` | 0.20 | 0.1833 | 4410±437 | 7002±610 | 0/16 | 0.0434 |
| `lrn_0.25` | 0.25 | 0.1832 | 4534±438 | 6287±764 | 0/16 | 0.0445 |

  At `T = 0.090, N = 125` (`n = 16` replicas—the **only** state point where `unif_0.20` and `|Δσ| < 0.15` were run), point estimates of `τ_com` cluster in `~6,300–7,300` sweeps once `p_swap` is raised to `0.20` or restricted to `|Δσ| < 0.15` (`2.48×` acceptance). However, with only `n = 16` replicas, these ratios carry **wide uncertainty**, so "point estimates cluster" does **not** establish equivalence or rule out a modest `~20–30%` gain. Paired-replica percentile bootstrap 95% CIs (`n_boot = 20,000`, `seed = 1366`, computed in `verify.py` via resampling replica indices with replacement, ratio of means) and paired delta-method SEs are:

  | Ratio `τ_com(A) / τ_com(B)` | Point | Paired SE | 95% Bootstrap CI | Speedup / `τ_com` reduction excluded |
  |---|---:|---:|---:|---|
  | `unif_0.20 / lrn_0.25` | 1.060 | 0.165 | `[0.788, 1.413]` | `> 1.41×` (`> 29.2%` reduction) |
  | `unif_0.20 / lrn_0.20` | 0.952 | 0.109 | `[0.767, 1.185]` | `> 1.19×` (`> 15.6%` reduction) |
  | `unif_0.20 / lrn_0.10` | 0.926 | 0.086 | `[0.780, 1.105]` | `> 1.11×` (`> 9.5%` reduction) |
  | `cut0.15_0.10 / lrn_0.25` | 1.128 | 0.130 | `[0.909, 1.413]` | `> 1.41×` (`> 29.2%` reduction) |
  | `cut0.15_0.10 / lrn_0.20` | 1.013 | 0.131 | `[0.800, 1.299]` | `> 1.30×` (`> 23.0%` reduction) |
  | `cut0.15_0.10 / lrn_0.10` | 0.985 | 0.147 | `[0.743, 1.304]` | `> 1.30×` (`> 23.3%` reduction) |
  | `cut0.15_0.20 / lrn_0.25` | 1.155 | 0.164 | `[0.880, 1.507]` | `> 1.51×` (`> 33.6%` reduction) |
  | `cut0.15_0.10 / unif_0.20` | 1.064 | 0.170 | `[0.784, 1.441]` | `> 1.44×` (`> 30.6%` reduction) |
  | `unif_0.25 / lrn_0.25` | 1.144 | 0.144 | `[0.910, 1.470]` | `> 1.47×` (`> 32.0%` reduction) |
  | `unif_0.10 / lrn_0.10` | 1.376 | 0.182 | `[1.058, 1.734]` | `> 1.73×` (`> 42.3%` reduction; CI `> 1`) |
  | `unif_0.10 / unif_0.20` | 1.485 | 0.163 | `[1.190, 1.801]` | `> 1.80×` (`> 44.5%` reduction; CI `> 1`) |
  | `unif_0.10 / cut0.15_0.10` | 1.396 | 0.216 | `[1.043, 1.863]` | `> 1.86×` (`> 46.3%` reduction; CI `> 1`) |

  Here a ratio `r = τ_com(A)/τ_com(B)` corresponds to a `τ_com` reduction of `1 - 1/r`. For the key comparison `unif_0.20 / lrn_0.25`, the 95% CI `[0.788, 1.413]` excludes speedups above `1.41×` (reductions `> 29.2%`), so **a `20–30%` speedup (`1.20–1.30×`, or `17–23%` reduction in `τ_com`) is not ruled out** at `n = 16` replicas (and similarly for `cut0.15_0.10 / lrn_0.25`, `[0.909, 1.413]`). Conversely, all three interventions (`unif_0.20`, `cut0.15_0.10`, `lrn_0.10`) clearly improve over untuned `unif_0.10` (all three 95% CIs lie strictly above `1.0`). Neither `unif_0.20` nor `|Δσ| < 0.15` was run at `N = 216` or `N = 512`, `T = 0.115`.

- **System-size scaling and equal-`p_swap` ratios (`fixed_scale.json.gz`, `T = 0.115, k = 7.0`, 0 censored, single shared training replica per size):**
  - `N = 125` (`n = 16`, `TR_SW = 2000`): `unif_0.10 τ_com = 3042±307` (`c/r=1.36`), `lrn_0.10 τ_com = 2098±214` (`c/r=1.36`); `unif_0.25 τ_com = 2606±197` (`c/r=1.25`, `Q6_g=0.0468`), `lrn_0.25 τ_com = 2303±170` (`c/r=1.25`, `Q6_g=0.0483`).
  - `N = 216` (`n = 16`, `TR_SW = 2000`): `unif_0.10 τ_com = 2842±141` (`c/r=1.14`), `lrn_0.10 τ_com = 2037±130` (`c/r=1.18`); `unif_0.25 τ_com = 2603±148` (`c/r=1.14`, `Q6_g=0.0337`), `lrn_0.25 τ_com = 1965±105` (`c/r=1.10`, `Q6_g=0.0329`).
  - `N = 512` (`n = 8`, `TR_SW = 500`): `unif_0.10 τ_com = 2633±91` (`c/r=1.06`), `lrn_0.10 τ_com = 2209±127` (`c/r=1.06`); `unif_0.25 τ_com = 2461±114` (`c/r=1.13`, `Q6_g=0.0226`), `lrn_0.25 τ_com = 1903±94` (`c/r=1.04`, `Q6_g=0.0213`).
  `τ_com` stays flat with `N`, `τ_com / τ_raw` decays as `~1 + c/N`, and `Q6_g` scales cleanly as `~1/√N`.

  At equal `p_swap`, `fixed_scale` **consistently favors the learned proposal in `τ_com`** across all three sizes (paired delta-method SE; paired percentile bootstrap 95% CI, `n_boot = 20,000`, `seed = 1366`):

  | `N` (`n`) | `τ_com(unif_0.10) / τ_com(lrn_0.10)` | `τ_com(unif_0.25) / τ_com(lrn_0.25)` | `τ_com(unif_0.10) / τ_com(lrn_0.25)` | `wall_s(u/l)` (`0.10` / `0.25`) |
  |---:|---:|---:|---:|---:|
  | 125 (16) | `1.450 ± 0.220` `[1.094, 1.940]` | `1.131 ± 0.127` `[0.910, 1.392]` | `1.321 ± 0.121` `[1.097, 1.561]` | `0.970` / `1.040` |
  | 216 (16) | `1.395 ± 0.090` `[1.230, 1.569]` | `1.325 ± 0.078` `[1.180, 1.480]` | `1.447 ± 0.099` `[1.284, 1.656]` | `1.099` / `0.958` |
  | 512 (8) | `1.192 ± 0.073` `[1.078, 1.352]` | `1.293 ± 0.098` `[1.138, 1.499]` | `1.383 ± 0.093` `[1.210, 1.544]` | `1.005` / `0.902` |

  Five of the six equal-`p_swap` 95% CIs lie strictly above `1.0` (only `N = 125, p_swap = 0.25` spans `1.0`). Two aspects matter for interpreting these ratios:
  1. **Comparison with the 64-replica archived shards at `T = 0.115` (`τ_raw`, `k = 6.50 / 7.25`):** In the shards, `τ_0/τ_2` (`unif_0.10 / lrn_0.25`) is `1.280` (`N = 125`) and `1.286` (`N = 216`), and `τ_1/τ_2` (`unif_0.25 / lrn_0.25`) is `1.198 ± 0.063` (`N = 125`) and `1.151 ± 0.044` (`N = 216`). In `fixed_scale` at `N = 216`, `τ_raw(unif_0.25)/τ_raw(lrn_0.25) = 1.274 ± 0.100` (`[1.092, 1.473]`), which is `1.13σ` above the shard value (`τ_com` ratio `1.325 ± 0.078` is `1.95σ` above it). Thus `fixed_scale` confirms a real, modest `~1.15–1.45×` equal-`p_swap` reduction in `τ_com` that persists to `N = 512` without growing dramatically with `N`. Notably, `unif_0.10 / lrn_0.10` is also elevated at `T = 0.090, N = 125` (`1.376 [1.058, 1.734]`): when `p_swap = 0.10` is low, boosting swap acceptance/jump size noticeably lowers `τ_com` relative to `unif_0.10`.
  2. **Scope and cost caveats:** `fixed_scale` omits both `unif_0.20` and the zero-training `|Δσ| < 0.15` cutoff, uses a single shared training replica per size (`train_s = 1.97 / 6.60 / 5.62 s` against `~13–40 s` short runs; `TR_SW = 500` at `N = 512` vs. `2000` at `N = 125, 216`), has small replica counts (`n = 16, 16, 8`), and shows substantial local `wall_s` spread (e.g., `26.9–37.3 s` for `lrn_0.10` at `N = 216`). At `N = 512`, `wall_s(unif_0.25)/wall_s(lrn_0.25) = 0.902` reduces the steady-state sweep factor `1.293×` to `1.166×` before amortizing `train_s`. Therefore, how much of the `1.19–1.40×` equal-`p_swap` `τ_com` gain at `N = 216, 512` would remain after tuning `p_swap` or applying `|Δσ| < 0.15` (and counting clean wall-clock + training cost) is **untested** by the current dataset.

---

## 5. Literature Context

All citations below were verified directly from arXiv abstract pages:

- **Ninarello, Berthier, and Coslovich** (*Phys. Rev. X* **7**, 021039 (2017), `arXiv:1704.08864`, DOI `10.1103/PhysRevX.7.021039`) introduced the optimized nonadditive (`ε = 0.2`) continuous `D^-3` polydisperse (`δ ≈ 23%`) inverse-12th-power soft-sphere model with $C^2$ cutoff at $r_c = 1.25\sigma_{ij}$ studied here, achieving over ten orders of magnitude equilibration speedup with swap MC over standard dynamics.
- **Berthier, Flenner, Fullerton, Scalliet, and Singh** (*J. Stat. Mech.* 064004 (2019), `arXiv:1811.12837`, DOI `10.1088/1742-5468/ab1910`) analyzed optimization of hybrid MD/swap-MC and continuous-diameter swap algorithms.
- **Jung, Biroli, and Berthier** (*Mach. Learn.: Sci. Technol.* **5**, 035053 (2024), `arXiv:2404.09914`, DOI `10.1088/2632-2153/ad6ca0`) showed that normalizing flows achieve large speedups over conventional MD and match parallel tempering / population annealing, while still falling far behind swap MC.
- **Galliano, Rende, and Coslovich** (*J. Chem. Phys.* **161**, 064503 (2024), `arXiv:2407.03275`, DOI `10.1063/5.0221221`) showed policy-guided RL Monte Carlo accelerates an additive soft-sphere mixture by two orders of magnitude over conventional MC, with limited speedup on Kob–Andersen.
- **Leoni, Ozawa, Russo, Yanagishima, Ninarello, et al.** (`arXiv:2605.02679`, DOI `10.1063/5.0341332`, 2026) review computational methods toward ultrastable glasses and their comparative efficiency and limitations.

Consistent with Jung et al. (2024) and Galliano et al. (2024), our audited results show that optimizing only the pairwise diameter-gap proposal distribution gives a modest `~1.1–1.45×` factor in sweeps at equal `p_swap` (`1.09–1.22×` vs. `unif_0.25` in the 512-replica archived shards; `1.19–1.45×` at `p_swap = 0.10` and `1.13–1.32×` at `p_swap = 0.25` in `fixed_scale` at `T = 0.115`, `N = 125–512`), which shrinks to `0.83–1.04×` in wall-clock `ESS/s` against `unif_0.10` once training and proposal overhead are counted in the archived shards. **At `T = 0.090, N = 125` (`n = 16` replicas) — the only state point where they were tested —** tuned uniform swap (`p_swap = 0.20`) and the zero-training `|Δσ| < 0.15` cutoff yield point estimates statistically indistinguishable from the learned sampler, though paired-bootstrap 95% CIs (`unif_0.20/lrn_0.25 = [0.788, 1.413]`, `cut0.15_0.10/lrn_0.25 = [0.909, 1.413]`) do not exclude a `~20–30%` gain (`> 29.2%` `τ_com` reduction is excluded). Because neither `p_swap = 0.20` nor `|Δσ| < 0.15` was run at `N = 216` or `N = 512`, `T = 0.115`, testing whether simple tuned/cutoff baselines absorb the `1.19–1.40×` equal-`p_swap` sweep gain at larger `N` — and whether expressive learned collective/nonlocal proposals can genuinely surpass optimized swap MC at large `N` and deeply supercooled `T < T_g` — remains open.

---

## 6. Verification and Tamper Resistance

`./verify.sh` runs `verify.py` (pure Python 3 stdlib, deterministic, byte-identical ×2, SHA-256 `194ec34e45a94c0ed533b766f763a881c6729fdd59448c76eef0d77abc005734`), validating all 13 `.gz` artifacts (`3,137,053` bytes gz / `7,711,608` bytes raw), computing paired-replica percentile bootstrap 95% CIs (`n_boot = 20,000`, `seed = 1366`) for `fixed_sweep.json.gz` and `fixed_scale.json.gz`, and rejecting **10/10** fail-closed tamper tests (`manifest_sha256_mismatch`, `E_ref_stationarity_break_T0140`, `T0065_aging_signal_erased`, `Fs_end_non_decay`, `training_counts_acc_mismatch`, `cdf_asymmetry_nonzero`, `crystalline_Q6_fcc`, `particle_overlap_min_rs`, `exact_sampler_tv_spike`, `com_drift_scaling_inverted`).
