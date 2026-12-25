#!/usr/bin/env python3
"""Pure-stdlib verification suite for PC-1366 (swap MC vs learned diameter-gap sampler).

Verifies:
  1. SHA-256 and byte sizes of all 13 .gz files listed in data/manifest.json.
  2. Structural completeness of all 4 archived production shards (512 replicas, 0 NaN/Inf).
  3. Analytic physics invariants: D^-3 polydispersity, cutoff safety, exact C^2 potential
     continuity at r/sigma = 1.25.
  4. Acceptance decomposition, thermodynamic consistency (Cv_ex vs d<E>/dT), T=0.065
     non-equilibration (z < -6), T=0.115/0.140 stationarity (|z| < 2), paired tau_1/e
     speedups, wall-clock ESS/s (incl. train_seconds), and E[da^2 * P_acc] gain ratio.
  5. Local differential verification artifacts: diag_db.json.gz (detailed balance, g(r),
     Q6, min r/sigma, reciprocal S(q)), exact_sampler_verify.json.gz (O(N) vs O(N^2)
     sampler), fixed_sweep.json.gz (p_swap & zero-training cut0.15), fixed_eq65.json.gz
     (T=0.065 extended equilibration), and fixed_scale.json.gz (N=125/216/512 scaling).
  6. 10 fail-closed tamper tests perturbing real physics observables & digests.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import os
import random
import statistics as st
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")


def load_gz_json(name: str):
    with gzip.open(os.path.join(DATA, name), "rt", encoding="utf-8") as f:
        return json.load(f)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"CHECK_FAIL: {msg}")


def tau_cross(ser, thr: float = math.exp(-1.0)) -> float:
    for i in range(1, len(ser)):
        if ser[i][1] <= thr:
            t0, f0 = ser[i - 1][0], ser[i - 1][1]
            t1, f1 = ser[i][0], ser[i][1]
            if f0 > f1 and f0 > 0.0 and f1 > 0.0:
                return t0 * ((t1 / t0) ** ((f0 - thr) / (f0 - f1)))
            return float(t1)
    raise ValueError("tau_cross censored")


def paired_ratio_se(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    n = len(xs)
    vx = st.variance(xs) / n
    vy = st.variance(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (n * (n - 1))
    r = my / mx
    se = abs(r) * math.sqrt(max(0.0, vx / (mx * mx) + vy / (my * my) - 2.0 * cov / (mx * my)))
    return r, se


def make_boot_indices(n: int, n_boot: int = 20000, seed: int = 1366):
    rng = random.Random(seed)
    return [rng.choices(range(n), k=n) for _ in range(n_boot)]


def paired_ratio_stats(num, den, boot_idx):
    # Ratio of means mean(num) / mean(den) with paired delta-method SE
    # and paired percentile bootstrap 95% CI (resampling replica indices).
    r, se = paired_ratio_se(den, num)
    vals = sorted(sum(num[i] for i in ix) / sum(den[i] for i in ix) for ix in boot_idx)
    nb = len(vals)

    def quantile(p: float) -> float:
        pos = p * (nb - 1)
        lo = int(pos)
        hi = min(lo + 1, nb - 1)
        return vals[lo] + (pos - lo) * (vals[hi] - vals[lo])

    ci_lo = quantile(0.025)
    ci_hi = quantile(0.975)
    return {
        "ratio": r,
        "se": se,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "max_reduction_excluded_above": 1.0 - 1.0 / ci_hi,
    }


def polydisp_diameters(n: int):
    a = [1.0 / math.sqrt(1.0 - (i + 0.5) / n * (1.0 - 0.45 * 0.45)) for i in range(n)]
    m = sum(a) / n
    return [u / m for u in a]


def pair_potential(r: float) -> float:
    r2 = r * r
    c = 1.5625
    if r2 >= c:
        return 0.0
    u = 1.0 / r2
    z = r2 / c
    return (u * u * u) ** 2 - (1.0 / c) ** 6 * (28.0 - 48.0 * z + 21.0 * z * z)


def check_manifest(manifest, data_dir: str) -> None:
    check(manifest["problem_id"] == "PC-001366", "manifest problem_id")
    check(manifest["file_count"] == len(manifest["files"]) == 13, "manifest file_count")
    for rec in manifest["files"]:
        p = os.path.join(data_dir, rec["file"])
        check(os.path.isfile(p), f"missing {rec['file']}")
        gz_b = open(p, "rb").read()
        raw_b = gzip.decompress(gz_b)
        check(len(gz_b) == rec["gz_bytes"], f"gz_bytes mismatch {rec['file']}")
        check(len(raw_b) == rec["raw_bytes"], f"raw_bytes mismatch {rec['file']}")
        check(hashlib.sha256(gz_b).hexdigest() == rec["gz_sha256"], f"gz_sha256 mismatch {rec['file']}")
        check(hashlib.sha256(raw_b).hexdigest() == rec["raw_sha256"], f"raw_sha256 mismatch {rec['file']}")


def validate_analytic_model() -> dict:
    # Check exact C^2 potential continuity at rc = 1.25 analytically
    c = 1.5625
    f1 = 1.0 - (28.0 - 48.0 + 21.0)
    fp1 = -6.0 - (-48.0 + 42.0)
    fpp1 = 42.0 - 42.0
    check(f1 == 0.0 and fp1 == 0.0 and fpp1 == 0.0, "C2 cutoff analytic identity")
    check(abs(pair_potential(1.25)) == 0.0, "pair_potential(1.25)==0")
    check(abs(pair_potential(1.25 - 1e-4)) < 1e-9, "pair_potential near rc")
    diam = {}
    for n in (125, 216, 512, 1000):
        a = polydisp_diameters(n)
        mean_a = sum(a) / n
        delta = math.sqrt(sum((u - 1.0) ** 2 for u in a) / n)
        max_sig = max(0.5 * (u + v) * (1.0 - 0.2 * abs(u - v)) for u in a for v in a)
        max_rc2 = (1.25 * max_sig) ** 2
        check(abs(mean_a - 1.0) < 1e-12, f"mean diameter != 1 for N={n}")
        check(0.228 < delta < 0.231, f"polydispersity delta out of range for N={n}: {delta}")
        check(max_rc2 < 6.0, f"cutoff guard y>=6 violated for N={n}: {max_rc2}")
        diam[n] = {
            "a_min": min(a),
            "a_max": max(a),
            "ratio": min(a) / max(a),
            "delta": delta,
            "max_rc2": max_rc2,
        }
    return diam


def validate_shards(shards) -> dict:
    check(len(shards) == 4, "expected 4 shards")
    all_seeds = set()
    state_points = []
    e_means = {125: {}, 216: {}}
    for sh, d in enumerate(shards):
        check(d["pc"] == 1366, f"shard {sh} pc")
        check(d["shard"] == sh, f"shard {sh} index")
        check(d["target"] == 128 and len(d["replicas"]) == 128, f"shard {sh} count")
        T_exp = round(0.065 + 0.025 * sh, 6)
        for r in d["replicas"]:
            all_seeds.add(r["seed"])
            check(abs(r["T"] - T_exp) < 1e-9, f"T mismatch in shard {sh}")
            check(r["N"] in (125, 216), f"unexpected N={r['N']}")
            check(math.isfinite(r["E_ref"]) and math.isfinite(r["train_seconds"]) and r["train_seconds"] > 0.0, "non-finite ref")
            check(len(r["training_counts"]) == 32, "training_counts len")
            check(len(r["trials"]) == 3, "trials len")
            k_exp = 6.5 if r["N"] == 125 else 7.25
            check(abs(r["k"] - k_exp) < 1e-9, f"k mismatch for N={r['N']}: {r['k']}")
            for alg, tr in enumerate(r["trials"]):
                p_exp = 0.1 if alg == 0 else 0.25
                check(abs(tr["p_swap"] - p_exp) < 1e-9, "p_swap mismatch")
                check(int(tr["learned"]) == (1 if alg == 2 else 0), "learned flag mismatch")
                ser = tr["series"]
                check(len(ser) == 79 and ser[-1][0] == 127730, f"series length/tmax {len(ser)}")
                for row in ser:
                    check(len(row) == 5 and all(math.isfinite(float(x)) for x in row), "non-finite series row")
                    check(0.0 <= row[3] <= 1.0, "acc out of [0,1]")
                    check(row[4] > 0.0, "non-positive wall_s")
        for N in (125, 216):
            sub = [r for r in d["replicas"] if r["N"] == N]
            check(len(sub) == 64, f"shard {sh} N={N} count")
            T = sub[0]["T"]
            a = polydisp_diameters(N)
            # Check acceptance decomposition consistency (alg=0, alg=1 vs training_counts)
            tc_acc = [
                sum(r["training_counts"][2 * b + 1] for b in range(16))
                / sum(r["training_counts"][2 * b] for b in range(16))
                for r in sub
            ]
            acc_end = [[r["trials"][alg]["series"][-1][3] for r in sub] for alg in range(3)]
            implied_disp = (st.mean(acc_end[0]) - 0.1 * st.mean(tc_acc)) / 0.9
            pred_alg1 = 0.25 * st.mean(tc_acc) + 0.75 * implied_disp
            check(abs(pred_alg1 - st.mean(acc_end[1])) < 0.003, f"acc decomposition mismatch T={T} N={N}")
            implied_lrn_swap = (st.mean(acc_end[2]) - 0.75 * implied_disp) / 0.25
            check(implied_lrn_swap > st.mean(tc_acc) * 1.45, f"learned swap acc not elevated T={T} N={N}")

            # Equilibrium / non-equilibration z-score (tail-10 avg minus E_ref)
            et = [[st.mean(p[2] for p in r["trials"][alg]["series"][-10:]) for r in sub] for alg in range(3)]
            de_eq = [et[1][i] - sub[i]["E_ref"] for i in range(64)]
            de_eq_m = st.mean(de_eq)
            de_eq_se = st.stdev(de_eq) / math.sqrt(64)
            z_eq = de_eq_m / de_eq_se
            if abs(T - 0.065) < 1e-6:
                check(z_eq < -6.0, f"T=0.065 aging signal missing: z={z_eq}")
            elif T >= 0.115 - 1e-6:
                check(abs(z_eq) < 2.0, f"T={T} not stationary: z={z_eq}")

            # Final Fs decays to ~0 across all protocols
            for alg in range(3):
                fs_end_m = st.mean(r["trials"][alg]["series"][-1][1] for r in sub)
                check(abs(fs_end_m) < 0.02, f"Fs_end not decayed: {fs_end_m}")

            # Paired E agreement between learned (alg=2) and uniform (alg=1)
            d21 = [et[2][i] - et[1][i] for i in range(64)]
            d21_m = st.mean(d21)
            d21_se = st.stdev(d21) / math.sqrt(64)
            check(abs(d21_m / d21_se) < 3.0, f"E_tail10(2-1) discrepancy T={T} N={N}")

            # Tau_1/e, wall_s, ESS/s (ratio of means, incl. train_seconds)
            taus = [[tau_cross(r["trials"][alg]["series"]) for r in sub] for alg in range(3)]
            ws = [[r["trials"][alg]["series"][-1][4] for r in sub] for alg in range(3)]
            trs = [r["train_seconds"] for r in sub]
            B = sub[0]["trials"][0]["series"][-1][0]
            sps = [[ws[alg][i] / B for i in range(64)] for alg in range(3)]
            wtau = [[taus[alg][i] * sps[alg][i] for i in range(64)] for alg in range(3)]
            tau12, tau12_se = paired_ratio_se(taus[2], taus[1])
            wtau12, wtau12_se = paired_ratio_se(wtau[2], wtau[1])
            check(tau12 > 1.0, f"expected tau1 > tau2 at T={T} N={N}")
            eps_rom = [(B / st.mean(taus[alg])) / (st.mean(ws[alg]) + (st.mean(trs) if alg == 2 else 0.0)) for alg in range(3)]
            # At every state point alg=0 (p=0.10) beats alg=1 (p=0.25) in ESS/s_rom
            check(eps_rom[1] / eps_rom[0] < 1.0, f"expected alg=0 to beat alg=1 in ESS/s at T={T} N={N}")

            # Expected squared diameter change per swap attempt E[da^2 * P_hat(acc)]
            eu_sum, el_sum = 0.0, 0.0
            for r in sub:
                tc = r["training_counts"]
                probs = [(tc[2 * j + 1] + 1.0) / (tc[2 * j] + 2.0) for j in range(16)]
                eu = el_num = el_den = 0.0
                for u in a:
                    for v in a:
                        da = abs(u - v)
                        j = min(15, int(20.0 * da))
                        p = probs[j]
                        w = 0.005 + 400.0 * da * da * p
                        eu += da * da * p
                        el_num += w * da * da * p
                        el_den += w
                eu_sum += eu / (N * N)
                el_sum += el_num / el_den
            da2_ratio = el_sum / eu_sum
            check(2.5 < da2_ratio < 3.6, f"E[da^2*acc] ratio unexpected: {da2_ratio}")

            e_end_1 = [r["trials"][1]["series"][-1][2] for r in sub]
            cv_ex = N * st.variance(e_end_1) / (T * T)
            e_means[N][T] = st.mean(e_end_1)
            state_points.append({
                "T": T,
                "N": N,
                "n_rep": 64,
                "k": sub[0]["k"],
                "E_ref": st.mean(r["E_ref"] for r in sub),
                "E_tail10_alg1": st.mean(et[1]),
                "dE_eq_alg1": de_eq_m,
                "dE_eq_se": de_eq_se,
                "z_eq_alg1": z_eq,
                "dE_21_tail10": d21_m,
                "dE_21_se": d21_se,
                "Cv_ex_alg1": cv_ex,
                "train_s": st.mean(trs),
                "train_swap_acc": st.mean(tc_acc),
                "implied_lrn_swap_acc": implied_lrn_swap,
                "implied_disp_acc": implied_disp,
                "wall_s": [st.mean(ws[alg]) for alg in range(3)],
                "tau": [st.mean(taus[alg]) for alg in range(3)],
                "tau1_over_tau2": tau12,
                "tau1_over_tau2_se": tau12_se,
                "wtau1_over_wtau2": wtau12,
                "wtau1_over_wtau2_se": wtau12_se,
                "ess_s_rom": eps_rom,
                "ess_ratio_2_over_1": eps_rom[2] / eps_rom[1],
                "ess_ratio_2_over_0": eps_rom[2] / eps_rom[0],
                "ess_ratio_1_over_0": eps_rom[1] / eps_rom[0],
                "da2_acc_unif": eu_sum / 64.0,
                "da2_acc_lrn": el_sum / 64.0,
                "da2_acc_ratio": da2_ratio,
            })
    check(len(all_seeds) == 512, f"expected 512 unique seeds, got {len(all_seeds)}")
    # Thermodynamic consistency check: d<E/N>/dT in [0.090, 0.140] matches Cv_ex (~1.5 - 2.6)
    dEdT = {}
    for N in (125, 216):
        s_lo = (e_means[N][0.115] - e_means[N][0.090]) / 0.025
        s_hi = (e_means[N][0.140] - e_means[N][0.115]) / 0.025
        check(1.6 < s_lo < 2.6 and 1.6 < s_hi < 2.6, f"dE/dT out of range N={N}: {s_lo}, {s_hi}")
        dEdT[N] = {"0.090_0.115": s_lo, "0.115_0.140": s_hi}
    return {"state_points": state_points, "dEdT_alg1": dEdT}


def validate_diag_db(db) -> dict:
    pot = db["potential"]
    check(pot["v_rc"] == 0.0 and abs(pot["v_rc_minus_1e4"]) < 1e-9, "potential rc")
    check(abs(pot["vp_rc_minus_1e4"]) < 1e-4, "potential v'(rc)")
    check(abs(pot["vpp_rc_minus_1e4"]) < 0.03, "potential v''(rc)")
    dbc = db["db_check_T0140_N125"]
    check(dbc["max_cdf_asym"] == 0.0, "CDF asymmetry != 0")
    check(dbc["bijection_failures"] == 0, "bijection failures != 0")
    gd = dbc["gr_diff"]
    check(gd["lrn25_vs_unif25_mean"] < 0.015 and gd["lrn25_vs_noswap_mean"] < 0.015, "g(r) mismatch")
    prots = dbc["protocols"]
    check(len(prots) == 4, "db protocols len")
    es = [p["E_per_N"] for p in prots]
    check(max(es) - min(es) < 0.003, f"db E/N spread too large: {es}")
    for p in prots:
        check(p["Q6_g"] < 0.08, f"crystalline Q6_g: {p}")
        check(p["min_rs"] > 0.90, f"overlap min_rs: {p}")
    peak125 = max(dbc["sq_bins"], key=lambda x: x[1])[0]
    check(6.75 <= peak125 <= 7.25, f"unexpected N=125 S(q) peak: {peak125}")

    eq = db["eq_cryst_T0065_N216"]
    check(eq["E_20k"] > eq["E_60k"] > eq["E_100k"], "N=216 T=0.065 energy not decreasing")
    check(eq["Q6_g"] < 0.05, f"N=216 T=0.065 crystalline Q6_g: {eq['Q6_g']}")
    check(eq["min_rs"] > 0.95, f"N=216 T=0.065 overlap: {eq['min_rs']}")
    peak216 = max(eq["sq_bins"], key=lambda x: x[1])[0]
    check(6.75 <= peak216 <= 7.25, f"unexpected N=216 S(q) peak: {peak216}")
    return {
        "max_cdf_asym": dbc["max_cdf_asym"],
        "bijection_failures": dbc["bijection_failures"],
        "E_spread_T0140": max(es) - min(es),
        "gr_lrn_vs_unif_mean": gd["lrn25_vs_unif25_mean"],
        "gr_lrn_vs_noswap_mean": gd["lrn25_vs_noswap_mean"],
        "com_msd_8000sw": dbc["com_msd_8000sw"],
        "sq_peak_125": peak125,
        "sq_peak_216": peak216,
        "eq216_E_20k": eq["E_20k"],
        "eq216_E_60k": eq["E_60k"],
        "eq216_E_100k": eq["E_100k"],
        "eq216_Q6_g": eq["Q6_g"],
        "eq216_min_rs": eq["min_rs"],
    }


def validate_fixed_suites(esv, swp, eq65, scl, compute_boot: bool = True) -> dict:
    # 1. ExactBinnedSampler verification
    lines = esv["stdout"]
    check(any("EXACT_RANGE_COVER_N125: all_pairs_covered=true" in ln and "max_weight_asym=0" in ln for ln in lines), "range cover / sym")
    mem_ratios = {}
    tv_bins = {}
    for ln in lines:
        if ln.startswith("VERIFY "):
            kv = dict(tok.split("=", 1) for tok in ln.split()[1:])
            n = int(kv["N"])
            mem_ratios[n] = float(kv["mem_ratio"])
            tv_bins[n] = float(kv["tv_16bin"])
            check(kv["exact_Z_relerr"] == "ok", f"exact_Z failed N={n}")
            if n <= 216:
                check(tv_bins[n] < 0.005, f"TV distance too large N={n}: {tv_bins[n]}")
    check(mem_ratios[125] < mem_ratios[216] < mem_ratios[512] and mem_ratios[512] > 10.0, "mem_ratio scaling")

    boot_cache = {}
    if compute_boot:
        boot_cache[8] = make_boot_indices(8, 20000, 1366)
        boot_cache[16] = make_boot_indices(16, 20000, 1366)

    # 2. Sweep (T=0.090, N=125)
    check(swp["N"] == 125 and abs(swp["T"] - 0.090) < 1e-9 and len(swp["rows"]) == 16, "sweep header")
    swp_sum = {}
    swp_tc = {}
    for ci in range(len(swp["rows"][0]["protocols"])):
        nm = swp["rows"][0]["protocols"][ci]["name"]
        acc = st.mean(r["protocols"][ci]["sw_acc"] for r in swp["rows"])
        tr = [r["protocols"][ci]["tau_raw"] for r in swp["rows"] if r["protocols"][ci]["tau_raw"] > 0]
        tc_all = [r["protocols"][ci]["tau_com"] for r in swp["rows"]]
        tc = [x for x in tc_all if x > 0]
        q6 = st.mean(r["protocols"][ci]["Q6_g"] for r in swp["rows"])
        check(q6 < 0.08, f"sweep Q6_g {nm}")
        check(len(tr) == 16 and len(tc) >= 14, f"sweep censoring {nm}")
        swp_sum[nm] = {"sw_acc": acc, "tau_raw": st.mean(tr), "tau_com": st.mean(tc), "cens_com": 16 - len(tc)}
        if len(tc) == 16:
            swp_tc[nm] = tc_all
    check(swp_sum["cut0.15_0.10"]["sw_acc"] > swp_sum["lrn_0.10"]["sw_acc"] > swp_sum["unif_0.10"]["sw_acc"], "acc ordering")
    check(swp_sum["unif_0.20"]["tau_com"] < swp_sum["unif_0.10"]["tau_com"], "unif_0.20 improves tau_com over 0.10")
    check(abs(swp_sum["cut0.15_0.10"]["tau_com"] - swp_sum["lrn_0.10"]["tau_com"]) < 500.0, "cut0.15 near lrn_0.10 at T=0.090, N=125")

    swp_ratios = {}
    if compute_boot:
        idx16 = boot_cache[16]
        swp_pairs = [
            ("unif_0.20", "lrn_0.25"),
            ("unif_0.20", "lrn_0.20"),
            ("unif_0.20", "lrn_0.10"),
            ("cut0.15_0.10", "lrn_0.25"),
            ("cut0.15_0.10", "lrn_0.20"),
            ("cut0.15_0.10", "lrn_0.10"),
            ("cut0.15_0.20", "lrn_0.25"),
            ("cut0.15_0.20", "lrn_0.20"),
            ("cut0.15_0.10", "unif_0.20"),
            ("unif_0.25", "lrn_0.25"),
            ("unif_0.10", "lrn_0.10"),
            ("unif_0.10", "unif_0.20"),
            ("unif_0.10", "cut0.15_0.10"),
        ]
        for a, b in swp_pairs:
            swp_ratios[f"{a}_over_{b}"] = paired_ratio_stats(swp_tc[a], swp_tc[b], idx16)
        u20_l25 = swp_ratios["unif_0.20_over_lrn_0.25"]
        check(0.70 < u20_l25["ci95_lo"] < 1.0 < u20_l25["ci95_hi"] < 1.60, f"unif_0.20/lrn_0.25 CI unexpected: {u20_l25}")
        check(swp_ratios["unif_0.10_over_lrn_0.10"]["ci95_lo"] > 1.0, "expected unif_0.10/lrn_0.10 CI > 1 at T=0.090, N=125")

    # 3. Extended equilibration T=0.065 (N=125)
    rows65 = eq65["rows"]
    e20 = st.mean(r["E_20k"] for r in rows65)
    e68 = st.mean(r["E_68k"] for r in rows65)
    check(e20 > e68 + 0.008, f"eq65 E did not drop: {e20} -> {e68}")
    check(st.mean(r["Q6_g0"] for r in rows65) < 0.06, "eq65 Q6_g0")
    check(min(r["min_rs0"] for r in rows65) > 0.95, "eq65 min_rs0")

    # 4. System-size scaling N=125, 216, 512 (T=0.115, k=7.0)
    scl_sum = {}
    scl_ratios = {}
    for sz in scl["sizes"]:
        N = sz["N"]
        rows = sz["rows"]
        mr = sz["n2_mem_bytes"] / sz["eb_mem_bytes"]
        d = {}
        tc_by = {}
        tr_by = {}
        for ci in range(4):
            nm = rows[0]["protocols"][ci]["name"]
            tr = [r["protocols"][ci]["tau_raw"] for r in rows]
            tc = [r["protocols"][ci]["tau_com"] for r in rows]
            check(all(x > 0 for x in tr) and all(x > 0 for x in tc), f"scale censored N={N} {nm}")
            q6 = st.mean(r["protocols"][ci]["Q6_g"] for r in rows)
            mrs = min(r["protocols"][ci]["min_rs"] for r in rows)
            check(mrs > 0.90, f"scale overlap N={N} {nm}")
            d[nm] = {
                "sw_acc": st.mean(r["protocols"][ci]["sw_acc"] for r in rows),
                "tau_raw": st.mean(tr),
                "tau_com": st.mean(tc),
                "com_over_raw": st.mean(tc) / st.mean(tr),
                "wall_s": st.mean(r["protocols"][ci]["wall_s"] for r in rows),
                "Q6_g": q6,
            }
            tc_by[nm] = tc
            tr_by[nm] = tr
        scl_sum[N] = {"n_rep": len(rows), "mem_ratio": mr, "train_s": sz["train_seconds"], "protocols": d}
        if compute_boot:
            idx = boot_cache[len(rows)]
            r_dict = {}
            for a, b in [
                ("unif_0.10", "lrn_0.10"),
                ("unif_0.25", "lrn_0.25"),
                ("unif_0.10", "lrn_0.25"),
                ("unif_0.25", "unif_0.10"),
                ("lrn_0.25", "lrn_0.10"),
            ]:
                r_dict[f"{a}_over_{b}"] = paired_ratio_stats(tc_by[a], tc_by[b], idx)
            r_dict["tau_raw_unif_0.10_over_lrn_0.10"] = paired_ratio_stats(tr_by["unif_0.10"], tr_by["lrn_0.10"], idx)
            r_dict["tau_raw_unif_0.25_over_lrn_0.25"] = paired_ratio_stats(tr_by["unif_0.25"], tr_by["lrn_0.25"], idx)
            check(r_dict["unif_0.10_over_lrn_0.10"]["ratio"] > 1.1 and r_dict["unif_0.25_over_lrn_0.25"]["ratio"] > 1.1, f"scale equal-p ratio unexpected N={N}")
            scl_ratios[N] = r_dict
    # Verify COM-drift artifact shrinks from N=125 to N=512 and Q6_g shrinks as ~1/sqrt(N)
    check(scl_sum[125]["protocols"]["unif_0.10"]["com_over_raw"] > scl_sum[512]["protocols"]["unif_0.10"]["com_over_raw"], "COM drift should shrink with N")
    check(scl_sum[125]["protocols"]["unif_0.25"]["Q6_g"] > scl_sum[216]["protocols"]["unif_0.25"]["Q6_g"] > scl_sum[512]["protocols"]["unif_0.25"]["Q6_g"], "Q6_g should shrink with N")
    return {
        "bootstrap": {"method": "paired_percentile", "n_boot": 20000, "seed": 1366},
        "mem_ratios": mem_ratios,
        "tv_bins": tv_bins,
        "sweep_T0090_N125": swp_sum,
        "sweep_T0090_N125_tau_com_ratios": swp_ratios,
        "eq65_E_20k": e20,
        "eq65_E_68k": e68,
        "scale_T0115": scl_sum,
        "scale_T0115_tau_com_ratios": scl_ratios,
    }


def run_tamper_tests(manifest, shards, db, esv, swp, eq65, scl) -> list[str]:
    tests = []

    def expect_fail(name: str, fn):
        try:
            fn()
        except (ValueError, AssertionError, KeyError, ZeroDivisionError):
            tests.append(name)
            return
        raise RuntimeError(f"TAMPER_TEST_FAILED_TO_REJECT: {name}")

    # 1. Manifest SHA-256 tamper
    def t1():
        m = copy.deepcopy(manifest)
        m["files"][0]["gz_sha256"] = "0" * 64
        check_manifest(m, DATA)
    expect_fail("manifest_sha256_mismatch", t1)

    # 2. Shift E_ref at T=0.140 to break stationarity check
    def t2():
        s = copy.deepcopy(shards)
        for r in s[3]["replicas"]:
            if r["N"] == 125:
                r["E_ref"] += 0.05
        validate_shards(s)
    expect_fail("E_ref_stationarity_break_T0140", t2)

    # 3. Erase aging drop at T=0.065
    def t3():
        s = copy.deepcopy(shards)
        for r in s[0]["replicas"]:
            if r["N"] == 125:
                for p in r["trials"][1]["series"][-10:]:
                    p[2] = r["E_ref"]
        validate_shards(s)
    expect_fail("T0065_aging_signal_erased", t3)

    # 4. Corrupt Fs(t) so it fails to decay
    def t4():
        s = copy.deepcopy(shards)
        for r in s[2]["replicas"]:
            r["trials"][0]["series"][-1][1] = 0.50
        validate_shards(s)
    expect_fail("Fs_end_non_decay", t4)

    # 5. Break acceptance decomposition in training_counts
    def t5():
        s = copy.deepcopy(shards)
        for r in s[1]["replicas"]:
            r["training_counts"][1] = 0.99 * r["training_counts"][0]
        validate_shards(s)
    expect_fail("training_counts_acc_mismatch", t5)

    # 6. Inject non-zero CDF asymmetry in DB check
    def t6():
        d = copy.deepcopy(db)
        d["db_check_T0140_N125"]["max_cdf_asym"] = 1e-4
        validate_diag_db(d)
    expect_fail("cdf_asymmetry_nonzero", t6)

    # 7. Inject crystalline Q6_g = 0.57 (FCC)
    def t7():
        d = copy.deepcopy(db)
        d["eq_cryst_T0065_N216"]["Q6_g"] = 0.57
        validate_diag_db(d)
    expect_fail("crystalline_Q6_fcc", t7)

    # 8. Inject particle overlap min_rs = 0.40
    def t8():
        d = copy.deepcopy(db)
        d["eq_cryst_T0065_N216"]["min_rs"] = 0.40
        validate_diag_db(d)
    expect_fail("particle_overlap_min_rs", t8)

    # 9. Inject large TV distance in ExactBinnedSampler check
    def t9():
        e = copy.deepcopy(esv)
        e["stdout"] = [ln.replace("tv_16bin=0.000777462", "tv_16bin=0.05") for ln in e["stdout"]]
        validate_fixed_suites(e, swp, eq65, scl, compute_boot=False)
    expect_fail("exact_sampler_tv_spike", t9)

    # 10. Invert COM-drift scaling with N
    def t10():
        sc = copy.deepcopy(scl)
        for r in sc["sizes"][2]["rows"]:
            r["protocols"][0]["tau_com"] = r["protocols"][0]["tau_raw"] * 2.0
        validate_fixed_suites(esv, swp, eq65, sc, compute_boot=False)
    expect_fail("com_drift_scaling_inverted", t10)

    return tests


def main() -> int:
    manifest = json.load(open(os.path.join(DATA, "manifest.json"), "r", encoding="utf-8"))
    check_manifest(manifest, DATA)
    diam = validate_analytic_model()
    shards = [load_gz_json(f"results_{sh}.json.gz") for sh in range(4)]
    sh_res = validate_shards(shards)
    db = load_gz_json("diag_db.json.gz")
    db_res = validate_diag_db(db)
    esv = load_gz_json("exact_sampler_verify.json.gz")
    swp = load_gz_json("fixed_sweep.json.gz")
    eq65 = load_gz_json("fixed_eq65.json.gz")
    scl = load_gz_json("fixed_scale.json.gz")
    fx_res = validate_fixed_suites(esv, swp, eq65, scl)
    tamper = run_tamper_tests(manifest, shards, db, esv, swp, eq65, scl)

    print("PC-1366 VERIFICATION: PASS")
    print(f"MANIFEST: files={manifest['file_count']} gz_bytes={manifest['total_gz_bytes']} raw_bytes={manifest['total_raw_bytes']}")
    print(f"POLYDISPERSITY: N125_delta={diam[125]['delta']:.5f} N216_delta={diam[216]['delta']:.5f} N512_delta={diam[512]['delta']:.5f} max_rc2_N1000={diam[1000]['max_rc2']:.5f}<6")
    print("SHARDS: 4 shards, 512 unique seeds, 0 NaN/Inf, 79 pts/trial, t_max=127730")
    print("STATE_POINTS (archived solve.cpp):")
    for sp in sh_res["state_points"]:
        print(
            f"  T={sp['T']:.3f} N={sp['N']} k={sp['k']:.2f} "
            f"E_ref={sp['E_ref']:.5f} dE_eq={sp['dE_eq_alg1']:+.5f}({sp['z_eq_alg1']:+.2f}s) "
            f"Cv_ex={sp['Cv_ex_alg1']:.3f} "
            f"tau=[{sp['tau'][0]:.1f},{sp['tau'][1]:.1f},{sp['tau'][2]:.1f}] "
            f"tau1/2={sp['tau1_over_tau2']:.3f}+/-{sp['tau1_over_tau2_se']:.3f} "
            f"wtau1/2={sp['wtau1_over_wtau2']:.3f}+/-{sp['wtau1_over_wtau2_se']:.3f} "
            f"ESS_2/1={sp['ess_ratio_2_over_1']:.3f} ESS_2/0={sp['ess_ratio_2_over_0']:.3f} ESS_1/0={sp['ess_ratio_1_over_0']:.3f} "
            f"da2_gain={sp['da2_acc_ratio']:.3f}x"
        )
    print(
        f"dE/dT (alg=1): N125=[{sh_res['dEdT_alg1'][125]['0.090_0.115']:.3f},{sh_res['dEdT_alg1'][125]['0.115_0.140']:.3f}] "
        f"N216=[{sh_res['dEdT_alg1'][216]['0.090_0.115']:.3f},{sh_res['dEdT_alg1'][216]['0.115_0.140']:.3f}]"
    )
    print(
        f"DB_CHECK (T=0.140,N=125): max_cdf_asym={db_res['max_cdf_asym']:.1f} bijection_failures={db_res['bijection_failures']} "
        f"E_spread={db_res['E_spread_T0140']:.5f} gr_mean_lrn_unif={db_res['gr_lrn_vs_unif_mean']:.5f} "
        f"gr_mean_lrn_noswap={db_res['gr_lrn_vs_noswap_mean']:.5f} sq_peak_125={db_res['sq_peak_125']:.3f} "
        f"sq_peak_216={db_res['sq_peak_216']:.3f}"
    )
    print(
        f"EQ_CRYST (T=0.065,N=216): E_20k={db_res['eq216_E_20k']:.5f} E_60k={db_res['eq216_E_60k']:.5f} "
        f"E_100k={db_res['eq216_E_100k']:.5f} Q6_g={db_res['eq216_Q6_g']:.4f} min_rs={db_res['eq216_min_rs']:.4f}"
    )
    print(
        f"EQ65_FIXED (T=0.065,N=125): E_20k={fx_res['eq65_E_20k']:.5f} E_68k={fx_res['eq65_E_68k']:.5f}"
    )
    print(
        f"EXACT_SAMPLER: mem_ratio N125={fx_res['mem_ratios'][125]:.2f}x N216={fx_res['mem_ratios'][216]:.2f}x "
        f"N512={fx_res['mem_ratios'][512]:.2f}x tv125={fx_res['tv_bins'][125]:.6f} tv216={fx_res['tv_bins'][216]:.6f}"
    )
    print(
        "SWEEP (T=0.090,N=125,k=7.0,n=16): "
        + " ".join(
            f"{nm}(acc={v['sw_acc']:.3f},tc={v['tau_com']:.0f})"
            for nm, v in fx_res["sweep_T0090_N125"].items()
            if nm in ("unif_0.10", "unif_0.20", "unif_0.25", "cut0.15_0.10", "lrn_0.10", "lrn_0.25")
        )
    )
    print("SWEEP_RATIOS (T=0.090,N=125,n=16,paired_boot=20000,seed=1366):")
    for key in (
        "unif_0.20_over_lrn_0.25",
        "unif_0.20_over_lrn_0.20",
        "unif_0.20_over_lrn_0.10",
        "cut0.15_0.10_over_lrn_0.25",
        "cut0.15_0.10_over_lrn_0.20",
        "cut0.15_0.10_over_lrn_0.10",
        "unif_0.25_over_lrn_0.25",
        "unif_0.10_over_lrn_0.10",
    ):
        rv = fx_res["sweep_T0090_N125_tau_com_ratios"][key]
        print(
            f"  {key}={rv['ratio']:.3f}+/-{rv['se']:.3f} "
            f"CI95=[{rv['ci95_lo']:.3f},{rv['ci95_hi']:.3f}] "
            f"excl_red>{100.0 * rv['max_reduction_excluded_above']:.1f}%"
        )
    print("SCALE (T=0.115,k=7.0,paired_boot=20000,seed=1366):")
    for N in (125, 216, 512):
        ps = fx_res["scale_T0115"][N]["protocols"]
        nrep = fx_res["scale_T0115"][N]["n_rep"]
        r10 = fx_res["scale_T0115_tau_com_ratios"][N]["unif_0.10_over_lrn_0.10"]
        r25 = fx_res["scale_T0115_tau_com_ratios"][N]["unif_0.25_over_lrn_0.25"]
        print(
            f"  N={N}(n={nrep}): unif25(tc={ps['unif_0.25']['tau_com']:.0f},c/r={ps['unif_0.25']['com_over_raw']:.2f},Q6={ps['unif_0.25']['Q6_g']:.4f}) "
            f"lrn25(tc={ps['lrn_0.25']['tau_com']:.0f},c/r={ps['lrn_0.25']['com_over_raw']:.2f},Q6={ps['lrn_0.25']['Q6_g']:.4f}) "
            f"u10/l10={r10['ratio']:.3f}+/-{r10['se']:.3f}[{r10['ci95_lo']:.3f},{r10['ci95_hi']:.3f}] "
            f"u25/l25={r25['ratio']:.3f}+/-{r25['se']:.3f}[{r25['ci95_lo']:.3f},{r25['ci95_hi']:.3f}]"
        )
    print(f"TAMPER_TESTS: {len(tamper)}/{len(tamper)} rejected ({', '.join(tamper)})")

    if "--write-summary" in sys.argv:
        summary = {
            "problem_id": "PC-001366",
            "problem_no": 1366,
            "title": "Machine-learning sampling protocols that surpass swap Monte Carlo in generating ultrastable glasses",
            "slug": "pc-1366-swap-mc-sampling-gain",
            "claim": "partial result",
            "model": {
                "dimension": 3,
                "polydispersity": "continuous D^-3, sigma_min/sigma_max=0.45, mean=1.0, delta=0.2293",
                "density": 1.0,
                "nonadditivity": 0.2,
                "potential": "inverse-12th-power with C^2 cutoff at r/sigma_ij=1.25 (c=1.5625)",
                "temperatures": [0.065, 0.090, 0.115, 0.140],
                "archived_sizes": [125, 216],
                "extended_sizes": [125, 216, 512],
                "replicas_per_state_point_archived": 64,
                "total_archived_replicas": 512,
                "production_sweeps_archived": 127730,
            },
            "audit_verdict": {
                "detailed_balance_archived_learned_sampler": "exact (symmetric, configuration-independent label-pair weights via where[label[i]])",
                "max_cdf_asymmetry": db_res["max_cdf_asym"],
                "bijection_failures": db_res["bijection_failures"],
                "potential_c2_cutoff": "exact",
                "crystallinity_check": "amorphous (Q6_g = 0.046/0.033/0.022 for N=125/216/512; 0.030 at T=0.065, N=216)",
                "overlap_check": "zero overlaps (min r/sigma >= 0.926)",
                "bugs_and_limitations_found": [
                    "T=0.065 non-equilibrated at 20,000-sweep prep (z=-6.64 at N=125, z=-7.89 at N=216; extended E_20k->E_68k drops 0.0136 at N=125 and E_20k->E_100k drops 0.0069 at N=216)",
                    "L/2-truncated peak() shifts k=6.50 (N=125) vs k=7.25 (N=216) vs true reciprocal-lattice peak q*=6.88-7.13, biasing N-dependence of tau_alpha by ~24%",
                    "Single-particle MC COM drift inflates raw F_s(k,t) decay: tau_com/tau_raw = 1.25-1.36 (N=125), 1.10-1.18 (N=216), 1.04-1.13 (N=512) at T=0.115",
                    "O(N^2) CDF array in solve.cpp replaced in solve_fixed.cpp by exact O(N)-memory binned rejection sampler (2.54x/4.39x/10.44x less memory at N=125/216/512)",
                    "solve.cpp NaN/Inf substring check misses :-nan / :-inf; fixed with std::isfinite()",
                    "Missing p_swap optimization and independent train/test split in solve.cpp; fixed in solve_fixed.cpp (unif_0.20 and |Δσ|<0.15 tested only at T=0.090, N=125, n=16; not tested at N=216 or 512, T=0.115)",
                ],
            },
            "archived_results": sh_res,
            "diag_db": db_res,
            "fixed_suites": fx_res,
            "tamper_tests_rejected": tamper,
        }
        with open(os.path.join(ROOT, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
