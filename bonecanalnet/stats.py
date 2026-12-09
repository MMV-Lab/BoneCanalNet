"""Statistics for a single volume.

Branches of one specimen are *not* independent observations (they share the
animal, the scan and are spatially correlated).  Consequently
  * uncertainties are obtained with a spatial block bootstrap
    (blocks = axial x angular sectors of the bone),
  * between-bone comparisons inside one specimen are reported as effect
    sizes (Cliff's delta) with rank tests given for completeness only.
Population-level inference belongs to :mod:`bonecanalnet.cohort`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sst

VARS = ["diameter", "length", "tortuosity", "radius_cv", "phi", "radial_pos", "aspect_ratio"]


def _wquantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return np.interp(q, cw, x[o])


def descriptive(br: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for bone, d in list(br.groupby("bone")) + [("all", br)]:
        for v in VARS:
            x = d[v].dropna()
            if len(x) == 0:
                continue
            w = d.loc[x.index, "length"].values
            rows.append({"bone": bone, "variable": v, "n": len(x), "mean": x.mean(), "sd": x.std(ddof=1) if len(x) > 1 else np.nan,
                         "median": x.median(), "q25": x.quantile(.25), "q75": x.quantile(.75),
                         "p05": x.quantile(.05), "p95": x.quantile(.95),
                         "length_weighted_mean": np.average(x, weights=w),
                         "length_weighted_median": _wquantile(x.values, w, 0.5),
                         "skewness": sst.skew(x) if len(x) > 2 else np.nan})
    return pd.DataFrame(rows)


def fit_distributions(br: pd.DataFrame) -> pd.DataFrame:
    """Maximum-likelihood fits (log-normal, gamma, Weibull) ranked by AIC."""
    rows = []
    cands = {"lognormal": sst.lognorm, "gamma": sst.gamma, "weibull": sst.weibull_min}
    for bone, d in list(br.groupby("bone")) + [("all", br)]:
        for v, shift in (("diameter", 0.0), ("length", 0.0), ("tortuosity", 1.0)):
            x = d[v].dropna().values - shift
            x = x[x > 1e-9]
            if len(x) < 20:
                continue
            if len(x) > 50000:                       # ample for a 2-parameter fit
                x = np.random.default_rng(0).choice(x, 50000, replace=False)
            res = []
            for name, dist in cands.items():
                try:
                    par = dist.fit(x, floc=0)
                    ll = np.sum(dist.logpdf(x, *par))
                    ks = sst.kstest(x, dist.cdf, args=par).statistic
                    res.append({"bone": bone, "variable": v if not shift else f"{v}-1", "distribution": name,
                                "shape": par[0], "scale": par[-1], "loglik": ll, "aic": 2 * 2 - 2 * ll,
                                "ks_statistic": ks, "n": len(x)})
                except Exception:
                    pass
            if res:
                best = min(r["aic"] for r in res)
                for r in res:
                    r["delta_aic"] = r["aic"] - best
                    r["best"] = r["aic"] == best
                rows += res
    return pd.DataFrame(rows)


def _stats(a):
    """Bootstrap statistics from a dict of per-branch arrays."""
    L = a["length"]
    sl = L.sum()
    return {
        "diameter_lw_mean": (a["diameter"] * L).sum() / sl,
        "diameter_median": np.median(a["diameter"]),
        "length_median": np.median(L),
        "total_length": sl,
        "tortuosity_lw_mean": (a["tortuosity"] * L).sum() / sl,
        "frac_longitudinal": (a["frac_longitudinal"] * L).sum() / sl,
        "frac_radial": (a["frac_radial"] * L).sum() / sl,
        "frac_circumferential": (a["frac_circumferential"] * L).sum() / sl,
        "phi_lw_mean": (a["phi"] * L).sum() / sl,
        "radial_pos_lw_mean": (a["radial_pos"] * L).sum() / sl,
    }


def block_bootstrap(br: pd.DataFrame, n_boot=500, seed=0, n_axial=8, n_sector=4) -> pd.DataFrame:
    """95 % CIs from a spatial block bootstrap (resampling axial x sector blocks)."""
    rng = np.random.default_rng(seed)
    rows = []
    cols = ["length", "diameter", "tortuosity", "frac_longitudinal", "frac_radial", "frac_circumferential",
            "phi", "radial_pos"]
    for bone, d in br.groupby("bone"):
        if len(d) < 10:
            continue
        arr = {c: d[c].to_numpy(float) for c in cols}
        arr["tortuosity"] = np.nan_to_num(arr["tortuosity"], nan=1.0)
        arr["radial_pos"] = np.nan_to_num(arr["radial_pos"], nan=0.5)
        blk = (np.clip((d.axial_pos.values * n_axial).astype(int), 0, n_axial - 1) * n_sector
               + np.clip((d.sector_angle.values / 360 * n_sector).astype(int), 0, n_sector - 1))
        order = np.argsort(blk, kind="stable")
        ub, start = np.unique(blk[order], return_index=True)
        groups = np.split(order, start[1:])
        nb = len(groups)
        est = _stats(arr)
        boot = {k: [] for k in est}
        for _ in range(n_boot):
            idx = np.concatenate([groups[i] for i in rng.integers(0, nb, nb)])
            for k, v in _stats({c: a[idx] for c, a in arr.items()}).items():
                boot[k].append(v)
        for k in est:
            lo, hi = np.nanpercentile(boot[k], [2.5, 97.5])
            rows.append({"bone": bone, "statistic": k, "estimate": est[k], "ci_lo": lo, "ci_hi": hi,
                         "se": float(np.nanstd(boot[k], ddof=1)), "n_blocks": nb, "n_branches": len(d)})
    return pd.DataFrame(rows)


def cliffs_delta(x, y, return_u=False):
    """Cliff's delta = P(x>y) - P(x<y) (from the Mann-Whitney U statistic)."""
    u = sst.mannwhitneyu(x, y, alternative="two-sided")
    d = 2 * u.statistic / (len(x) * len(y)) - 1
    return (d, u.pvalue, float(u.statistic)) if return_u else (d, u.pvalue)


def delta_magnitude(d):
    """Conventional reading of |Cliff's delta| (Romano et al. 2006)."""
    a = abs(d)
    if not np.isfinite(a):
        return ""
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def compare_bones(br: pd.DataFrame) -> pd.DataFrame:
    rows = []
    bones = list(br.bone.unique())
    if len(bones) < 2:
        return pd.DataFrame()
    for v in VARS:
        groups = [br.loc[br.bone == b, v].dropna().values for b in bones]
        if min(map(len, groups)) < 5:
            continue
        # all bones at once; it has no pair of bones and no Holm-adjusted p (those cells stay empty).
        # With two bones it asks the same question as the single pairwise test below.
        H, p = sst.kruskal(*groups)
        n = sum(map(len, groups))
        eps2 = (H - len(groups) + 1) / (n - len(groups))
        rows.append({"variable": v, "test": "Kruskal-Wallis", "bone_a": "all", "bone_b": "", "statistic": H,
                     "p_value": p, "effect_size": eps2, "effect": "epsilon^2", "magnitude": ""})
        pair = []
        for i in range(len(bones)):
            for j in range(i + 1, len(bones)):
                dlt, pp, u = cliffs_delta(groups[i], groups[j], return_u=True)
                pair.append({"variable": v, "test": "Mann-Whitney", "bone_a": bones[i], "bone_b": bones[j],
                             "statistic": u, "p_value": pp, "effect_size": dlt, "effect": "Cliff's delta",
                             "magnitude": delta_magnitude(dlt)})
        # Holm correction within the family of pairwise tests
        ps = np.array([r["p_value"] for r in pair])
        order = np.argsort(ps)
        adj = np.empty_like(ps)
        run = 0.0
        for rank, k in enumerate(order):
            run = max(run, (len(ps) - rank) * ps[k])
            adj[k] = min(run, 1.0)
        for r, a in zip(pair, adj):
            r["p_holm"] = a
        rows += pair
    return pd.DataFrame(rows)


def correlations(br: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = ["diameter", "length", "tortuosity", "radius_cv", "phi", "theta", "radial_pos", "axial_pos"]
    for bone, d in list(br.groupby("bone")) + [("all", br)]:
        x = d[cols].dropna()
        if len(x) < 10:
            continue
        rho = x.corr(method="spearman")
        for a in cols:
            for b in cols:
                rows.append({"bone": bone, "var_a": a, "var_b": b, "spearman_rho": rho.loc[a, b], "n": len(x)})
    return pd.DataFrame(rows)


def orientation_tests(br: pd.DataFrame) -> pd.DataFrame:
    """Bingham test of uniformity for axial data: under isotropy the
    orientation tensor has eigenvalues 1/3 and S = 15n/2 * sum (l_i - 1/3)^2 ~ chi2(5)."""
    rows = []
    for bone, d in br.groupby("bone"):
        v = d[["dir_z", "dir_y", "dir_x"]].values
        if len(v) < 10:
            continue
        T = (v[:, :, None] * v[:, None, :]).mean(0)
        w = np.linalg.eigvalsh(T)[::-1]
        S = 7.5 * len(v) * np.sum((w - 1 / 3) ** 2)
        rows.append({"bone": bone, "n": len(v), "ev1": w[0], "ev2": w[1], "ev3": w[2],
                     "bingham_S": S, "p_uniform": sst.chi2.sf(S, 5),
                     "shape": "girdle" if (w[0] - w[1]) < (w[1] - w[2]) else "cluster (bipolar)"})
    return pd.DataFrame(rows)


def single_volume(br: pd.DataFrame, cfg) -> dict:
    if br is None or len(br) == 0:
        return {}
    return {"descriptive": descriptive(br), "distribution_fits": fit_distributions(br),
            "bootstrap_ci": block_bootstrap(br, cfg.n_bootstrap, cfg.seed),
            "bone_comparison": compare_bones(br), "correlations": correlations(br),
            "orientation_tests": orientation_tests(br)}
