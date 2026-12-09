"""Statistics across several volumes (cohort / group analysis).

The specimen (animal) is the unit of observation.  This module therefore
  * compares groups on *specimen-level* descriptors (Welch test, exact
    permutation test, Mann-Whitney, Hedges' g with bootstrap CI, FDR control),
  * uses linear mixed models with a random specimen intercept whenever
    several observations per specimen enter a model (bones within specimen,
    branches within specimen),
  * compares whole distributions (canal diameter, branch length) between
    specimens with the Wasserstein distance + PERMANOVA,
  * gives a multivariate overview (PCA, clustered heat-map).

Manifest: CSV with columns ``specimen, output_dir, group`` (+ covariates).
"""
from __future__ import annotations

import itertools
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

log = logging.getLogger("bonecanalnet")

KEY_METRICS = [
    "BV/TV", "Po.V/Ti.V", "Po.tot", "Po.Dm_mean", "Po.Dm_median", "Po.Dm_skel_mean", "B.Th_mean", "Po.S/Po.V", "BS/BV",
    "Po.Le_density", "Po.Le_median", "N.branches/Ti.V", "N.junctions/Ti.V", "Conn.D", "B.Conn.D",
    "loops_per_junction", "tortuosity_median", "orient_frac_longitudinal", "orient_frac_radial",
    "orient_frac_circumferential", "phi_mean", "orient_DA", "dist_to_pore_mean",
    "openings_periosteal_per_area", "surface_porosity_periosteal", "largest_component_length_fraction",
    "N.Cl/BV", "Cl.V_mean", "Po.fractal_dim", "snow_coordination_mean", "snow_constriction_ratio_mean",
    "transcortical_path_length_median", "hydraulic_conductance",
]

# settings that must be identical for all specimens of a study
STUDY_SETTINGS = ["voxel_size", "unit", "n_bones", "bone_names", "bone_order", "closing_radius", "macro_threshold", "detach_fibula", "snow_downsample",
                  "thickness_cap", "min_pore_volume", "min_pore_diameter", "min_pore_depth", "closed_pore_max_volume",
                  "skeleton_method", "prune_factor", "downsample", "anatomy", "bones", "threshold", "threshold_method",
                  "denoise_sigma", "envelope_slice_fill", "n_sectors", "region_axial_step", "region_shell_depth"]


def check_consistency(manifest: pd.DataFrame, summary: pd.DataFrame, allow_missing=False):
    """Checks that make a cohort comparable.  Returns (summary, table of findings).

    * every specimen must contain the same set of bones (error unless
      ``allow_missing``; then only the common bones are kept),
    * the analysis settings that define the pore space must be identical,
    * the size ranking of the bones should agree between specimens (a
      different ranking suggests that bone names were swapped)."""
    import json
    notes = []
    bones = {sp: tuple(sorted(set(d.bone) - {"all"})) for sp, d in summary.groupby("specimen")}
    sets = pd.Series(bones)
    common = set.intersection(*[set(b) for b in bones.values()]) if bones else set()
    if sets.nunique() > 1:
        detail = "; ".join(f"{sp}: {', '.join(b) or 'none'}" for sp, b in bones.items())
        if not allow_missing:
            raise ValueError("The specimens do not contain the same bones (" + detail + "). Fix `n_bones` / "
                             "`bone_names` and re-run those specimens, or pass allow_missing=True "
                             "(--allow-missing) to compare only the bones present in all of them.")
        notes.append({"check": "bones", "level": "warning",
                      "message": f"different bones per specimen ({detail}); only the common bones "
                                 f"({', '.join(sorted(common))}) are compared and the pooled 'all' rows are dropped"})
        summary = summary[summary.bone.isin(common)].copy()
    else:
        notes.append({"check": "bones", "level": "ok",
                      "message": f"all specimens contain: {', '.join(sets.iloc[0]) if len(sets) else '-'}"})
    # settings
    cfgs = {}
    for r in manifest.itertuples(index=False):
        f = Path(r.output_dir) / "run.json"
        if f.exists():
            cfgs[r.specimen] = json.loads(f.read_text(encoding="utf-8")).get("config", {})
    for key in STUDY_SETTINGS:
        vals = {sp: json.dumps(c.get(key)) for sp, c in cfgs.items()}
        if len(set(vals.values())) > 1:
            notes.append({"check": f"setting `{key}`", "level": "warning",
                          "message": "differs between specimens: " + "; ".join(f"{sp}={v}" for sp, v in vals.items())})
    if not any(n["check"].startswith("setting") for n in notes) and cfgs:
        notes.append({"check": "settings", "level": "ok", "message": "identical analysis settings in all specimens"})
    # bone identity: ranking by envelope volume
    d = summary[summary.bone != "all"]
    if d.bone.nunique() > 1 and "TV" in d:
        rank = d.pivot(index="specimen", columns="bone", values="TV").rank(axis=1, ascending=False)
        mode = rank.mode().iloc[0]
        odd = rank.index[(rank != mode).any(axis=1)].tolist()
        if odd:
            notes.append({"check": "bone identity", "level": "warning",
                          "message": "the size ranking of the bones differs in: " + ", ".join(map(str, odd))
                                     + " - check the bone names on their QC figures"})
        else:
            notes.append({"check": "bone identity", "level": "ok", "message": "same size ranking of the bones in all specimens"})
    return summary, pd.DataFrame(notes)


def collect(manifest: pd.DataFrame, branch_cols=("bone", "length", "diameter", "tortuosity", "phi", "radial_pos")):
    """Gather summaries and branch tables of all specimens."""
    S, B = [], []
    meta_cols = [c for c in manifest.columns if c not in ("output_dir",)]
    for r in manifest.itertuples(index=False):
        d = Path(r.output_dir)
        s = pd.read_csv(d / "summary.csv")
        s = s.drop(columns=[c for c in meta_cols if c in s.columns])
        s = pd.concat([s, pd.DataFrame({c: [getattr(r, c)] * len(s) for c in meta_cols}, index=s.index)], axis=1)
        S.append(s)
        f = d / "tables" / "branches.csv"
        if f.exists():
            b = pd.read_csv(f, usecols=lambda c: c in branch_cols)
            B.append(b.assign(**{c: getattr(r, c) for c in meta_cols}))
    return pd.concat(S, ignore_index=True), (pd.concat(B, ignore_index=True) if B else pd.DataFrame())


# -------------------------------------------------------------------- univariate
def hedges_g(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / max(na + nb - 2, 1))
    if sp == 0:
        return np.nan
    return (np.mean(b) - np.mean(a)) / sp * (1 - 3 / (4 * (na + nb) - 9))


def permutation_p(a, b, n_perm=20000, seed=0):
    """Two-sided permutation test on the difference of means (exact if feasible)."""
    x = np.r_[a, b]
    na = len(a)
    obs = abs(np.mean(b) - np.mean(a))
    from math import comb
    if comb(len(x), na) <= n_perm:
        diffs = []
        for idx in itertools.combinations(range(len(x)), na):
            m = np.zeros(len(x), bool); m[list(idx)] = True
            diffs.append(abs(x[~m].mean() - x[m].mean()))
        return float(np.mean(np.array(diffs) >= obs * (1 - 1e-9)))
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(x)
        cnt += abs(p[na:].mean() - p[:na].mean()) >= obs * (1 - 1e-9)
    return float((cnt + 1) / (n_perm + 1))


def group_tests(summary: pd.DataFrame, group="group", metrics=None, n_boot=2000, seed=0) -> pd.DataFrame:
    """Group comparison of specimen-level descriptors, per bone."""
    from statsmodels.stats.multitest import multipletests
    metrics = [m for m in (metrics or KEY_METRICS) if m in summary.columns]
    rng = np.random.default_rng(seed)
    rows = []
    levels = list(pd.unique(summary[group]))
    for bone, d in summary.groupby("bone"):
        for m in metrics:
            gs = [d.loc[d[group] == g, m].dropna().values.astype(float) for g in levels]
            if min(map(len, gs)) < 2:
                continue
            row = {"bone": bone, "metric": m}
            for g, v in zip(levels, gs):
                row[f"mean_{g}"] = v.mean(); row[f"sd_{g}"] = v.std(ddof=1); row[f"n_{g}"] = len(v)
            if len(levels) == 2:
                a, b = gs
                row["diff"] = b.mean() - a.mean()
                row["diff_pct"] = 100 * row["diff"] / a.mean() if a.mean() else np.nan
                row["p_welch"] = sst.ttest_ind(a, b, equal_var=False).pvalue
                row["p_perm"] = permutation_p(a, b, seed=seed)
                row["p_mwu"] = sst.mannwhitneyu(a, b, alternative="two-sided").pvalue
                row["hedges_g"] = hedges_g(a, b)
                bs = [hedges_g(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(n_boot)]
                row["g_ci_lo"], row["g_ci_hi"] = np.nanpercentile(bs, [2.5, 97.5])
                row["p"] = row["p_perm"]
            else:
                row["p_anova"] = sst.f_oneway(*gs).pvalue
                row["p_kruskal"] = sst.kruskal(*gs).pvalue
                gm = np.concatenate(gs).mean()
                ssb = sum(len(v) * (v.mean() - gm) ** 2 for v in gs)
                sst_ = sum(((v - gm) ** 2).sum() for v in gs)
                row["eta_squared"] = ssb / sst_ if sst_ else np.nan
                row["p"] = row["p_kruskal"]
            rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out["q_fdr"] = np.nan
        for bone, idx in out.groupby("bone").groups.items():
            ok = out.loc[idx, "p"].notna()
            if ok.any():
                out.loc[ok[ok].index, "q_fdr"] = multipletests(out.loc[ok[ok].index, "p"], method="fdr_bh")[1]
    return out


# ------------------------------------------------------------------ mixed models
def mixed_models(summary: pd.DataFrame, branches: pd.DataFrame, group="group", metrics=None,
                 max_branches=4000, seed=0) -> pd.DataFrame:
    """(a) descriptor ~ group * bone + (1 | specimen)   [bones nested in specimens]
    (b) log(branch property) ~ group + (1 | specimen)  [branches nested in specimens]
    The intraclass correlation (ICC) of (b) shows how strongly branches of one
    specimen resemble each other, i.e. why they must not be pooled naively."""
    import warnings
    import statsmodels.formula.api as smf
    rows = []
    metrics = [m for m in (metrics or KEY_METRICS) if m in summary.columns]
    d = summary[summary.bone != "all"].copy()
    for m in metrics:
        if d.bone.nunique() < 2:          # one bone per specimen: nothing is nested, see group_tests
            break
        x = d[["specimen", "bone", group, m]].dropna().rename(columns={m: "y", group: "grp"})
        if x.specimen.nunique() < 4 or x.y.std() == 0:
            continue
        x["y"] = (x.y - x.y.mean()) / x.y.std()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = smf.mixedlm("y ~ C(grp) + C(bone)", x, groups=x["specimen"]).fit(reml=True)
            for name in fit.fe_params.index:
                if name.startswith("C(grp)"):
                    rows.append({"model": "descriptor ~ group + bone + (1|specimen)", "response": m, "term": name,
                                 "estimate_sd_units": fit.fe_params[name], "se": fit.bse[name], "p": fit.pvalues[name],
                                 "icc_specimen": float(fit.cov_re.iloc[0, 0] / (fit.cov_re.iloc[0, 0] + fit.scale)),
                                 "n_obs": len(x), "n_specimens": x.specimen.nunique()})
        except Exception as e:
            log.debug("mixed model failed for %s: %s", m, e)
    if len(branches):
        rng = np.random.default_rng(seed)
        for bone, b in branches.groupby("bone"):
            b = b.loc[np.concatenate([rng.choice(t.index.values, min(len(t), max_branches), replace=False)
                                      for _, t in b.groupby("specimen")])]
            for v in ("diameter", "length"):
                x = b[["specimen", group, v]].dropna().rename(columns={group: "grp"})
                x = x[x[v] > 0]
                if x.specimen.nunique() < 4:
                    continue
                x["y"] = np.log(x[v])
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        fit = smf.mixedlm("y ~ C(grp)", x, groups=x["specimen"]).fit(reml=True)
                        naive = smf.ols("y ~ C(grp)", x).fit()
                    for name in fit.fe_params.index:
                        if name.startswith("C(grp)"):
                            rows.append({"model": f"log({v}) ~ group + (1|specimen) [{bone}]", "response": v, "term": name,
                                         "estimate_log_ratio": fit.fe_params[name], "ratio": float(np.exp(fit.fe_params[name])),
                                         "se": fit.bse[name], "p": fit.pvalues[name],
                                         "p_naive_pooled_branches": naive.pvalues[name],
                                         "icc_specimen": float(fit.cov_re.iloc[0, 0] / (fit.cov_re.iloc[0, 0] + fit.scale)),
                                         "n_obs": len(x), "n_specimens": x.specimen.nunique()})
                except Exception as e:
                    log.debug("branch mixed model failed: %s", e)
    return pd.DataFrame(rows)


# ------------------------------------------------------- distribution comparison
def quantile_functions(branches: pd.DataFrame, var="diameter", probs=None, weight="length"):
    probs = np.linspace(0.01, 0.99, 99) if probs is None else probs
    out = {}
    for (sp, bone), d in branches.groupby(["specimen", "bone"]):
        x = d[var].values.astype(float)
        w = d[weight].values.astype(float) if weight else np.ones(len(x))
        ok = np.isfinite(x) & (w > 0)
        if ok.sum() < 5:
            continue
        o = np.argsort(x[ok])
        cw = np.cumsum(w[ok][o]) / w[ok].sum()
        out[(sp, bone)] = np.interp(probs, cw, x[ok][o])
    return probs, out


def permanova(D: np.ndarray, labels, n_perm=9999, seed=0):
    """PERMANOVA (Anderson 2001) pseudo-F test on a distance matrix."""
    labels = np.asarray(labels)
    n = len(labels)
    groups = np.unique(labels)
    a = len(groups)
    D2 = D ** 2

    def F(lab):
        sst_ = D2[np.triu_indices(n, 1)].sum() / n
        ssw = 0.0
        for g in groups:
            i = np.nonzero(lab == g)[0]
            if len(i) > 1:
                ssw += D2[np.ix_(i, i)][np.triu_indices(len(i), 1)].sum() / len(i)
        return ((sst_ - ssw) / (a - 1)) / (ssw / (n - a)) if ssw > 0 else np.inf

    f0 = F(labels)
    rng = np.random.default_rng(seed)
    cnt = sum(F(rng.permutation(labels)) >= f0 - 1e-12 for _ in range(n_perm))
    return float(f0), float((cnt + 1) / (n_perm + 1))


def distribution_tests(branches, summary, group="group", variables=("diameter", "length")):
    rows, emb = [], []
    gmap = summary.drop_duplicates("specimen").set_index("specimen")[group]
    for var in variables:
        probs, Q = quantile_functions(branches, var)
        for bone in sorted({k[1] for k in Q}):
            sp = [k[0] for k in Q if k[1] == bone]
            if len(sp) < 4:
                continue
            M = np.stack([np.log(Q[(s, bone)]) if var == "length" else Q[(s, bone)] for s in sp])
            D = np.abs(M[:, None, :] - M[None, :, :]).mean(-1)      # 1-Wasserstein between quantile functions
            lab = gmap.loc[sp].values
            if len(np.unique(lab)) < 2:
                continue
            f, p = permanova(D, lab)
            rows.append({"variable": var, "bone": bone, "distance": "Wasserstein-1" + (" (log)" if var == "length" else ""),
                         "pseudo_F": f, "p_permanova": p, "n_specimens": len(sp)})
            # classical MDS for display
            J = np.eye(len(sp)) - 1 / len(sp)
            Bm = -0.5 * J @ (D ** 2) @ J
            w, v = np.linalg.eigh(Bm)
            xy = v[:, ::-1][:, :2] * np.sqrt(np.clip(w[::-1][:2], 0, None))
            emb.append(pd.DataFrame({"variable": var, "bone": bone, "specimen": sp, group: lab, "mds1": xy[:, 0], "mds2": xy[:, 1]}))
    return pd.DataFrame(rows), (pd.concat(emb, ignore_index=True) if emb else pd.DataFrame())


# ------------------------------------------------------------------ multivariate
def _whole(summary):
    """Name of the rows that describe a whole specimen ('all', or the only bone)."""
    return "all" if (summary.bone == "all").any() else summary.bone.iloc[0]


def pca(summary, bone=None, metrics=None, group="group"):
    metrics = [m for m in (metrics or KEY_METRICS) if m in summary.columns]
    d = summary[summary.bone == (bone or _whole(summary))].set_index("specimen")
    X = d[metrics].astype(float)
    X = X.loc[:, X.notna().all() & (X.std() > 0)]
    Z = (X - X.mean()) / X.std(ddof=1)
    U, s, Vt = np.linalg.svd(Z.values, full_matrices=False)
    var = s ** 2 / (s ** 2).sum()
    scores = pd.DataFrame(U[:, :3] * s[:3], index=Z.index, columns=["PC1", "PC2", "PC3"][:min(3, len(s))])
    scores[group] = d[group]
    load = pd.DataFrame(Vt[:3].T, index=Z.columns, columns=["PC1", "PC2", "PC3"][:min(3, len(s))])
    return scores.reset_index(), load.reset_index().rename(columns={"index": "metric"}), var[:3], Z


# ------------------------------------------------------------------------- figures
def figures(summary, branches, tests, emb, out: Path, group="group", unit="vox"):
    import matplotlib.pyplot as plt
    from .plots import SERIES, INK, INK2, _save
    from matplotlib.colors import LinearSegmentedColormap
    out.mkdir(parents=True, exist_ok=True)
    figs = {}
    levels = list(pd.unique(summary[group]))
    gcol = {g: SERIES[i] for i, g in enumerate(levels)}
    bones = [b for b in pd.unique(summary.bone)]
    # ---- 1. dot plots of key descriptors (specimen = dot), facets = bone
    show = [m for m in ["Po.V/Ti.V", "Po.Dm_skel_mean", "B.Th_mean", "Po.Le_density", "Conn.D",
                        "orient_frac_longitudinal", "loops_per_junction", "N.Cl/BV"] if m in summary.columns]
    fig, axes = plt.subplots(len(show), len(bones), figsize=(2.6 * len(bones), 2.0 * len(show)), squeeze=False)
    rng = np.random.default_rng(0)
    for i, m in enumerate(show):
        for j, b in enumerate(bones):
            ax = axes[i, j]
            d = summary[summary.bone == b]
            for k, g in enumerate(levels):
                v = d.loc[d[group] == g, m].dropna().values
                ax.scatter(k + rng.uniform(-0.09, 0.09, len(v)), v, s=26, color=gcol[g], edgecolor="white", linewidth=0.8, zorder=3)
                if len(v) > 1:
                    mu, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
                    h = sst.t.ppf(0.975, len(v) - 1) * se
                    ax.plot([k + 0.22, k + 0.22], [mu - h, mu + h], color=INK, lw=1.2)
                    ax.plot(k + 0.22, mu, "_", color=INK, ms=9, mew=1.6)
            ax.set_xticks(range(len(levels))); ax.set_xticklabels(levels if i == len(show) - 1 else [])
            ax.set_xlim(-0.5, len(levels) - 0.5); ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(b, pad=14)
            if j == 0:
                ax.set_ylabel(m, fontsize=8)
            if len(tests):
                t = tests[(tests.bone == b) & (tests.metric == m)]
                if len(t):
                    ax.text(1.0, 1.02, f"p = {t.p.iloc[0]:.2g} · q = {t.q_fdr.iloc[0]:.2g}", transform=ax.transAxes,
                            ha="right", va="bottom", fontsize=7, color=INK2)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=gcol[g], label=str(g)) for g in levels],
               title=group, loc="outside upper right", ncol=len(levels), fontsize=8)
    fig.suptitle("Specimen-level descriptors by group (dot = specimen, bar = mean ± 95 % CI)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    figs["group_dots"] = _save(fig, out / "group_descriptors.png")
    # ---- 2. effect-size forest
    if len(tests) and "hedges_g" in tests:
        t = tests[tests.bone == _whole(summary)].dropna(subset=["hedges_g"]).sort_values("hedges_g")
        if len(t):
            fig, ax = plt.subplots(figsize=(7.5, 0.26 * len(t) + 1.2))
            y = np.arange(len(t))
            sig = t.q_fdr < 0.05
            ax.hlines(y, t.g_ci_lo.clip(-12, 12), t.g_ci_hi.clip(-12, 12), color="#9c9c9c", lw=1.5)
            ax.scatter(t.hedges_g.clip(-12, 12)[~sig], y[~sig], s=36, color="#9c9c9c", edgecolor="white", zorder=3, label="q ≥ 0.05")
            ax.scatter(t.hedges_g.clip(-12, 12)[sig], y[sig], s=36, color=SERIES[0], edgecolor="white", zorder=3, label="q < 0.05 (FDR)")
            ax.axvline(0, color=INK, lw=0.8)
            ax.set_yticks(y); ax.set_yticklabels(t.metric, fontsize=8); ax.grid(axis="y", visible=False)
            ax.set_xlabel(f"Hedges' g ({levels[1]} − {levels[0]}), 95 % bootstrap CI"); ax.legend(loc="lower right", fontsize=8)
            ax.set_title("Standardised group differences, whole specimen")
            figs["effect_sizes"] = _save(fig, out / "effect_sizes.png")
    # ---- 3. quantile functions
    if len(branches):
        gmap = summary.drop_duplicates("specimen").set_index("specimen")[group]
        bb = [b for b in bones if b != "all" and b in set(branches.bone)]
        fig, axes = plt.subplots(2, len(bb), figsize=(3.6 * len(bb), 6), squeeze=False)
        for i, var in enumerate(("diameter", "length")):
            probs, Q = quantile_functions(branches, var)
            for j, b in enumerate(bb):
                ax = axes[i, j]
                for g in levels:
                    qs = [q for (sp, bo), q in Q.items() if bo == b and gmap.get(sp) == g]
                    for q in qs:
                        ax.plot(q, probs, color=gcol[g], lw=0.7, alpha=0.45)
                    if qs:
                        ax.plot(np.mean(qs, axis=0), probs, color=gcol[g], lw=2.2, label=g)
                if var == "length":
                    ax.set_xscale("log")
                ax.set_xlabel(f"branch {var} ({unit})"); ax.set_ylabel("cumulative fraction of canal length")
                ax.set_title(f"{b}: {var}")
        axes[0, 0].legend(title=group)
        fig.suptitle("Length-weighted cumulative distributions (thin = specimen, thick = group mean)", x=0.01, ha="left", fontsize=10, fontweight="bold")
        figs["distributions"] = _save(fig, out / "group_distributions.png")
    # ---- 4. PCA + heat-map
    try:
        scores, load, var, Z = pca(summary, None, group=group)
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
        ax = axes[0]
        for g in levels:
            d = scores[scores[group] == g]
            ax.scatter(d.PC1, d.PC2, s=46, color=gcol[g], edgecolor="white", linewidth=1, label=g, zorder=3)
            for _, r in d.iterrows():
                ax.annotate(str(r.specimen), (r.PC1, r.PC2), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK2)
        ax.set_xlabel(f"PC1 ({100 * var[0]:.0f} % of variance)"); ax.set_ylabel(f"PC2 ({100 * var[1]:.0f} %)")
        ax.set_title("PCA of specimen descriptors"); ax.legend(title=group)
        ax = axes[1]
        l = load.set_index("metric").PC1.sort_values()
        ax.barh(l.index, l.values, color=SERIES[0], height=0.6)
        ax.axvline(0, color=INK, lw=0.8); ax.tick_params(axis="y", labelsize=7.5); ax.grid(axis="y", visible=False)
        ax.set_xlabel("loading on PC1"); ax.set_title("What drives PC1")
        figs["pca"] = _save(fig, out / "pca.png")
        div = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#efefef", "#f39a9a", "#c0392b"])
        order = scores.sort_values([group, "PC1"]).specimen
        fig, ax = plt.subplots(figsize=(0.5 * len(order) + 3.5, 0.24 * Z.shape[1] + 1.5))
        im = ax.imshow(Z.loc[order].T.values, cmap=div, vmin=-2.5, vmax=2.5, aspect="auto")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f"{s}\n{scores.set_index('specimen').loc[s, group]}" for s in order], fontsize=7.5)
        ax.set_yticks(range(Z.shape[1])); ax.set_yticklabels(Z.columns, fontsize=7.5); ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="z-score")
        ax.set_title("Standardised descriptors per specimen")
        figs["heatmap"] = _save(fig, out / "heatmap.png")
    except Exception as e:
        log.warning("PCA figure skipped: %s", e)
    # ---- 5. MDS of distribution distances
    if len(emb):
        e = emb[emb.variable == "diameter"]
        bb = list(pd.unique(e.bone))
        fig, axes = plt.subplots(1, len(bb), figsize=(3.6 * len(bb), 3.4), squeeze=False)
        for ax, b in zip(axes[0], bb):
            d = e[e.bone == b]
            for g in levels:
                dd = d[d[group] == g]
                ax.scatter(dd.mds1, dd.mds2, s=40, color=gcol[g], edgecolor="white", linewidth=1, label=g, zorder=3)
            ax.set_title(b); ax.set_xlabel("MDS 1"); ax.set_ylabel("MDS 2")
        axes[0, 0].legend(title=group)
        fig.suptitle("Specimens embedded by Wasserstein distance between canal-diameter distributions", x=0.01, ha="left", fontsize=10, fontweight="bold")
        figs["mds"] = _save(fig, out / "distribution_mds.png")
    return figs


def run(manifest_csv, out_dir, group="group", unit=None, allow_missing=False):
    """Full cohort analysis.  Returns a dict of result tables."""
    from .report import _table, _img, CSS
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(manifest_csv)
    missing = [c for c in ("specimen", "output_dir", group) if c not in man.columns]
    if missing:
        raise ValueError(f"manifest lacks column(s) {missing}; needed: specimen, output_dir, {group}")
    if "status" in man.columns:
        failed = man[man.status != "ok"]
        if len(failed):
            log.warning("skipping %d specimen(s) whose analysis failed: %s", len(failed), ", ".join(map(str, failed.specimen)))
        man = man[man.status == "ok"]
    summary, branches = collect(man)
    summary, checks = check_consistency(man, summary, allow_missing)
    if len(branches):
        branches = branches[branches.bone.isin(set(summary.bone))]
    checks.to_csv(out / "consistency_checks.csv", index=False)
    for c in checks.itertuples():
        (log.warning if c.level == "warning" else log.info)("cohort check - %s: %s", c.check, c.message)
    unit = unit or (summary.unit.iloc[0] if "unit" in summary else "vox")
    tests = group_tests(summary, group)
    mm = mixed_models(summary, branches, group)
    dtests, emb = distribution_tests(branches, summary, group) if len(branches) else (pd.DataFrame(), pd.DataFrame())
    summary.to_csv(out / "cohort_summary.csv", index=False)
    tests.to_csv(out / "group_tests.csv", index=False)
    mm.to_csv(out / "mixed_models.csv", index=False)
    dtests.to_csv(out / "distribution_tests.csv", index=False)
    try:
        scores, load, var, _ = pca(summary, None, group=group)
        scores.to_csv(out / "pca_scores.csv", index=False); load.to_csv(out / "pca_loadings.csv", index=False)
    except Exception:
        pass
    figs = figures(summary, branches, tests, emb, out / "figures", group, unit)
    # consistency of the automatic canal / macro-void threshold across the cohort
    thr = summary[summary.bone != "all"].groupby("bone").macro_threshold.agg(["mean", "std", "min", "max"]).reset_index()
    thr = thr.replace([np.inf, -np.inf], np.nan)
    h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>BoneCanalNet cohort</title><style>{CSS}</style></head><body><main>",
         f"<h1>Cohort analysis</h1><div class='sub'>{summary.specimen.nunique()} specimens · grouping variable “{group}”: "
         + ", ".join(f"{g} (n={summary[summary[group] == g].specimen.nunique()})" for g in pd.unique(summary[group])) + "</div>",
         "<div class='note'>The specimen is the unit of observation. p-values are from permutation tests on specimen-level descriptors "
         "(exact when the number of label permutations is small); q-values control the false-discovery rate within each bone. "
         "With few specimens per group, rely on effect sizes and their intervals.</div>"]
    for k, title in (("group_dots", "1 · Descriptors by group"), ("effect_sizes", "2 · Effect sizes"),
                     ("distributions", "3 · Whole-distribution comparison"), ("mds", ""), ("pca", "4 · Multivariate overview"), ("heatmap", "")):
        if k in figs:
            h.append((f"<h2>{title}</h2>" if title else "") + _img(figs[k]))
    show = tests[tests.bone == _whole(summary)].sort_values("p") if len(tests) else tests
    h.insert(3, "<h2>0 · Consistency of the cohort</h2>" + _table(checks))
    h.append("<h2>5 · Tables</h2><h3>Group tests, whole specimen (sorted by p)</h3>" + _table(show, maxrows=80))
    h.append("<h3>Distribution tests (PERMANOVA on Wasserstein distances)</h3>" + _table(dtests))
    h.append("<h3>Linear mixed models</h3>" + _table(mm, maxrows=120))
    h.append("<h3>Macro-void threshold across the cohort</h3>" + _table(thr) +
             "<p class='sub'>Empty = no macro void separated (the whole internal pore space is analysed). If <code>macro_threshold: auto</code> is used "
             "and the value varies between specimens, fix a number and re-run so that all specimens are treated identically.</p></main></body></html>")
    (out / "cohort_report.html").write_text("".join(h), encoding="utf-8")
    return {"summary": summary, "tests": tests, "mixed": mm, "distribution": dtests, "checks": checks}
