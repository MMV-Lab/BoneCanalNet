"""The statistics of the study, checked against reference implementations
(SciPy, statsmodels) and against their defining properties."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats as sst

from bonecanalnet import cohort as CO, study as ST


def test_permutation_test_equals_scipy_exact():
    rng = np.random.default_rng(0)
    for scale in (1.0, 1e-9):                              # also descriptors with very small numbers (densities per cubic micrometre)
        a, b = rng.normal(10, 2, 6) * scale, rng.normal(12.5, 2, 7) * scale
        # two-sided by the size of the difference: the share of relabelings whose |difference| is at least the observed one
        ref = sst.permutation_test((a, b), lambda x, y: abs(np.mean(y) - np.mean(x)), permutation_type="independent",
                                   n_resamples=np.inf, alternative="greater").pvalue
        assert CO.permutation_p(a, b) == pytest.approx(ref, abs=1e-12)
    # groups too large for enumeration: random relabelling, within Monte-Carlo error of the exact Welch-free reference
    a, b = rng.normal(0, 1, 12), rng.normal(0.9, 1, 12)
    ref = sst.permutation_test((a, b), lambda x, y: abs(np.mean(y) - np.mean(x)), n_resamples=200000, random_state=1, alternative="greater").pvalue
    assert CO.permutation_p(a, b) == pytest.approx(ref, abs=0.01)


def test_effect_size_and_intervals():
    rng = np.random.default_rng(1)
    a, b = rng.normal(5, 1, 9), rng.normal(6, 1.5, 11)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    d = (b.mean() - a.mean()) / sp
    J = 1 - 3 / (4 * (len(a) + len(b) - 2) - 1)            # Hedges' small-sample correction
    assert CO.hedges_g(a, b) == pytest.approx(d * J, rel=1e-12)
    lo, hi = ST._ci_mean(a)
    r = sst.t.interval(0.95, len(a) - 1, loc=a.mean(), scale=sst.sem(a))
    assert (lo, hi) == pytest.approx(r, rel=1e-12)
    # bootstrap interval of the difference in percent: contains the observed difference, and covers the truth at about the nominal rate
    lo, hi = ST._ci_diff_pct(a, b)
    assert lo < 100 * (b.mean() - a.mean()) / a.mean() < hi
    hit = 0
    for k in range(300):
        x, y = rng.normal(100, 10, 10), rng.normal(110, 10, 10)
        lo, hi = ST._ci_diff_pct(x, y, n_boot=600, seed=k)
        hit += lo <= 10.0 <= hi
    assert 0.86 <= hit / 300 <= 0.99


def test_equivalence_test_equals_statsmodels():
    from statsmodels.stats.weightstats import ttost_ind
    rng = np.random.default_rng(2)
    for shift in (0.0, 0.4, 1.5):
        a, b = rng.normal(10, 1, 8), rng.normal(10 + shift, 1.3, 10)
        ref = ttost_ind(b, a, -1.0, 1.0, usevar="unequal")[0]
        assert ST.tost_p(a, b, 1.0) == pytest.approx(ref, rel=1e-9)


def test_paired_sign_flip_test_equals_scipy():
    rng = np.random.default_rng(3)
    d = rng.normal(0.6, 1, 9)
    ref = sst.permutation_test((d,), np.mean, permutation_type="samples", n_resamples=np.inf).pvalue
    assert ST.sign_flip_p(d) == pytest.approx(ref, abs=1e-12)


def test_max_statistic_test_matches_single_tests_and_controls_the_error_rate():
    rng = np.random.default_rng(4)
    Xa, Xb = rng.normal(0, 1, (5, 12)), rng.normal(0, 1, (5, 12))
    Xb[:, 3] += 3.0
    t, p_unc, p_fwe, m = ST.max_t_test(Xa, Xb)
    assert m == 252                                         # all relabelings of 5 + 5
    for j in (0, 3, 7):                                     # the uncorrected p of a column = an exact permutation test of Welch's t
        ref = sst.permutation_test((Xa[:, j], Xb[:, j]), lambda x, y: sst.ttest_ind(y, x, equal_var=False).statistic,
                                   n_resamples=np.inf).pvalue
        assert p_unc[j] == pytest.approx(ref, abs=1e-12)
        assert t[j] == pytest.approx(sst.ttest_ind(Xb[:, j], Xa[:, j], equal_var=False).statistic, rel=1e-9)
    assert (p_fwe >= p_unc - 1e-12).all() and p_fwe[3] == p_fwe.min()
    # no difference anywhere: a "significant" region somewhere in the map in about 5 % of studies, not more
    false = 0
    for k in range(300):
        A, B = rng.normal(0, 1, (5, 40)), rng.normal(0, 1, (5, 40))
        false += ST.max_t_test(A, B)[2].min() < 0.05
    assert false / 300 < 0.09


def test_verdicts_are_corrected_for_the_number_of_descriptors():
    rng = np.random.default_rng(5)
    rows = []
    for g, shift in (("a", 0.0), ("b", 1.0)):
        for i in range(8):
            r = {"specimen": f"{g}{i}", "group": g, "bone": "tibia"}
            for k in range(12):
                mu = 100.0 * (1 + (0.25 * shift if k == 0 else 0.0))        # one descriptor differs by 25 %, eleven do not
                r[f"m{k}"] = rng.normal(mu, 2.0)
            rows.append(r)
    S = pd.DataFrame(rows)
    t = ST.specimen_tests(S, "group", "a", "b", metrics=[f"m{k}" for k in range(12)], margin_pct=10.0).set_index("metric")
    from statsmodels.stats.multitest import multipletests
    assert np.allclose(t.q_fdr, multipletests(t.p, method="fdr_bh")[1])
    assert np.allclose(t.q_equivalence, multipletests(t.p_equivalence, method="fdr_bh")[1])
    assert t.loc["m0", "verdict"] == "different" and (t.drop("m0").verdict == "similar").all()
    assert t.loc["m0", "diff_pct"] == pytest.approx(25, abs=4) and t.loc["m0", "ci_lo_pct"] < 25 < t.loc["m0", "ci_hi_pct"] + 3


def test_partial_cross_sections_do_not_enter_profiles_or_tests(tmp_path):
    """The oblique end of a scanned bone is a wedge of cortex: its slices must not be compared with full cross-sections."""
    rows = []
    for sp, n_sl in (("s1", 12), ("s2", 15)):
        for ax in range(n_sl + 2):
            n = 1000 if ax < n_sl else (400 if ax == n_sl else 60)
            bf = 0.4 if ax < n_sl else 0.9                    # the partial slices look like dense bone
            rows.append({"specimen": sp, "bone": "tibia", "zone": "inner", "ax": ax, "sector": 0, "n": n, "vol": float(n), "bone_n": n * bf,
                         "pore_n": n * (1 - bf), "pore_dn": n * (1 - bf), "pd_sum": 1.0, "bt_sum": 1.0, "bt_n": n * bf, "net_len": 1.0, "junctions": 1.0})
    R = pd.DataFrame(rows)
    cov = ST.coverage(R).set_index("specimen")
    assert cov.loc["s1", "complete_slices"] == 12 and cov.loc["s2", "complete_slices"] == 15 and cov.loc["s1", "slices"] == 14


def test_firm_regional_findings_are_corrected_over_all_ways_of_dividing_the_bone():
    """No real difference anywhere: a 'firm' regional finding (p_fwe_global < 0.05) must be rare
    although the same bones are tested as fine regions *and* as coarse ones."""
    rng = np.random.default_rng(5)
    runs, false_firm, false_level = 240, 0, 0
    for r in range(runs):
        levels = {}
        for name, n_reg in (("fine", 40), ("coarse", 5)):
            frames, maxima = [], []
            for m in range(2):                                             # two maps (descriptors) per level
                fine = rng.standard_t(4, (10, 40)) + rng.normal(0, 1, (10, 1))   # heavy tails, regions of a specimen correlated
                X = fine if n_reg == 40 else fine.reshape(10, 5, 8).mean(2)
                t, p, p_fwe, n_perm, md = ST.max_t_test(X[:5], X[5:], 10000, 0, return_max=True)
                maxima.append(md)
                frames.append(pd.DataFrame({"t": t, "p_fwe": p_fwe}))
            out = pd.concat(frames, ignore_index=True)
            gmax = np.max(np.vstack(maxima), axis=0)
            out["p_fwe_all_maps"] = [(gmax >= abs(v) * (1 - 1e-9)).mean() for v in out.t.values]
            levels[name] = out
        levels = ST.global_correction(levels, share={"coarse": 0.75, "fine": 0.25})
        for name, w in (("coarse", 0.75), ("fine", 0.25)):
            t = levels[name]
            assert np.allclose(t.p_fwe_global, np.minimum(1, t.p_fwe_all_maps / w)) and (t.n_levels == 2).all() and (t.alpha_share == w).all()
        false_firm += any((t.p_fwe_global < 0.05).any() for t in levels.values())
        false_level += any((t.p_fwe_all_maps < 0.05).any() for t in levels.values())
    assert false_firm / runs <= 0.05 + 2.5 * np.sqrt(0.05 * 0.95 / runs)   # at most 5 % (plus sampling error of the simulation)
    assert false_firm <= false_level                                       # and never more than without the last step


def test_reports_link_to_the_documents_of_the_repository(tmp_path):
    """One browser copy of METHODS.md and README.md lives in docs/ of the repository; reports link to it and copy nothing."""
    import shutil
    from pathlib import Path
    from bonecanalnet import report as R
    repo = Path(R.__file__).resolve().parent.parent
    docs = R.docs_folder()
    assert docs == repo / "docs" and (docs / "METHODS.html").exists() and (docs / "README.html").exists()
    link = R.methods_link("9.10")
    assert (docs / "METHODS.html").as_uri() + "#sec-9-10" in link and "docs/METHODS.html" in link
    page = (docs / "METHODS.html").read_text(encoding="utf-8")
    assert "id='sec-9-10'" in page and "id='sec-4'" in page and "Benjamini" in page and "<table" in page
    assert "href='METHODS.html'" in (docs / "README.html").read_text(encoding="utf-8")      # the README links to the methods inside docs/
    # the files in docs/ are those of the present METHODS.md and README.md (run `bonecanalnet docs` after editing them)
    for name in ("METHODS.md", "README.md"):
        shutil.copy(repo / name, tmp_path / name)
    for f in R.build_docs(tmp_path):
        assert f.read_text(encoding="utf-8") == (docs / f.name).read_text(encoding="utf-8"), f"{f.name}: run `bonecanalnet docs`"
    assert not (tmp_path / "METHODS.html").exists()


def test_shares_of_the_error_rate_add_up_to_one():
    assert sum(ST.REGION_SHARE.values()) == pytest.approx(1.0) and set(ST.REGION_SHARE) == set(ST.REGION_LEVELS)
    # only two of the four ways were tested: the shares are rescaled to them
    two = {"axial": pd.DataFrame({"t": [3.0], "p_fwe_all_maps": [0.01]}), "map_all": pd.DataFrame({"t": [3.0], "p_fwe_all_maps": [0.01]}), "map_zone": pd.DataFrame()}
    out = ST.global_correction(two)
    assert out["axial"].alpha_share.iloc[0] == pytest.approx(0.75) and out["map_all"].alpha_share.iloc[0] == pytest.approx(0.25)
    assert out["axial"].p_fwe_global.iloc[0] == pytest.approx(0.01 / 0.75) and out["map_all"].p_fwe_global.iloc[0] == pytest.approx(0.04)
