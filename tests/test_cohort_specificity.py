"""Tests for cohort_specificity: no-interaction sampler, Zelen p, calls, null calibration."""

import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from annotation_test_permutation import local_fwer_fdr
from annotation_test_permutation import test_protein_annotations as run_protein_annotations
from cohort_specificity import (
    cohort_calls, cohort_cc_protein, combine_cohorts, sample_no_interaction, zelen_pvals, zelen_table,
)

CASE, A, TOT = np.array([2, 3, 1, 2]), np.array([3, 4, 2, 2]), np.array([5, 6, 3, 4])


def brute_force(case, a, tot, n_a):
    lo, hi = np.maximum(0, a + case - tot), np.minimum(a, case)
    dist = {}
    for x in itertools.product(*[range(l, h + 1) for l, h in zip(lo, hi)]):
        if sum(x) == n_a:
            dist[x] = np.prod([hypergeom.pmf(xi, t, ai, c) for xi, t, ai, c in zip(x, tot, a, case)])
    z = sum(dist.values())
    return {k: v / z for k, v in dist.items()}


def test_sampler_matches_enumeration():
    n_a = 4
    exact = brute_force(CASE, A, TOT, n_a)
    draws = sample_no_interaction(CASE, A, TOT, n_a, 100_000, np.random.default_rng(0))
    assert (draws.sum(0) == n_a).all()
    assert (draws >= np.maximum(0, A + CASE - TOT)[:, None]).all() and (draws <= np.minimum(A, CASE)[:, None]).all()
    keys, counts = np.unique(draws.T, axis=0, return_counts=True)
    freq = {tuple(k): c / 100_000 for k, c in zip(keys, counts)}
    assert max(abs(freq.get(k, 0) - v) for k, v in exact.items()) < 0.01
    assert set(freq) <= set(exact)


def test_zelen_table_properties():
    args = (6, 8, 30, 12, 7, 25, 10)  # s, n_a, N_a, r_a, n_b, N_b, r_b
    two = zelen_table(*args, "two-sided")
    greater = zelen_table(*args, "greater")
    s, n_a, N_a, r_a, n_b, N_b, r_b = args
    t = np.arange(0, min(n_a, r_a) + 1)
    pmf = hypergeom.pmf(t, N_a, n_a, r_a) * hypergeom.pmf(s - t, N_b, n_b, r_b)
    pmf /= pmf.sum()
    assert np.isclose(pmf.sum(), 1)
    brute = np.array([pmf[pmf <= pmf[i] * (1 + 1e-7)].sum() for i in range(len(t))])
    assert np.allclose(two, brute)
    assert np.allclose(greater, [pmf[i:].sum() for i in range(len(t))])
    # swapping A and B: x_b = s - x_a, same two-sided p
    swapped = zelen_table(s, n_b, N_b, r_b, n_a, N_a, r_a, "two-sided")
    for ta in t:
        if 0 <= s - ta < len(swapped):
            assert np.isclose(two[ta], swapped[s - ta])
    assert np.allclose(zelen_pvals(t, s, *args[1:], "two-sided"), two)


def toy_protein(rng, n_res=40, psi=3.0, psi_b=None):
    """Windows 0:10 enriched in both cohorts; different per-residue baselines per cohort."""
    psi_b = psi if psi_b is None else psi_b
    rows = {}
    for coh, ps in (("a", psi), ("b", psi_b)):
        p0 = rng.dirichlet(np.ones(n_res))
        w = np.ones(n_res); w[:10] = ps
        pc = p0 * w / (p0 * w).sum()
        rows[f"ac_control_{coh}"] = rng.multinomial(120, p0)
        rows[f"ac_case_{coh}"] = rng.multinomial(40, pc)
    df = pd.DataFrame(rows)
    df["aa_pos"] = np.arange(1, n_res + 1)
    df["uniprot_id"] = "P1"
    return df


def labels_meta(n_res=40):
    lab = np.zeros((3, n_res), dtype=bool)
    lab[0, :10] = lab[1, 10:20] = lab[2, 25:35] = True
    return lab, {i: (f"w{i}",) for i in range(3)}


def test_null_fwer_calibrated():
    rng = np.random.default_rng(1)
    lab, meta = labels_meta()
    hits = []
    for rep in range(300):
        df = toy_protein(rng)
        res = cohort_cc_protein("P1", df, lab, meta, 40, 100, seed=rep)
        hits.append(res.local_fwer.min() <= 0.05)
    rate, se = np.mean(hits), np.sqrt(0.05 * 0.95 / 300)
    assert rate <= 0.05 + 3 * se, rate


def test_cc_detects_a_only_window():
    rng = np.random.default_rng(2)
    lab, meta = labels_meta()
    df = toy_protein(rng, psi=6.0, psi_b=1.0)
    res = cohort_cc_protein("P1", df, lab, meta, 40, 200, seed=0)
    top = res.iloc[0]
    assert top.p_value < 0.01 and top.or_ratio > 1 and res.local_fwer.iloc[0] < 0.1


def test_combine_cohorts():
    a = pd.DataFrame({"uniprot_id": "P", "aa_pos": [1, 2], "ac_case": [3, 1], "ac_control": [5, 5]})
    b = pd.DataFrame({"uniprot_id": "P", "aa_pos": [2, 3], "ac_case": [2, 4], "ac_control": [1, 1]})
    cc = combine_cohorts(a, b, "case-control").sort_values("aa_pos")
    assert cc.ac_case_a.tolist() == [3, 1, 0] and cc.ac_case_b.tolist() == [0, 2, 4]
    assert cc.ac_control.tolist() == [5, 6, 1] and cc.ac_case.tolist() == [3, 3, 4]
    dn = combine_cohorts(a, b, "denovo").sort_values("aa_pos")
    assert dn.ac_case.tolist() == [3, 1, 0] and dn.ac_control.tolist() == [0, 2, 4]


def test_cohort_calls():
    ids = ["a_spec", "b_spec", "unres", "none", "missing"]
    het = pd.DataFrame({"uniprot_id": "P", "annotation_id": ids, "p_value": .001,
                        "global_fdr": [.01, .01, .01, .5, .01], "or_ratio": [3, .3, 3, 1, 3]})
    res_a = pd.DataFrame({"uniprot_id": "P", "annotation_id": ids[:4], "global_fdr": [.01, .5, .5, .01]})
    res_b = pd.DataFrame({"uniprot_id": "P", "annotation_id": ids[:4], "global_fdr": [.01, .01, .5, .5]})
    out = cohort_calls(het, res_a, res_b, 0.05, "ASD", "SCZ").set_index("annotation_id")
    assert out.call.to_dict() == {"a_spec": "ASD-specific", "b_spec": "SCZ-specific",
                                  "unres": "heterogeneous_unresolved", "none": "", "missing": ""}
    assert out.shared.to_dict() == {"a_spec": True, "b_spec": False, "unres": False, "none": False, "missing": False}


def test_denovo_end_to_end():
    rng = np.random.default_rng(3)
    n_res = 40
    lab = np.zeros((2, n_res), dtype=bool); lab[0, :10] = lab[1, 20:30] = True
    meta = {0: ("w0",), 1: ("w1",)}
    pa = np.ones(n_res); pa[:10] = 12
    df = pd.DataFrame({"uniprot_id": "P1", "aa_pos": np.arange(1, n_res + 1),
                       "ac_case": rng.multinomial(40, pa / pa.sum()),
                       "ac_control": rng.multinomial(40, np.ones(n_res) / n_res)})
    res = run_protein_annotations("P1", df, lab, meta, n_res, 500, 0, "two-sided")
    r0 = res.iloc[0]
    assert r0.odds_ratio > 1 and r0.local_fwer < 0.05


def toy_driver_inputs(rng, psi_a, psi_b, n_prot=3):
    frames = []
    for k in range(n_prot):
        df = toy_protein(rng, psi=psi_a, psi_b=psi_b)
        df["uniprot_id"] = f"P{k}"
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    ann = pd.DataFrame({"uniprot_id": [f"P{k}" for k in range(n_prot)], "concept_type": "Domain",
                        "concept_value": "w", "start": 1, "end": 10})
    ann["radius"] = 0
    return df, ann


def test_driver_cohort_contrast(tmp_path):
    from annotation_test_permutation import run_annotation_test
    import pytest

    rng = np.random.default_rng(5)
    df, ann = toy_driver_inputs(rng, 3.0, 3.0)
    df["ac_case"] = df.ac_case_a + df.ac_case_b
    df["ac_control"] = df.ac_control_a + df.ac_control_b
    kw = dict(n_perm=100, results_dir=tmp_path / "null", alternative="two-sided", cohort_contrast=True)
    res = run_annotation_test(df, ann, **kw)
    assert res.p_value.notna().all() and res.global_fdr.min() > 0.05
    df2, ann2 = toy_driver_inputs(rng, 8.0, 1.0)
    df2["ac_case"] = df2.ac_case_a + df2.ac_case_b
    df2["ac_control"] = df2.ac_control_a + df2.ac_control_b
    res2 = run_annotation_test(df2, ann2, **{**kw, "results_dir": tmp_path / "alt"})
    assert (res2.or_ratio > 1).all() and res2.p_value.max() < 0.2
    with pytest.raises(ValueError):
        run_annotation_test(df, ann, **{**kw, "exclusive": True})
