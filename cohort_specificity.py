"""Cohort-specificity annotation test: do cohorts A and B differ in where their risk alleles fall?

denovo mode: A's de novos play "case", B's "control" in the existing annotation test
(cohort labels permuted among de novo alleles; see outputs/cohort_specificity.md).
case-control mode: null = no residue x status x cohort interaction, sampled exactly by
sample_no_interaction; statistic = Zelen exact p per annotation (cohort_cc_protein).
"""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import hypergeom

from cmh import REL_ERR
from utils import get_ac_per_residue

KEYS = ["uniprot_id", "aa_pos"]


def sample_no_interaction(case_r, a_r, tot_r, n_a, n_draws, rng):
    """Exact draws of x_A,r (A's cases per residue), shape (n_res, n_draws).

    x_r ~ central hypergeometric(M=tot_r, n=a_r, N=case_r) independently, conditioned on
    sum_r x_r = n_a. Forward convolution of partial-sum laws, backward sampling.
    """
    case_r, a_r, tot_r = (np.asarray(v, dtype=np.int64) for v in (case_r, a_r, tot_r))
    lo = np.maximum(0, a_r + case_r - tot_r)
    hi = np.minimum(a_r, case_r)
    out = np.tile(lo[:, None], (1, n_draws))
    var = np.flatnonzero(hi > lo)
    offset = int(lo[hi == lo].sum())
    pmfs = [hypergeom.pmf(np.arange(lo[r], hi[r] + 1), tot_r[r], a_r[r], case_r[r]) for r in var]
    # prefix[k]: law of the sum over var[:k] (support starts at the sum of their lo)
    prefix = [np.array([1.0])]
    for p in pmfs:
        q = np.convolve(prefix[-1], p)
        prefix.append(q / q.sum())  # rescale: avoids underflow on long proteins
    base = np.concatenate([[0], np.cumsum(lo[var])])  # base[k] = sum of lo over var[:k]
    s = np.full(n_draws, n_a - offset, dtype=np.int64)  # remaining sum, minus the lo's of var
    if len(var) and not (base[-1] <= s[0] <= base[-1] + len(prefix[-1]) - 1):
        raise ValueError("n_a is not attainable given the margins")
    for k in range(len(var) - 1, -1, -1):
        r, p, F = var[k], pmfs[k], prefix[k]
        v = np.arange(lo[r], hi[r] + 1)
        idx = s[:, None] - v[None, :] - base[k]  # index into F
        ok = (idx >= 0) & (idx < len(F))
        w = np.where(ok, p[None, :] * F[np.clip(idx, 0, len(F) - 1)], 0.0)
        cdf = np.cumsum(w, axis=1)
        u = rng.random(n_draws) * cdf[:, -1]
        j = (cdf < u[:, None]).sum(axis=1)
        x = v[np.minimum(j, len(v) - 1)]
        out[r] = x
        s = s - x
    return out


@lru_cache(maxsize=4096)
def zelen_table(s, n_a, N_a, r_a, n_b, N_b, r_b, alternative):
    """p-value for every x_a in 0..min(n_a, r_a), given S = x_a + x_b = s."""
    t = np.arange(0, min(n_a, r_a) + 1)
    pmf = hypergeom.pmf(t, N_a, n_a, r_a) * hypergeom.pmf(s - t, N_b, n_b, r_b)
    pmf = pmf / pmf.sum()
    if alternative == "greater":
        return pmf[::-1].cumsum()[::-1]  # P(X >= t): A > B
    return (pmf[None, :] * (pmf[None, :] <= pmf[:, None] * REL_ERR)).sum(axis=1)


def zelen_pvals(x_a, s, n_a, N_a, r_a, n_b, N_b, r_b, alternative="two-sided"):
    """Zelen exact homogeneity p for one annotation: P(x_A = t | S) ∝ h_A(t) h_B(S - t).

    n_k = cohort-k case alleles, N_k = cohort-k alleles in the protein, r_k = cohort-k
    alleles inside the annotation. x_a, s: equal-length vectors (or s a scalar).
    """
    x_a = np.asarray(x_a)
    s = np.broadcast_to(np.asarray(s), x_a.shape)
    out = np.empty(x_a.shape)
    for sv in np.unique(s):
        m = s == sv
        out[m] = zelen_table(int(sv), n_a, N_a, r_a, n_b, N_b, r_b, alternative)[x_a[m]]
    return out


def cohort_cc_protein(uniprot_id, prot_df, label_matrix, row_meta, seq_len, n_perm, seed=0, alternative="two-sided"):
    """Case-control cohort-heterogeneity test for one protein (same output as test_protein_annotations,
    plus or_a, or_b, or_ratio, x_a, x_b). Column 0 = observed, 1.. = draws from the null."""
    from annotation_test_permutation import local_fwer_fdr, protein_seed

    ac = {c: get_ac_per_residue(prot_df, c, seq_len)[:, 0].astype(np.int64)
          for c in ("ac_case_a", "ac_control_a", "ac_case_b", "ac_control_b")}
    n_a, n_b = ac["ac_case_a"].sum(), ac["ac_case_b"].sum()
    m_a, m_b = ac["ac_control_a"].sum(), ac["ac_control_b"].sum()
    if min(n_a, n_b, m_a, m_b) == 0:
        return None
    case_r = ac["ac_case_a"] + ac["ac_case_b"]
    a_r = ac["ac_case_a"] + ac["ac_control_a"]
    tot_r = a_r + ac["ac_case_b"] + ac["ac_control_b"]
    cols = np.flatnonzero(tot_r)
    rng = np.random.default_rng(protein_seed(uniprot_id, seed))
    draws = sample_no_interaction(case_r[cols], a_r[cols], tot_r[cols], n_a, n_perm, rng)
    x = np.column_stack([ac["ac_case_a"][cols], draws]).astype(int)  # (n_cols, 1 + n_perm)

    labels = csr_matrix(label_matrix[:, cols].astype(np.int8))
    inside = lambda v: np.asarray(labels @ v[cols].astype(int)).ravel()
    x_a = np.asarray(labels @ x)
    S, r_a, r_tot = inside(case_r), inside(a_r), inside(tot_r)
    r_b = r_tot - r_a
    N_a, N_b, n_a, n_b = int(a_r.sum()), int((tot_r - a_r).sum()), int(n_a), int(n_b)

    pvalues = np.empty(x_a.shape)
    for i in range(x_a.shape[0]):
        pvalues[i] = zelen_pvals(x_a[i], S[i], n_a, N_a, int(r_a[i]), n_b, N_b, int(r_b[i]), alternative)

    xo = x_a[:, 0]
    x_b = S - xo
    h = lambda v: v + 0.5  # Haldane
    or_a = h(xo) * h(N_a - n_a - r_a + xo) / (h(n_a - xo) * h(r_a - xo))
    or_b = h(x_b) * h(N_b - n_b - r_b + x_b) / (h(n_b - x_b) * h(r_b - x_b))
    local_fwer, local_fdr = local_fwer_fdr(pvalues[:, 0], pvalues[:, 1:])
    info = pd.DataFrame({
        "uniprot_id": uniprot_id,
        "annotation_id": ["|".join(row_meta[i]) for i in range(len(row_meta))],
        "p_value": pvalues[:, 0], "local_fwer": local_fwer, "local_fdr": local_fdr,
        "odds_ratio": or_a / or_b,
        "ac_in_case": S, "ac_in_ctrl": r_tot - S,
        "or_a": or_a, "or_b": or_b, "or_ratio": or_a / or_b, "x_a": xo, "x_b": x_b,
    })
    null = pd.DataFrame(pvalues[:, 1:], columns=[f"null_pval_{i}" for i in range(n_perm)])
    return pd.concat([info, null], axis=1)


def combine_cohorts(rvas_a: pd.DataFrame, rvas_b: pd.DataFrame, mode: str) -> pd.DataFrame:
    """One RVAS frame for run_annotation_test. See module docstring for the column layout."""
    if mode not in ("denovo", "case-control"):
        raise ValueError(f"mode must be 'denovo' or 'case-control', got {mode!r}")
    keys = KEYS + [c for c in ("aa_ref", "aa_alt") if c in rvas_a and c in rvas_b]
    counts = ["ac_case"] if mode == "denovo" else ["ac_case", "ac_control"]
    a = rvas_a[keys + counts].groupby(keys, as_index=False).sum()
    b = rvas_b[keys + counts].groupby(keys, as_index=False).sum()
    df = a.merge(b, on=keys, how="outer", suffixes=("_a", "_b"))
    cols = [c for c in df.columns if c.endswith(("_a", "_b")) and c.startswith("ac_")]
    df[cols] = df[cols].fillna(0).astype(int)
    if mode == "denovo":
        return df.rename(columns={"ac_case_a": "ac_case", "ac_case_b": "ac_control"})
    df["ac_case"] = df.ac_case_a + df.ac_case_b
    df["ac_control"] = df.ac_control_a + df.ac_control_b
    return df


def cohort_calls(het, res_a, res_b, alpha=0.05, label_a="A", label_b="B") -> pd.DataFrame:
    """Join heterogeneity results with per-cohort annotation-test results.

    call: '<label>-specific' (het significant, toward that cohort, and that cohort enriched on
    its own), 'heterogeneous_unresolved' (het significant, higher cohort not enriched alone), ''.
    shared: both cohorts enriched on their own (independent of call).
    """
    key = ["uniprot_id", "annotation_id"]
    direction = "or_ratio" if "or_ratio" in het else "odds_ratio"
    df = het[key + ["p_value", "global_fdr", direction]].rename(
        columns={"p_value": "het_p", "global_fdr": "het_fdr", direction: "direction"}
    )
    for res, tag in ((res_a, "a"), (res_b, "b")):
        r = res[key + ["global_fdr"]].rename(columns={"global_fdr": f"fdr_{tag}"})
        df = df.merge(r, on=key, how="left")
    complete = df[["fdr_a", "fdr_b"]].notna().all(axis=1)
    sig = (df.het_fdr <= alpha) & complete
    a_up = df.direction > 1
    call = np.select(
        [sig & a_up & (df.fdr_a <= alpha), sig & ~a_up & (df.fdr_b <= alpha), sig],
        [f"{label_a}-specific", f"{label_b}-specific", "heterogeneous_unresolved"],
        default="",
    )
    df["call"] = call
    df["shared"] = (df.fdr_a <= alpha) & (df.fdr_b <= alpha)
    return df


def read_table(path: Path) -> pd.DataFrame:
    from annotation_test_permutation import read_table as rt
    return rt(Path(path))


def main() -> None:
    from annotation_test_permutation import DEFAULT_MIN_ALLELES, run_annotation_test

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rvas-a", type=Path, required=True)
    p.add_argument("--rvas-b", type=Path, required=True)
    p.add_argument("--mode", choices=["case-control", "denovo"], required=True)
    p.add_argument("--label-a", default="A")
    p.add_argument("--label-b", default="B")
    p.add_argument("--ann-path", type=Path, required=True)
    p.add_argument("--ann-format", default="long", choices=["long", "wide"])
    p.add_argument("--ann-id-columns", default="concept_type,concept_value")
    p.add_argument("--ann-include", default=None)
    p.add_argument("--expand-include", default=None)
    p.add_argument("--expand-radius", type=float, default=None)
    p.add_argument("--pae-cutoff", type=float, default=0)
    p.add_argument("--reference-dir", type=Path, default=None)
    p.add_argument("--df-include-path", type=Path, default=None)
    p.add_argument("--df-filter-path", type=Path, default=None)
    p.add_argument("--min-alleles", type=int, default=DEFAULT_MIN_ALLELES)
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--alternative", default="two-sided", choices=["two-sided", "greater"])
    p.add_argument("--results-dir", type=Path, default=Path("outputs/cohort_specificity"))
    p.add_argument("--results-a", type=Path, default=None, help="per-cohort annotation-test results")
    p.add_argument("--results-b", type=Path, default=None)
    p.add_argument("--alpha", type=float, default=0.05)
    args = p.parse_args()
    if args.min_alleles < 1:
        p.error("--min-alleles must be at least 1")
    if bool(args.results_a) != bool(args.results_b):
        p.error("--results-a and --results-b go together")

    ann_id_columns = tuple(args.ann_id_columns.split(","))
    ann_df = read_table(args.ann_path)
    if args.expand_radius is not None and "radius" not in ann_df.columns:
        ann_df["radius"] = args.expand_radius
    rvas = combine_cohorts(read_table(args.rvas_a), read_table(args.rvas_b), args.mode)
    het = run_annotation_test(
        rvas, ann_df,
        ann_format=args.ann_format,
        ann_include=args.ann_include.split(",") if args.ann_include else None,
        ann_id_columns=ann_id_columns,
        expand_include=args.expand_include.split(",") if args.expand_include else None,
        pae_cutoff=args.pae_cutoff, reference_dir=args.reference_dir,
        df_filter=read_table(args.df_filter_path) if args.df_filter_path else None,
        df_include=read_table(args.df_include_path) if args.df_include_path else None,
        min_alleles=args.min_alleles, n_perm=args.n_perm, seed=args.seed,
        n_workers=args.n_workers, results_dir=args.results_dir,
        alternative=args.alternative, cohort_contrast=args.mode == "case-control",
    )
    if args.results_a:
        calls = cohort_calls(het, read_table(args.results_a), read_table(args.results_b),
                             args.alpha, args.label_a, args.label_b)
        calls.to_csv(args.results_dir / "cohort_calls.tsv.gz", sep="\t", index=False)


if __name__ == "__main__":
    main()
