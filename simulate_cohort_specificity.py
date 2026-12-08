"""Calibration of the cohort-heterogeneity test (case-control mode) under shared controls.

Toy protein, R residues, overlapping windows as annotations. Writes scenarios.tsv, emp_pvals.npz
and qq.png to --out. Methods: "cc" = cohort_cc_protein (no-interaction null); "case_ab" = existing
engine with ac_case = A cases, ac_control = B cases (cohort-label permutation).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from annotation_test_permutation import test_protein_annotations as run_engine
from cohort_specificity import cohort_cc_protein

R = 150
SIZES = {"SCHEMA": (40, 150), "ASD": (15, 40), "SCHEMA_x5": (200, 750), "ASD_x5": (75, 200)}
ALPHAS = (0.05, 0.01)


def make_windows(rng, n=25):
    lens = rng.integers(5, 31, n)
    starts = rng.integers(0, R - lens + 1)
    lab = np.zeros((n, R), dtype=bool)
    for i, (s, l) in enumerate(zip(starts, lens)):
        lab[i, s:s + l] = True
    return lab, {i: (f"w{i}",) for i in range(n)}


def simulate_protein(rng, sc, true_windows, lab):
    n_case, n_ctrl = (int(v * sc["mult"]) for v in SIZES[sc["size"]][:2])
    p0 = rng.dirichlet(np.ones(R))
    p0b = rng.dirichlet(np.ones(R)) if sc["batch"] else p0
    n_shared = int(sc["f"] * n_ctrl)
    shared = rng.multinomial(n_shared, p0)  # shared pool is drawn from A's baseline (== B's unless batch)
    ctrl_a = shared + rng.multinomial(n_ctrl - n_shared, p0)
    ctrl_b = shared + rng.multinomial(n_ctrl - n_shared, p0b)
    psi = {}
    for coh, val in (("a", sc["psi_a"]), ("b", sc["psi_b"])):
        w = np.ones(R)
        for t in true_windows[coh]:
            w[lab[t]] = val
        psi[coh] = w
    case_a = rng.multinomial(n_case, p0 * psi["a"] / (p0 * psi["a"]).sum())
    case_b = rng.multinomial(n_case, p0b * psi["b"] / (p0b * psi["b"]).sum())
    return pd.DataFrame({"uniprot_id": "P", "aa_pos": np.arange(1, R + 1), "ac_case_a": case_a,
                         "ac_control_a": ctrl_a, "ac_case_b": case_b, "ac_control_b": ctrl_b})


def emp_p(res, n_perm):
    obs = res.p_value.to_numpy()
    null = res[[f"null_pval_{i}" for i in range(n_perm)]].to_numpy()
    return (1 + (null <= obs[:, None]).sum(1)) / (1 + n_perm)


def run_scenario(sc, windows, n_reps, n_perm, seed):
    lab, meta = windows
    rng = np.random.default_rng(seed)
    out = {"cc": [], "case_ab": []}
    fwer = {m: [] for m in out}
    for rep in range(n_reps):
        df = simulate_protein(rng, sc, {"a": sc["true"], "b": sc["true_b"]}, lab)
        res_cc = cohort_cc_protein("P", df, lab, meta, R, n_perm, seed=rep)
        d2 = df.assign(ac_case=df.ac_case_a, ac_control=df.ac_case_b)
        res_ab = run_engine("P", d2, lab, meta, R, n_perm, rep, "two-sided")
        for m, res in (("cc", res_cc), ("case_ab", res_ab)):
            if res is None:
                continue
            out[m].append(emp_p(res, n_perm))
            fwer[m].append(res.local_fwer.to_numpy())
    summ = []
    for m in out:
        if not out[m]:
            continue
        P, F = np.array(out[m]), np.array(fwer[m])
        row = {**{k: sc[k] for k in ("name", "size", "mult", "f", "psi_a", "psi_b", "batch")}, "method": m,
               "n_reps": len(P)}
        # type-I per annotation: restricted to annotations that are null in both cohorts
        null_cols = [i for i in range(P.shape[2 - 1]) if i not in sc["true"] + sc["true_b"]]
        for a in ALPHAS:
            row[f"type1_p<={a}"] = (P[:, null_cols] <= a).mean()
            row[f"fwer<={a}"] = (F.min(1) <= a).mean()
            if sc["power_col"] is not None:
                row[f"power<={a}"] = (F[:, sc["power_col"]] <= a).mean()
        summ.append(row)
    return summ, {m: np.array(v)[:, [i for i in range(25) if i not in sc["true"] + sc["true_b"]]].ravel()
                  for m, v in out.items() if v}


def scenarios():
    out = []
    for size in SIZES:
        for f in (0, 0.5, 1):
            for psi in (1, 3):
                out.append(dict(name=f"H0_psi{psi}", size=size, f=f, psi_a=psi, psi_b=psi, batch=False,
                                true=[0, 1], true_b=[0, 1], power_col=None))
            out.append(dict(name="power", size=size, f=f, psi_a=3, psi_b=1, batch=False,
                            true=[0], true_b=[], power_col=0))
        out.append(dict(name="batch", size=size, f=0, psi_a=3, psi_b=3, batch=True,
                        true=[0, 1], true_b=[0, 1], power_col=None))
    for i, sc in enumerate(out):
        sc["mult"] = 5 if sc["size"].endswith("x5") else 1
        sc["size_key"] = sc["size"]
    return out


def qq_plot(path, npz, scen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"cc": "#0072B2", "case_ab": "#D55E00"}
    names = {"cc": "case-control no-interaction null", "case_ab": "case A vs case B label permutation"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True, sharey=True)
    for ax, f in zip(axes, (0, 0.5, 1)):
        for m in colors:
            ps = [npz[f"{i}_{m}"] for i, sc in enumerate(scen)
                  if sc["f"] == f and sc["name"].startswith("H0") and f"{i}_{m}" in npz]
            if not ps:
                continue
            p = np.sort(np.concatenate(ps))
            exp = (np.arange(1, len(p) + 1) - 0.5) / len(p)
            idx = np.unique(np.linspace(0, len(p) - 1, 600).astype(int))
            ax.plot(-np.log10(exp[idx]), -np.log10(p[idx]), color=colors[m], lw=2, label=names[m])
        ax.plot([0, 3], [0, 3], color="0.5", lw=1, ls="--")
        ax.set_title(f"control overlap f = {f}", fontsize=12)
        ax.set_xlabel("expected −log10 p"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("observed −log10 empirical p")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Under H0 (shared enrichment ψ ∈ {1,3}, all sizes), curves below the diagonal are conservative", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-reps", type=int, default=500)
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--out", type=Path, default=Path("outputs/cohort_specificity_sim"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    windows = make_windows(np.random.default_rng(12345))
    scen = scenarios()
    res = Parallel(n_jobs=args.n_jobs)(
        delayed(run_scenario)(sc, windows, args.n_reps, args.n_perm, 1000 + i) for i, sc in enumerate(scen))
    rows = [r for s, _ in res for r in s]
    pd.DataFrame(rows).to_csv(args.out / "scenarios.tsv", sep="\t", index=False)
    npz = {f"{i}_{m}": v for i, (_, d) in enumerate(res) for m, v in d.items()}
    np.savez_compressed(args.out / "emp_pvals.npz", **npz)
    qq_plot(args.out / "qq.png", npz, scen)


if __name__ == "__main__":
    main()
