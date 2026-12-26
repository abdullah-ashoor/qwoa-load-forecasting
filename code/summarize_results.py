#!/usr/bin/env python3
"""
Build the results workbook directly from results_*.jsonl (never by hand), with checks and paired tests.

  python summarize_results.py results_final --baselines prep_out/baselines_year3.json --out RESULTS.xlsx
  python summarize_results.py results_final results_tpe --ref QWOA:BiLSTM

Sheets
  runs        one row per (run, network, method), straight from the jsonl files
  summary     mean and SD per model, ranked by mean test MAE, plus the naive baseline
  pairwise    reference model vs each other model, paired by run:
              mean difference, exact Wilcoxon p, Holm-corrected p,
              and the Diebold-Mariano test on the hourly test-year errors of every run
  checks      duplicated rows, mixed settings, and identical test MAE values with their explanation
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

LABEL = {"QWOA": "Q-WOA", "QWOA_eps1": "Q-WOA (eps=1)", "QWOA_eps0": "Q-WOA (eps=0)"}


def model_name(method, net):
    return f"{LABEL.get(method, method)}-{net}"


def load(dirs):
    rows = []
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "results_*.jsonl"))):
            for line in open(path):
                r = json.loads(line)
                t = r["test"]
                rows.append(dict(
                    model=model_name(r["method"], r["network"]), method=r["method"], network=r["network"],
                    run=r["run"], preset=r["preset"], fit_seeds=r.get("fit_seeds", 1),
                    fit_lambda=r.get("fit_lambda", 0.0), final_seeds=r.get("final_ensemble_size", 1),
                    q_mode=r.get("q_mode", "paper"), qw=json.dumps(r.get("qw", {}), sort_keys=True),
                    val_mean_MW=r.get("val_mean_MW", r.get("best_fitness_MW")),
                    test_MAE=t["MAE"], test_RMSE=t["RMSE"], test_R2=t["R2"], test_MAPE_pct=t["MAPE_pct"],
                    opt_time_min=r["opt_time_s"] / 60, n_evals=r["n_evals"], iterations=r["iterations"],
                    best_hp=json.dumps(r["best_hp"], sort_keys=True),
                    preds=os.path.join(d, "preds", f"r{r['run']}_{r['network']}_{r['method']}.npz"),
                    source=path))
    if not rows:
        sys.exit("no results_*.jsonl found in " + ", ".join(dirs))
    return pd.DataFrame(rows)


def checks(df):
    out = []
    dup = df[df.duplicated(["model", "run"], keep=False)]
    for (m, r), g in dup.groupby(["model", "run"]):
        out.append(dict(check="DUPLICATE ROW", detail=f"{m} run {r} appears {len(g)} times",
                        files="; ".join(g["source"].unique())))
    for col in ["preset", "fit_seeds", "fit_lambda", "final_seeds", "q_mode"]:
        if df[col].nunique() > 1:
            out.append(dict(check="MIXED SETTINGS", detail=f"{col} has values {sorted(df[col].unique().tolist())}",
                            files="Methods must be compared under the same settings."))
    q = df[df.method.str.startswith("QWOA")]
    if q["qw"].nunique() > 1:
        out.append(dict(check="MIXED SETTINGS", detail="QWOA rows use different QW settings", files=""))
    for mae, g in df.groupby(df["test_MAE"].round(9)):
        if len(g) < 2:
            continue
        same_hp = g["best_hp"].nunique() == 1 and g["network"].nunique() == 1
        why = ("same network, same run and same best hyperparameters: the optimizers returned the same "
               "configuration (usually the best member of the shared initial population), so the fixed-seed "
               "final model is identical. Legitimate." if same_hp and g["run"].nunique() == 1
               else "NOT explained by the code (different networks, runs or hyperparameters): check the files.")
        out.append(dict(check="IDENTICAL TEST MAE", detail=f"{mae:.6f} MW in " + ", ".join(
            f"{a} run {b}" for a, b in zip(g["model"], g["run"])), files=why))
    return pd.DataFrame(out or [dict(check="OK", detail="no problems found", files="")])


def summary(df, baselines):
    agg = df.groupby("model").agg(
        runs=("run", "nunique"),
        val_MAE_mean=("val_mean_MW", "mean"),
        test_MAE_mean=("test_MAE", "mean"), test_MAE_SD=("test_MAE", "std"),
        test_RMSE_mean=("test_RMSE", "mean"), test_RMSE_SD=("test_RMSE", "std"),
        test_R2_mean=("test_R2", "mean"), test_MAPE_mean=("test_MAPE_pct", "mean"),
        opt_time_min_mean=("opt_time_min", "mean"), n_evals_mean=("n_evals", "mean"),
    ).sort_values("test_MAE_mean").reset_index()
    agg.insert(0, "rank", range(1, len(agg) + 1))
    if baselines:
        b = json.load(open(baselines))["typical_year_profile_y1y2"]
        agg = pd.concat([agg, pd.DataFrame([dict(rank=None, model="Naive typical-year profile",
                                                 test_MAE_mean=b["MAE"], test_RMSE_mean=b["RMSE"],
                                                 test_R2_mean=b["R2"], test_MAPE_mean=b["MAPE_pct"])])])
        agg["skill_vs_naive_pct"] = 100 * (1 - agg["test_MAE_mean"] / b["MAE"])
    return agg


def dm_test(e1, e2, lag):
    """Diebold-Mariano on absolute errors, Newey-West variance with `lag` lags. stat < 0: model 1 better."""
    d = np.abs(e1) - np.abs(e2)
    n = len(d)
    dc = d - d.mean()
    v = np.dot(dc, dc) / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / n
    stat = d.mean() / math.sqrt(v / n)
    return stat, math.erfc(abs(stat) / math.sqrt(2))


def pairwise(df, ref, lag):
    R = df[df.model == ref].set_index("run")
    if R.empty:
        sys.exit(f"reference model {ref} not found; models: {sorted(df.model.unique())}")
    out = []
    for m in sorted(df.model.unique()):
        if m == ref:
            continue
        O = df[df.model == m].set_index("run")
        runs = sorted(set(R.index) & set(O.index))
        if not runs:
            continue
        diff = np.array([R.loc[r, "test_MAE"] - O.loc[r, "test_MAE"] for r in runs])
        p = float(stats.wilcoxon(diff, alternative="two-sided", method="exact").pvalue) if np.any(diff) else 1.0
        dms, better = [], 0
        for r in runs:
            fa, fb = R.loc[r, "preds"], O.loc[r, "preds"]
            if os.path.exists(fa) and os.path.exists(fb):
                A, B = np.load(fa), np.load(fb)
                s, pv = dm_test(A["pred_MW"] - A["actual_MW"], B["pred_MW"] - B["actual_MW"], lag)
                dms.append(s)
                better += int(s < 0 and pv < 0.05)
        out.append(dict(reference=ref, competitor=m, paired_runs=len(runs),
                        mean_diff_MAE_MW=diff.mean(), ref_better_in_runs=int((diff < 0).sum()),
                        wilcoxon_p=p, min_possible_p=2 / 2 ** len(runs),
                        DM_mean_stat=np.mean(dms) if dms else np.nan,
                        DM_runs_ref_significantly_better=better if dms else np.nan, DM_runs=len(dms)))
    P = pd.DataFrame(out)
    if not P.empty:                                     # Holm correction over the comparisons
        order = np.argsort(P["wilcoxon_p"].values)
        k, adj, running = len(P), np.empty(len(P)), 0.0
        for i, j in enumerate(order):
            running = max(running, min(1.0, (k - i) * P["wilcoxon_p"].values[j]))
            adj[j] = running
        P.insert(P.columns.get_loc("wilcoxon_p") + 1, "wilcoxon_p_holm", adj)
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="folders that contain results_*.jsonl (and preds/)")
    ap.add_argument("--baselines", default=None, help="baselines_year3.json, adds the naive baseline row")
    ap.add_argument("--ref", default="QWOA:BiLSTM", help="reference model as METHOD:NETWORK")
    ap.add_argument("--dm-lag", type=int, default=24, help="Newey-West lags for the DM test (24 = one day)")
    ap.add_argument("--out", default="RESULTS.xlsx")
    a = ap.parse_args()
    df = load(a.dirs)
    meth, net = a.ref.split(":")
    ref = model_name(meth, net)
    C, S, P = checks(df), summary(df, a.baselines), pairwise(df, ref, a.dm_lag)
    with pd.ExcelWriter(a.out) as w:
        S.to_excel(w, sheet_name="summary", index=False)
        P.to_excel(w, sheet_name="pairwise", index=False)
        df.drop(columns=["preds"]).sort_values(["model", "run"]).to_excel(w, sheet_name="runs", index=False)
        C.to_excel(w, sheet_name="checks", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(S[["rank", "model", "runs", "test_MAE_mean", "test_MAE_SD", "opt_time_min_mean", "n_evals_mean"]]
          .to_string(index=False))
    print()
    if not P.empty:
        print(P[["competitor", "paired_runs", "mean_diff_MAE_MW", "wilcoxon_p", "wilcoxon_p_holm",
                 "DM_runs_ref_significantly_better", "DM_runs"]].to_string(index=False))
    print("\nCHECKS:")
    print(C.to_string(index=False))
    print("\nwritten:", a.out)


if __name__ == "__main__":
    main()
