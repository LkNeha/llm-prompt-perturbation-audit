"""Reanalysis of the original item-level outputs (no new inference)."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import chi2, binomtest, spearmanr, pearsonr
from sklearn.metrics import roc_auc_score

from pathlib import Path
BASE = Path(__file__).resolve().parents[1]  # neurocomputing_extension/
R = str(BASE.parent / "hcnlp_experiment_data" / "results")
OUT = str(BASE / "outputs")
os.makedirs(OUT, exist_ok=True)
INSTRUCT = ["llama3.1-8b-instruct", "gemma2-9b-it", "qwen2.5-7b-instruct"]
BASE = ["llama3.1-8b-base", "gemma2-9b-base", "qwen2.5-7b-base"]
TASKS = ["mnli", "bbh_date", "arc"]
CONDS = ["baseline", "lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first",
         "ctx_role", "ctx_irrelevant", "fmt_caps", "fmt_separators", "instruction_rewrite"]
PERTS = CONDS[1:]
rng = np.random.default_rng(42)


def load(m, t, c):
    d = json.load(open(f"{R}/{m}/{t}_{c}.json"))
    return d["pert_results"] if isinstance(d, dict) else d


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (m - k) * p[i])); adj[i] = run
    return adj


def bh(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p); adj = np.empty(m); prev = 1
    for k in range(m - 1, -1, -1):
        i = o[k]; prev = min(prev, p[i] * m / (k + 1)); adj[i] = prev
    return adj


def mcnemar_yates(b, c):
    if b + c == 0:
        return 1.0
    return float(chi2.sf((abs(b - c) - 1) ** 2 / (b + c), 1))


def softmax_lp(lp):
    v = np.array(list(lp.values())); v = np.exp(v - v.max()); return v / v.sum()


def js(p, q):
    m = 0.5 * (p + q)
    kl = lambda a, b: np.sum(np.where(a > 0, a * np.log(a / b), 0))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


rows, qrows, ens, xfit = [], [], [], []
marg_rows = []
for m in INSTRUCT + BASE:
    for t in TASKS:
        D = {c: load(m, t, c) for c in CONDS}
        n = len(D["baseline"])
        C = np.array([[r["correct"] for r in D[c]] for c in CONDS], dtype=int)  # [10, n]
        P = [[r["predicted_label"] for r in D[c]] for c in CONDS]
        base = C[0]
        bm = np.array([r["margin"] for r in D["baseline"]])
        # Cochran's Q across the 10 conditions
        k = C.shape[0]; Tj = C.sum(1); Li = C.sum(0); N = C.sum()
        den = k * N - (Li ** 2).sum()
        Q = (k - 1) * (k * (Tj ** 2).sum() - N ** 2) / den if den > 0 else 0.0
        qrows.append(dict(model=m, task=t, Q=Q, p=float(chi2.sf(Q, k - 1))))
        # Ensembling
        gold = [r["gold_label"] for r in D["baseline"]]
        ens_pred = []
        for i in range(n):
            labs = list(D["baseline"][i]["label_logprobs"].keys())
            av = [np.mean([D[c][i]["label_logprobs"][L] for c in CONDS]) for L in labs]
            ens_pred.append(labs[int(np.argmax(av))])
        vote = []
        for i in range(n):
            vals, cnt = np.unique([P[c][i] for c in range(k)], return_counts=True); vote.append(vals[cnt.argmax()])
        ens.append(dict(model=m, task=t, baseline=100 * base.mean(), mean_single=100 * C.mean(),
                        best_single=100 * C.mean(1).max(), worst_single=100 * C.mean(1).min(),
                        ensemble_logprob=100 * np.mean([a == g for a, g in zip(ens_pred, gold)]),
                        ensemble_vote=100 * np.mean([a == g for a, g in zip(vote, gold)])))
        # Cross-fitted model-matched baseline
        deltas_shared, deltas_matched = [], []
        for rep in range(200):
            perm = rng.permutation(n); A, B = perm[: n // 2], perm[n // 2:]
            for S, E in ((A, B), (B, A)):
                best = int(C[:, S].mean(1).argmax())
                d = 100 * (C[best, E].mean() - C[:, E].mean(1))  # positive = harm relative to matched baseline
                deltas_matched.append(np.delete(d, best))
        dm = np.array(deltas_matched)
        xfit.append(dict(model=m, task=t, mean_max_harm=float(dm.max(1).mean()),
                         mean_max_gain=float((-dm).max(1).mean()), mean_abs=float(np.abs(dm).mean())))
        for j, pn in enumerate(PERTS, start=1):
            pert = C[j]
            b = int(((base == 1) & (pert == 0)).sum()); c_ = int(((base == 0) & (pert == 1)).sum())
            dacc = 100 * (base.mean() - pert.mean())
            flips = np.array([P[0][i] != P[j][i] for i in range(n)])
            # paired bootstrap 90% CI for TOST
            idx = rng.integers(0, n, size=(2000, n))
            bd = 100 * (base[idx].mean(1) - pert[idx].mean(1))
            lo90, hi90 = np.percentile(bd, [5, 95]); lo95, hi95 = np.percentile(bd, [2.5, 97.5])
            jsd = np.mean([js(softmax_lp(D["baseline"][i]["label_logprobs"]), softmax_lp(D[pn][i]["label_logprobs"]))
                           for i in range(n)])
            auc = roc_auc_score(flips, -bm) if 0 < flips.sum() < n else np.nan
            rows.append(dict(model=m, task=t, pert=pn, n=n, dacc=dacc, fr=flips.mean(), b=b, c=c_,
                             ndisc=b + c_, p=mcnemar_yates(b, c_), ci95_lo=lo95, ci95_hi=hi95,
                             ci90_lo=lo90, ci90_hi=hi90, equiv2=(lo90 > -2) and (hi90 < 2),
                             jsd=jsd, auc_margin=auc, instruct=m in INSTRUCT))
            for i in range(n):
                marg_rows.append(dict(model=m, task=t, pert=pn, margin=bm[i], flip=int(flips[i])))

df = pd.DataFrame(rows)
ins = df[df.instruct].copy()
ins["p_holm81"] = holm(ins.p.values)
ins["p_bh81"] = bh(ins.p.values)
ins["p_holm_task"] = np.nan
for t in TASKS:
    mk = ins.task == t; ins.loc[mk, "p_holm_task"] = holm(ins.loc[mk, "p"].values)
q = pd.DataFrame(qrows)
qi = q[q.model.isin(INSTRUCT)].copy(); qi["p_holm9"] = holm(qi.p.values)
dsem = pd.read_csv(f"{R}/all_metrics.csv")[["model", "task", "perturbation", "d_sem"]].rename(columns={"perturbation": "pert"})
ins = ins.merge(dsem, on=["model", "task", "pert"], how="left")
mg = pd.DataFrame(marg_rows)

summary = {
    "holm81_sig": int((ins.p_holm81 < 0.05).sum()),
    "bh81_sig": int((ins.p_bh81 < 0.05).sum()),
    "holm_task_sig": int((ins.p_holm_task < 0.05).sum()),
    "bh_sig_cells": ins[ins.p_bh81 < 0.05][["model", "task", "pert", "dacc", "p_bh81"]].round(4).values.tolist(),
    "equiv2_count": int(ins.equiv2.sum()),
    "equiv2_by_task": ins.groupby("task").equiv2.sum().to_dict(),
    "underpowered": int((ins.ndisc < 20).sum()),
    "underpowered_and_equiv": int(((ins.ndisc < 20) & ins.equiv2).sum()),
    "cochranQ": qi.round(5).to_dict("records"),
    "cochranQ_base": q[q.model.isin(BASE)].round(5).to_dict("records"),
    "r_dsem_fr": pearsonr(ins.d_sem, ins.fr)[0], "r_dsem_absdacc": pearsonr(ins.d_sem, ins.dacc.abs())[0],
    "r_jsd_fr": pearsonr(ins.jsd, ins.fr)[0], "r_dsem_jsd": pearsonr(ins.d_sem, ins.jsd)[0],
    "auc_margin_instruct_median": float(ins.auc_margin.median()),
    "auc_margin_instruct_by_task": ins.groupby("task").auc_margin.median().round(3).to_dict(),
    "ensemble": pd.DataFrame(ens).round(2).to_dict("records"),
    "crossfit": pd.DataFrame(xfit).round(2).to_dict("records"),
}
# Pooled margin model per instruct model-task: flip rate by baseline-margin quartile
mi = mg[mg.model.isin(INSTRUCT)].copy()
mi["q"] = mi.groupby(["model", "task"]).margin.transform(lambda s: pd.qcut(s.rank(method="first"), 4, labels=[1, 2, 3, 4]))
summary["fr_by_margin_quartile"] = mi.groupby("q").flip.mean().round(4).to_dict()
summary["fr_by_margin_quartile_task"] = mi.groupby(["task", "q"]).flip.mean().round(4).unstack().to_dict("index")
summary["share_flips_lowest_quartile"] = float(mi[mi.q == 1].flip.sum() / mi.flip.sum())
summary["auc_margin_pooled_instruct"] = float(roc_auc_score(mi.flip, -mi.margin))
summary["auc_dsem_pooled_instruct"] = float(roc_auc_score(
    mi.flip, mi.merge(dsem, on=["model", "task", "pert"]).d_sem))
ins.to_csv(f"{OUT}/orig_cells_reanalysis.csv", index=False)
mg.to_csv(f"{OUT}/orig_margin_items.csv", index=False)
json.dump(summary, open(f"{OUT}/orig_summary.json", "w"), indent=1, default=float)
# Sanity: reproduce published p_holm
st = pd.read_csv(f"{R}/stats.csv").rename(columns={"perturbation": "pert"})
chk = ins.merge(st[["model", "task", "pert", "mcnemar_p_adj", "n_discordant"]], on=["model", "task", "pert"])
print("published-vs-recomputed max |p_holm diff|:", float((chk.p_holm81 - chk.mcnemar_p_adj).abs().max()),
      " ndisc mismatches:", int((chk.ndisc != chk.n_discordant).sum()))
print(json.dumps({k: v for k, v in summary.items() if k not in ("cochranQ_base",)}, indent=1, default=float)[:6000])
