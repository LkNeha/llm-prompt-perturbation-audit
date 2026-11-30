"""Analysis of the extension runs (Qwen2.5 family on the RTX 3090)."""
import json, os, glob
import numpy as np, pandas as pd
from scipy.stats import chi2, pearsonr
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, GroupKFold

from pathlib import Path
BASE = Path(__file__).resolve().parents[1]  # neurocomputing_extension/
EXT = str(BASE / "results_ext")
ORIG = str(BASE.parent / "hcnlp_experiment_data" / "results")
OUT = str(BASE / "outputs")
TASKS = ["mnli", "bbh_date", "arc"]
CONDS = ["baseline", "lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first",
         "ctx_role", "ctx_irrelevant", "fmt_caps", "fmt_separators", "instruction_rewrite"]
PERTS = CONDS[1:]
rng = np.random.default_rng(42)
S = {}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (m - k) * p[i])); adj[i] = run
    return adj


def mcn(b, c):
    return 1.0 if b + c == 0 else float(chi2.sf((abs(b - c) - 1) ** 2 / (b + c), 1))


def load_ext(key, task, extra=False):
    fn = f"{EXT}/{key}/{task}{'_extra' if extra else ''}.jsonl"
    if not os.path.exists(fn + ".done"):
        return None
    df = pd.DataFrame([json.loads(l) for l in open(fn)])
    return df


def load_orig(m, t, c):
    d = json.load(open(f"{ORIG}/{m}/{t}_{c}.json"))
    return d["pert_results"] if isinstance(d, dict) else d


def cells(df, conds=PERTS):
    """Paired metrics per perturbation from a long dataframe of one model-task."""
    piv_c = df.pivot(index="idx", columns="cond", values="correct").astype(int)
    piv_p = df.pivot(index="idx", columns="cond", values="pred")
    out = []
    base = piv_c["baseline"].values
    for c in conds:
        if c not in piv_c:
            continue
        pert = piv_c[c].values
        b = int(((base == 1) & (pert == 0)).sum()); cc = int(((base == 0) & (pert == 1)).sum())
        n = len(base)
        idx = rng.integers(0, n, size=(2000, n))
        bd = 100 * (base[idx].mean(1) - pert[idx].mean(1))
        lo90, hi90 = np.percentile(bd, [5, 95])
        share = piv_p[c].value_counts(normalize=True).iloc[0]
        out.append(dict(cond=c, n=n, base_acc=100 * base.mean(), pert_acc=100 * pert.mean(),
                        dacc=100 * (base.mean() - pert.mean()),
                        fr=float((piv_p["baseline"] != piv_p[c]).mean()), b=b, c=cc, ndisc=b + cc,
                        p=mcn(b, cc), equiv2=bool(lo90 > -2 and hi90 < 2), top_share=float(share),
                        collapsed=bool(share > 0.9)))
    return pd.DataFrame(out)


# ---------- 1. reproduction of the original Qwen runs (NF4) ----------
rep = []
for key, okey in (("qwen2.5-7b-instruct-nf4", "qwen2.5-7b-instruct"), ("qwen2.5-7b-base-nf4", "qwen2.5-7b-base")):
    for t in TASKS:
        df = load_ext(key, t)
        if df is None:
            continue
        for c in CONDS:
            o = load_orig(okey, t, c)
            e = df[df.cond == c].sort_values("idx")
            agree = np.mean([a["predicted_label"] == b for a, b in zip(o, e.pred)])
            dlp = np.max([abs(a["label_logprobs"][L] - b[L]) for a, b in zip(o, e.lp) for L in b])
            rep.append(dict(model=okey, task=t, cond=c, agree=agree, max_abs_dlp=dlp,
                            acc_orig=100 * np.mean([a["correct"] for a in o]), acc_rerun=100 * e.correct.mean()))
rep = pd.DataFrame(rep)
if len(rep):
    S["reproduction"] = dict(min_agree=float(rep.agree.min()), mean_agree=float(rep.agree.mean()),
                             max_acc_diff=float((rep.acc_orig - rep.acc_rerun).abs().max()),
                             by_model=rep.groupby("model").agree.mean().round(4).to_dict())

# ---------- 2-3. precision control and scale ladder ----------
SIZES = ["0.5b", "1.5b", "3b", "7b"]
ladder, allcells = [], []
for typ in ("instruct", "base"):
    for s in SIZES:
        key = f"qwen2.5-{s}-{typ}"
        for t in TASKS:
            df = load_ext(key, t)
            if df is None:
                continue
            cdf = cells(df[df.cond.isin(CONDS)])
            cdf["model"] = key; cdf["task"] = t; cdf["size"] = s; cdf["type"] = typ
            allcells.append(cdf)
            ladder.append(dict(model=key, type=typ, size=s, task=t, base_acc=cdf.base_acc.iloc[0],
                               mean_abs_dacc=cdf.dacc.abs().mean(), mean_fr=cdf.fr.mean(),
                               max_harm=cdf.dacc.max(), n_collapsed=int(cdf.collapsed.sum())))
if allcells:
    AC = pd.concat(allcells)
    AC["p_holm_model"] = AC.groupby("model").p.transform(lambda x: holm(x.values))
    AC.to_csv(f"{OUT}/ext_cells.csv", index=False)
    S["ladder_holm"] = {m: dict(sig=int((g.p_holm_model < .05).sum()), harm=int(((g.p_holm_model < .05) & (g.dacc > 0)).sum()),
                                improve=int(((g.p_holm_model < .05) & (g.dacc < 0)).sum()), equiv2=int(g.equiv2.sum()),
                                collapsed=int(g.collapsed.sum())) for m, g in AC.groupby("model", sort=False)}
    S["ladder"] = pd.DataFrame(ladder).round(3).to_dict("records")
    # precision: bf16 7B vs NF4 rerun
    prec = []
    for typ in ("instruct", "base"):
        for t in TASKS:
            a = load_ext(f"qwen2.5-7b-{typ}", t); b = load_ext(f"qwen2.5-7b-{typ}-nf4", t)
            if a is None or b is None:
                continue
            ca = cells(a[a.cond.isin(CONDS)]); cb = cells(b[b.cond.isin(CONDS)])
            m = a[a.cond.isin(CONDS)].merge(b[b.cond.isin(CONDS)], on=["idx", "cond"])
            prec.append(dict(type=typ, task=t, pred_agree=float((m.pred_x == m.pred_y).mean()),
                             base_acc_bf16=ca.base_acc.iloc[0], base_acc_nf4=cb.base_acc.iloc[0],
                             mean_abs_dacc_diff=float((ca.dacc.values - cb.dacc.values).__abs__().mean()),
                             r_dacc=float(pearsonr(ca.dacc, cb.dacc)[0]) if ca.dacc.std() > 0 else np.nan,
                             r_fr=float(pearsonr(ca.fr, cb.fr)[0]) if ca.fr.std() > 0 else np.nan))
    S["precision"] = pd.DataFrame(prec).round(4).to_dict("records")

# ---------- 4. hidden-state drift ----------
drift_rows, layer_prof = [], []
dsem = pd.read_csv(f"{ORIG}/all_metrics.csv")
dsem = dsem[dsem.model == "qwen2.5-7b-instruct"][["task", "perturbation", "d_sem"]].rename(columns={"perturbation": "cond"})
for typ in ("instruct", "base"):
    for s in SIZES:
        key = f"qwen2.5-{s}-{typ}"
        items = []
        for t in TASKS:
            df = load_ext(key, t)
            if df is None or "cos_drift" not in df:
                continue
            df = df[df.cond.isin(CONDS)]
            base = df[df.cond == "baseline"].set_index("idx")
            pp = df[df.cond != "baseline"].copy()
            pp["flip"] = (pp.pred.values != base.loc[pp.idx, "pred"].values).astype(int)
            pp["bmargin"] = base.loc[pp.idx, "margin"].values
            pp["task"] = t
            D = np.vstack(pp.cos_drift.values)  # [rows, L+1]
            Lh = D.shape[1]
            pp["drift_last"] = D[:, -1]
            pp["drift_mid"] = D[:, Lh // 2]
            pp["drift_mean"] = D[:, 1:].mean(1)
            items.append(pp)
            for rel in range(Lh):
                layer_prof.append(dict(model=key, task=t, layer=rel, rel_depth=rel / (Lh - 1),
                                       drift_flip=float(D[pp.flip.values == 1, rel].mean()) if pp.flip.sum() else np.nan,
                                       drift_noflip=float(D[pp.flip.values == 0, rel].mean())))
        if not items:
            continue
        X = pd.concat(items).merge(dsem, on=["task", "cond"], how="left")
        y = X.flip.values
        if 0 < y.sum() < len(y):
            r = dict(model=key, type=typ, size=s, n=len(y), flips=int(y.sum()),
                     auc_drift_last=roc_auc_score(y, X.drift_last), auc_drift_mid=roc_auc_score(y, X.drift_mid),
                     auc_drift_mean=roc_auc_score(y, X.drift_mean), auc_margin=roc_auc_score(y, -X.bmargin),
                     auc_dsem=roc_auc_score(y, X.d_sem))
            # cross-validated combination, grouped by item to avoid leakage
            groups = X.task + "_" + X.idx.astype(str)
            for name, cols in (("margin", ["lm"]), ("margin+drift", ["lm", "drift_mid", "drift_last"])):
                Z = X.assign(lm=np.log1p(X.bmargin.clip(lower=0)))[cols].values
                pr = cross_val_predict(LogisticRegression(max_iter=1000), Z, y, groups=groups,
                                       cv=GroupKFold(5), method="predict_proba")[:, 1]
                r[f"cv_auc_{name}"] = roc_auc_score(y, pr)
            # cell-level correlation of mean drift with FR
            g = X.groupby(["task", "cond"]).agg(fr=("flip", "mean"), drift=("drift_mid", "mean"), d_sem=("d_sem", "first"))
            r["r_cell_drift_fr"] = pearsonr(g.drift, g.fr)[0]
            r["r_cell_dsem_fr"] = pearsonr(g.d_sem, g.fr)[0]
            drift_rows.append(r)
if drift_rows:
    S["drift"] = pd.DataFrame(drift_rows).round(3).to_dict("records")
    pd.DataFrame(layer_prof).to_csv(f"{OUT}/ext_layer_profile.csv", index=False)

# ---------- 5. typo seed variability ----------
seed_rows = []
for typ in ("instruct", "base"):
    for s in SIZES:
        key = f"qwen2.5-{s}-{typ}"
        for t in TASKS:
            df = load_ext(key, t)
            if df is None:
                continue
            tc = ["lex_typo"] + [c for c in df.cond.unique() if c.startswith("typo_s")]
            if len(tc) < 2:
                continue
            cdf = cells(df, conds=tc)
            seed_rows.append(dict(model=key, task=t, n_seeds=len(cdf), dacc_mean=cdf.dacc.mean(),
                                  dacc_sd=cdf.dacc.std(ddof=1), dacc_min=cdf.dacc.min(), dacc_max=cdf.dacc.max(),
                                  fr_mean=cdf.fr.mean(), fr_sd=cdf.fr.std(ddof=1)))
if seed_rows:
    SR = pd.DataFrame(seed_rows); S["typo_seeds"] = SR.round(3).to_dict("records")
    S["typo_seed_sd_median"] = float(SR.dacc_sd.median()); S["typo_seed_sd_max"] = float(SR.dacc_sd.max())

# ---------- 6. content-free calibration ----------
cal_rows = []
for key in [f"qwen2.5-{s}-{t}" for t in ("instruct", "base") for s in SIZES] + ["qwen2.5-7b-instruct-nf4", "qwen2.5-7b-base-nf4"]:
    for t in TASKS:
        df = load_ext(key, t)
        if df is None or "cf_lp" not in df:
            continue
        df = df[df.cond.isin(CONDS)].copy()

        def calib(row):
            labs = list(row["lp"].keys())
            v = np.array([row["lp"][L] for L in labs]); w = np.array([row["cf_lp"][L] for L in labs])
            v = v - np.logaddexp.reduce(v); w = w - np.logaddexp.reduce(w)
            return labs[int(np.argmax(v - w))]
        df["pred_raw"] = df.pred
        df["pred"] = df.apply(calib, axis=1)
        df["correct_raw"] = df.correct
        df["correct"] = df.pred == df.gold
        raw = cells(df.assign(pred=df.pred_raw, correct=df.correct_raw)); cal = cells(df)
        for (_, a), (_, b) in zip(raw.iterrows(), cal.iterrows()):
            cal_rows.append(dict(model=key, task=t, cond=a.cond, base_raw=a.base_acc, base_cal=b.base_acc,
                                 pert_raw=a.pert_acc, pert_cal=b.pert_acc, dacc_raw=a.dacc, dacc_cal=b.dacc,
                                 fr_raw=a.fr, fr_cal=b.fr, collapsed_raw=a.collapsed, collapsed_cal=b.collapsed))
if cal_rows:
    CR = pd.DataFrame(cal_rows); CR.to_csv(f"{OUT}/ext_calibration.csv", index=False)
    g = CR.groupby("model").agg(base_raw=("base_raw", "mean"), base_cal=("base_cal", "mean"),
                                abs_dacc_raw=("dacc_raw", lambda x: x.abs().mean()),
                                abs_dacc_cal=("dacc_cal", lambda x: x.abs().mean()),
                                fr_raw=("fr_raw", "mean"), fr_cal=("fr_cal", "mean"),
                                collapsed_raw=("collapsed_raw", "sum"), collapsed_cal=("collapsed_cal", "sum"))
    S["calibration"] = g.round(3).reset_index().to_dict("records")
    S["calibration_qwen7b_base_arc_ctx_role"] = CR[(CR.model == "qwen2.5-7b-base-nf4") & (CR.task == "arc") &
                                                   (CR.cond.isin(["ctx_role", "lex_typo"]))].round(2).to_dict("records")

# ---------- 7. enlarged item sets ----------
big = []
for typ in ("instruct", "base"):
    for t in ("mnli", "arc"):
        df = load_ext(f"qwen2.5-7b-{typ}", t, extra=True)
        if df is None:
            continue
        cdf = cells(df); cdf["model"] = f"qwen2.5-7b-{typ}"; cdf["task"] = t; big.append(cdf)
if big:
    B = pd.concat(big)
    for typ in ("instruct", "base"):
        mk = B.model.str.contains(typ)
        B.loc[mk, "p_holm"] = holm(B.loc[mk, "p"].values)
    B.to_csv(f"{OUT}/ext_bigsample_cells.csv", index=False)
    S["bigsample"] = B[["model", "task", "cond", "n", "base_acc", "dacc", "fr", "ndisc", "p_holm", "equiv2"]].round(4).to_dict("records")
    S["bigsample_counts"] = B.groupby("model").apply(lambda d: dict(sig=int((d.p_holm < 0.05).sum()),
                                                                   underpowered=int((d.ndisc < 20).sum()),
                                                                   equiv2=int(d.equiv2.sum()))).to_dict()

json.dump(S, open(f"{OUT}/ext_summary.json", "w"), indent=1, default=float)
print(json.dumps(S, indent=1, default=float)[:20000])
