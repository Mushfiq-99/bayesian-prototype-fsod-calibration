#!/usr/bin/env python
"""Recompute the paper's tables and statistical tests from the archived per-detection records.

CPU only: no detector, no GPU, no VOC images. Every number in Tables 3 to 10 of the paper, the run-level and
mixed-model tests, the penalty decomposition and the calibration results without the score cut-off are rebuilt
from the files in the Zenodo data archive.

    python reproduce/reproduce_report.py --data /path/to/FSOD_Q2_outputs

--data is the folder that contains fw_v1/ and pnc_v1/ after unpacking the archive. The report is printed and
written to <data>/fw_v1/revision/report/reproduced_report_<time>.txt; tables go to fw_v1/revision/tables/.
This file is generated from the notebook report cells (R0, R1, R2-REPORT, R4-REPORT, R6-REPORT), so it runs the
same code as the notebooks.
"""
import argparse, os, sys, json, math, time, pickle, random, warnings
import numpy as np, pandas as pd
from scipy import stats as _st

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True, help="folder containing fw_v1/ and pnc_v1/")
ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (default 2000)")
args = ap.parse_args()

SAVE_DIR = os.path.abspath(args.data)
FW_DIR, PNC_DIR = os.path.join(SAVE_DIR, "fw_v1"), os.path.join(SAVE_DIR, "pnc_v1")
if not os.path.isdir(FW_DIR):
    sys.exit(f"{FW_DIR} not found: --data must point to the folder that contains fw_v1/")
REV_DIR = os.path.join(FW_DIR, "revision")
for _d in ("tables", "report"): os.makedirs(os.path.join(REV_DIR, _d), exist_ok=True)

# ---------------- the notebook settings the report cells read ----------------
FW_PROGRESS       = os.path.join(FW_DIR, "fw_progress.pkl")
FW_JOINT_PROGRESS = os.path.join(FW_DIR, "fw_joint_progress.pkl")
FWCD_PROGRESS     = os.path.join(FW_DIR, "fw_cd_progress.pkl")
R2_PROGRESS       = os.path.join(REV_DIR, "r2_progress.pkl")
R6_PROGRESS       = os.path.join(REV_DIR, "r6_progress.pkl")
_cfg = {}
if os.path.exists(FW_PROGRESS):
    with open(FW_PROGRESS, "rb") as f: _cfg = pickle.load(f).get("config", {}) or {}
SPLITS     = list(_cfg.get("SPLITS", ["split1", "split2", "split3"]))
SHOTS      = list(_cfg.get("SHOTS", [1, 3, 5, 10]))
FW_SEEDS   = list(_cfg.get("SEEDS", [0, 1, 2, 3, 4]))
PRIOR_VAR  = 1e-3                     # variance floor used during training
N_BOOT     = args.boot
R2_HEADS, R2_SEEDS, R2_T_SENS = ["std", "joint"], list(FW_SEEDS), [10, 200]
R2_METHODS = (["deterministic", "deterministic_ts", "deterministic_tsk", "det_norm", "det_tauK", "det_plattK",
               "bayesian", "bayesian_ts"] + [f"bayesian_T{t}" for t in R2_T_SENS])
R4_SEEDS   = [0, 1]
REV_TAG    = "reproduced"
REPORT     = {}

def _ece(conf, correct, n_bins=15):
    conf = np.asarray(conf, dtype=float); correct = np.asarray(correct, dtype=float)
    if len(conf) == 0: return float("nan")
    bins = np.linspace(0, 1, n_bins + 1); ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf >= lo) & (conf < hi) if i < n_bins - 1 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0: continue
        ece += (m.sum() / len(conf)) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)

def _fw_load(path, fresh):
    if os.path.exists(path):
        with open(path, "rb") as f: return pickle.load(f)
    return fresh

def _fw_records(R):
    out = {}
    for (g, K, seed), rel in R.get("units", {}).items():
        p = os.path.join(FW_DIR, rel)
        if not os.path.exists(p): continue
        with open(p, "rb") as f:
            for m, a in pickle.load(f).items(): out[(m, g, K, seed)] = a
    return out

def _abl_prog(arm): return os.path.join(FW_DIR, "ablation", f"{arm}_progress.pkl")
def _r2_unit_path(head, split, K, seed): return os.path.join(REV_DIR, "units", f"r2_{head}_{split}_K{K}_s{seed}.pkl")
def _r4_path(seed): return os.path.join(REV_DIR, "xai", f"xai_rev_seed{seed}.pkl")
RV  = _fw_load(R2_PROGRESS, dict(done=set(), fits={}, check={}))

# ======== from notebook cell R0 (metrics and statistics) ========
# ---------------- calibration metrics ----------------
def _ece_w(c, y, n=15):
    return _ece(c, y, n_bins=n)                     # the same estimator as every earlier report

def _ece_m(c, y, n=15):
    """Equal-mass (adaptive) ECE."""
    c, y = np.asarray(c, float), np.asarray(y, float)
    if len(c) == 0: return float("nan")
    parts = [p for p in np.array_split(np.argsort(c, kind="stable"), min(n, len(c))) if len(p)]
    return float(sum(len(p) / len(c) * abs(c[p].mean() - y[p].mean()) for p in parts))

def _brier(c, y):
    c, y = np.asarray(c, float), np.asarray(y, float)
    return float(np.mean((c - y) ** 2)) if len(c) else float("nan")

def _nll(c, y):
    c, y = np.clip(np.asarray(c, float), 1e-6, 1 - 1e-6), np.asarray(y, float)
    return float(-np.mean(y * np.log(c) + (1 - y) * np.log(1 - c))) if len(c) else float("nan")

def _laece(c, iou, n=15):
    """Localisation-aware ECE (Kuzucu et al.): target = IoU for a correct detection, 0 otherwise; 15 equal-width bins."""
    c, iou = np.asarray(c, float), np.asarray(iou, float)
    if len(c) == 0: return float("nan")
    t = np.where(iou >= 0.5, iou, 0.0); bins = np.linspace(0, 1, n + 1); e = 0.0
    for i in range(n):
        m = (c >= bins[i]) & ((c < bins[i + 1]) if i < n - 1 else (c <= bins[i + 1]))
        if m.any(): e += m.sum() / len(c) * abs(t[m].mean() - c[m].mean())
    return float(e)

def _auc(u, err):
    u, err = np.asarray(u, float), np.asarray(err, int)
    if len(u) < 2 or err.min() == err.max(): return float("nan")
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(err, u))

def rec_metrics(a, label="correct"):
    """Metrics of one configuration from packed detection records (dict of arrays; {} = no detections)."""
    if not a or "score" not in a or len(a["score"]) == 0:
        return dict(n=0, conf=np.nan, prec=np.nan, ECE=np.nan, aECE=np.nan, Brier=np.nan, NLL=np.nan, LaECE=np.nan,
                    AUROC_ent=np.nan, AUROC_var=np.nan)
    c, y = np.asarray(a["score"], float), np.asarray(a[label], float)
    iou = np.asarray(a.get("iou", np.where(y > 0, 1.0, 0.0)), float)
    return dict(n=len(c), conf=float(c.mean()), prec=float(y.mean()), ECE=_ece_w(c, y), aECE=_ece_m(c, y),
                Brier=_brier(c, y), NLL=_nll(c, y), LaECE=_laece(c, iou),
                AUROC_ent=_auc(a["unc_entropy"], 1 - y) if "unc_entropy" in a else np.nan,
                AUROC_var=_auc(a["unc_var"], 1 - y) if "unc_var" in a and np.any(np.asarray(a["unc_var"]) > 0) else np.nan)


# ---------------- statistics at three levels ----------------
def _paired(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; n = len(d)
    if n < 2: return dict(n=n, mean=float(d.mean()) if n else np.nan, lo=np.nan, hi=np.nan, p_t=np.nan, p_w=np.nan)
    m, se = d.mean(), d.std(ddof=1) / math.sqrt(n); q = _st.t.ppf(0.975, n - 1)
    p_t = float(_st.ttest_1samp(d, 0).pvalue) if se > 0 else (0.0 if m != 0 else 1.0)
    try: p_w = float(_st.wilcoxon(d).pvalue) if n >= 6 and np.any(d != 0) else np.nan
    except ValueError: p_w = np.nan
    return dict(n=n, mean=float(m), lo=float(m - q * se), hi=float(m + q * se), p_t=p_t, p_w=p_w)

def _mixed(df):
    """d ~ 1 with a random intercept per training run (seed) and a variance component per split / dataset (g2)."""
    df = df.dropna(subset=["d"])
    if len(df) < 6 or df["seed"].nunique() < 2: return dict(mean=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    import statsmodels.formula.api as smf
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vc = {"g2": "0 + C(g2)"} if df["g2"].nunique() > 1 else None
            fits = []
            for kw in (dict(), dict(method=["powell", "lbfgs"])):
                try: fits.append(smf.mixedlm("d ~ 1", df, groups=df["seed"], vc_formula=vc).fit(reml=True, **kw))
                except Exception: pass
            # keep a fit that converged with a usable standard error; take the higher likelihood
            ok = [r for r in fits if r.converged and np.isfinite(r.bse.iloc[0]) and r.bse.iloc[0] > 0]
            if not ok:   # fall back to one random intercept per head (split x seed)
                hd = df.assign(_h=df["g2"].astype(str) + "|" + df["seed"].astype(str))
                ok = [smf.mixedlm("d ~ 1", hd, groups=hd["_h"]).fit(reml=True)]
            r = max(ok, key=lambda x: x.llf)
        ci = r.conf_int().loc["Intercept"]
        return dict(mean=float(r.fe_params["Intercept"]), lo=float(ci[0]), hi=float(ci[1]), p=float(r.pvalues["Intercept"]))
    except Exception as e:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, p=np.nan, err=str(e)[:60])

def compare_levels(df):
    """df: columns d (paired difference per configuration), g2 (split or dataset), seed."""
    df = df.dropna(subset=["d"])
    return dict(cfg=_paired(df["d"]),
                head=_paired(df.groupby(["g2", "seed"])["d"].mean()),
                run=_paired(df.groupby("seed")["d"].mean()),
                mixed=_mixed(df))

def _holm(ps):
    ps = np.asarray(ps, float); out = np.full(len(ps), np.nan); ok = ~np.isnan(ps)
    idx = np.argsort(np.where(ok, ps, np.inf)); m = int(ok.sum()); run = 0.0
    for r, i in enumerate(idx[:m]):
        run = max(run, min(1.0, (m - r) * ps[i])); out[i] = run
    return out

def _fp(p):
    return "  n/a " if p is None or (isinstance(p, float) and np.isnan(p)) else ("<0.001" if p < 0.001 else f"{p:.3f}")

def _fci(r):
    return f"{r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]" if not np.isnan(r.get("mean", np.nan)) else "n/a"


# ======== from notebook cell R1 ========
# ============================================================
# R1) Reanalysis of the saved detection records (no GPU work).
#     Brier, NLL, equal-mass ECE, LaECE, kept counts, bootstrap CIs.
#     Every key comparison at configuration, head and run level, plus a mixed-effects model.
#     The joint-loss Det + TS-K row at K = 1.
# ============================================================
REV_SOURCES = {"std": FW_PROGRESS, "joint": globals().get("FW_JOINT_PROGRESS", os.path.join(FW_DIR, "fw_joint_progress.pkl"))}
for _arm in ("cal", "rank", "lam0.3", "lam3"):
    REV_SOURCES[f"abl_{_arm}"] = _abl_prog(_arm)
REV_SOURCES["cd"] = globals().get("FWCD_PROGRESS", os.path.join(FW_DIR, "fw_cd_progress.pkl"))

def _split_group(src, g):
    if src == "cd":
        _, dname, cond = g.split(":"); return dname, cond
    return g, ""

def r1_load():
    rows, naps = [], []
    for src, path in REV_SOURCES.items():
        if not os.path.exists(path):
            print(f"  {src:10s}: {os.path.basename(path)} not found, skipped"); continue
        R = _fw_load(path, None); recs = _fw_records(R); n0 = len(rows)
        for (m, g, K, seed), a in recs.items():
            if g.endswith(":base"): continue
            g2, cond = _split_group(src, g)
            rows.append(dict(source=src, cond=cond, method=m, g2=g2, K=int(K), seed=int(seed), **rec_metrics(a)))
        for n in R.get("nap", []):
            if n["group"].endswith(":base"): continue
            g2, cond = _split_group(src, n["group"])
            naps.append(dict(source=src, cond=cond, method=n["method"], g2=g2, K=int(n["K"]), seed=int(n["seed"]), nAP50=float(n["nAP50"])))
        print(f"  {src:10s}: {len(rows) - n0} configurations x methods")
    cfg = pd.DataFrame(rows)
    if naps:
        cfg = cfg.merge(pd.DataFrame(naps), on=["source", "cond", "method", "g2", "K", "seed"], how="left")
    cfg.to_csv(os.path.join(REV_DIR, "tables", "r1_configurations.csv"), index=False)
    return cfg

def _side(cfg, src, m, metric, K=None, cond=""):
    s = cfg[(cfg.source == src) & (cfg.method == m) & (cfg.cond == cond)]
    if K is not None: s = s[s.K == K]
    return s[["g2", "K", "seed", metric]]

def r1_compare(cfg, a, b, metric="ECE", K=None, cond=""):
    A, B = _side(cfg, *a, metric, K, cond), _side(cfg, *b, metric, K, cond)
    m = A.merge(B, on=["g2", "K", "seed"], suffixes=("_a", "_b"))
    return compare_levels(pd.DataFrame(dict(d=m[f"{metric}_a"] - m[f"{metric}_b"], g2=m["g2"], seed=m["seed"])))

# (id, family, description, A, B, metric, K, cond)  -- A, B = (source, method)
R1_COMPARISONS = [
    ("P1",   "primary", "Bayesian - Deterministic",                      ("std", "bayesian"), ("std", "deterministic"), "ECE", None, ""),
    ("F1",   "F", "DAP - Bayesian",                                      ("std", "bayesian_dap"), ("std", "bayesian"), "ECE", None, ""),
    ("F2",   "F", "Bayes + spread T - Bayes + TS",                       ("std", "bayesian_sts"), ("std", "bayesian_ts"), "ECE", None, ""),
    ("F3",   "F", "full extension - Det + TS",                           ("std", "bayesian_dap_sts"), ("std", "deterministic_ts"), "ECE", None, ""),
    ("F4",   "F", "full extension - Det + TS-K",                         ("std", "bayesian_dap_sts"), ("std", "deterministic_tsk"), "ECE", None, ""),
    ("F5",   "F", "full extension - Det + spread T",                     ("std", "bayesian_dap_sts"), ("std", "deterministic_sts"), "ECE", None, ""),
    ("J1",   "J", "joint Bayesian - standard Bayesian",                  ("joint", "bayesian"), ("std", "bayesian"), "ECE", None, ""),
    ("J2",   "J", "joint - standard, variance AUROC",                    ("joint", "bayesian"), ("std", "bayesian"), "AUROC_var", None, ""),
    ("C2",   "C", "CD (ft RPN): DAP - Bayesian",                         ("cd", "bayesian_dap"), ("cd", "bayesian"), "ECE", None, "ft"),
    ("C3",   "C", "CD (ft RPN): full extension - Det + TS",              ("cd", "bayesian_dap_sts"), ("cd", "deterministic_ts"), "ECE", None, "ft"),
    ("C4",   "C", "CD (ft RPN): Bayesian - Deterministic",               ("cd", "bayesian"), ("cd", "deterministic"), "ECE", None, "ft"),
    ("E1",   "expl", "Bayesian - Det + TS",                              ("std", "bayesian"), ("std", "deterministic_ts"), "ECE", None, ""),
    ("E2",   "expl", "Bayesian - Det + TS-K",                            ("std", "bayesian"), ("std", "deterministic_tsk"), "ECE", None, ""),
    ("E3",   "expl", "Bayes + TS - Det + TS",                            ("std", "bayesian_ts"), ("std", "deterministic_ts"), "ECE", None, ""),
    ("R1",   "expl", "recommended - standard Det",                       ("joint", "bayesian"), ("std", "deterministic"), "ECE", None, ""),
    ("R2",   "expl", "recommended - standard Det + TS",                  ("joint", "bayesian"), ("std", "deterministic_ts"), "ECE", None, ""),
    ("R3",   "expl", "recommended - joint Det + TS",                     ("joint", "bayesian"), ("joint", "deterministic_ts"), "ECE", None, ""),
    ("R4",   "expl", "recommended - joint Det + TS-K",                   ("joint", "bayesian"), ("joint", "deterministic_tsk"), "ECE", None, ""),
    ("R4k1", "expl", "recommended - joint Det + TS-K, K = 1 only",       ("joint", "bayesian"), ("joint", "deterministic_tsk"), "ECE", 1, ""),
    ("R5k1", "expl", "recommended - std Det + TS-K, K = 1 only",         ("joint", "bayesian"), ("std", "deterministic_tsk"), "ECE", 1, ""),
    ("AB3",  "expl", "calibration term only - standard (Bayesian)",      ("abl_cal", "bayesian"), ("std", "bayesian"), "ECE", None, ""),
    ("AB3r", "expl", "ranking term only - standard (Bayesian)",          ("abl_rank", "bayesian"), ("std", "bayesian"), "ECE", None, ""),
    ("N1",   "expl", "nAP50: Bayesian - Deterministic",                  ("std", "bayesian"), ("std", "deterministic"), "nAP50", None, ""),
    ("J3",   "expl", "nAP50: joint Bayesian - standard Bayesian",        ("joint", "bayesian"), ("std", "bayesian"), "nAP50", None, ""),
    ("AB2",  "expl", "nAP50: ranking term only - standard",              ("abl_rank", "bayesian"), ("std", "bayesian"), "nAP50", None, ""),
    ("RN",   "expl", "nAP50: recommended - standard Det",                ("joint", "bayesian"), ("std", "deterministic"), "nAP50", None, ""),
]
for _m in ("Brier", "NLL", "aECE", "LaECE"):   # the main contrasts under other calibration measures
    R1_COMPARISONS += [(f"P1-{_m}", "metric", f"Bayesian - Deterministic ({_m})", ("std", "bayesian"), ("std", "deterministic"), _m, None, ""),
                       (f"R2-{_m}", "metric", f"recommended - std Det + TS ({_m})", ("joint", "bayesian"), ("std", "deterministic_ts"), _m, None, ""),
                       (f"R3-{_m}", "metric", f"recommended - joint Det + TS ({_m})", ("joint", "bayesian"), ("joint", "deterministic_ts"), _m, None, "")]

def r1_tests(cfg):
    out = []
    for cid, fam, desc, a, b, metric, K, cond in R1_COMPARISONS:
        if metric not in cfg.columns: continue
        r = r1_compare(cfg, a, b, metric, K, cond)
        if r["cfg"]["n"] == 0: continue
        out.append(dict(id=cid, family=fam, desc=desc, metric=metric, **{f"{lv}_{k}": v for lv in ("cfg", "head", "run") for k, v in r[lv].items()},
                        mix_mean=r["mixed"]["mean"], mix_lo=r["mixed"]["lo"], mix_hi=r["mixed"]["hi"], mix_p=r["mixed"]["p"]))
    T = pd.DataFrame(out)
    for col in ("cfg_p_t", "head_p_t", "run_p_t", "mix_p"):          # Holm within the families fixed before the runs
        T[col + "_holm"] = np.nan
        for fam in ("F", "J", "C"):
            m = T.family == fam
            if m.any(): T.loc[m, col + "_holm"] = _holm(T.loc[m, col].values)
    T.to_csv(os.path.join(REV_DIR, "tables", "r1_tests.csv"), index=False)
    return T

def _cluster_boot(df, metric, B=N_BOOT, seed=0):
    """Mean of `metric` with a 95% interval from resampling whole heads (split x seed) with replacement."""
    df = df.dropna(subset=[metric])
    if df.empty: return (np.nan, np.nan, np.nan)
    heads = df.groupby(["g2", "seed"])[metric].agg(["sum", "count"]).values
    rs = np.random.RandomState(seed); est = []
    for _ in range(B):
        h = heads[rs.randint(len(heads), size=len(heads))]; est.append(h[:, 0].sum() / h[:, 1].sum())
    return float(df[metric].mean()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))

R1_TABLE_METHODS = [("std", "deterministic"), ("std", "deterministic_ts"), ("std", "deterministic_tsk"), ("std", "bayesian"),
                    ("std", "bayesian_ts"), ("joint", "deterministic_ts"), ("joint", "deterministic_tsk"), ("joint", "bayesian")]

def r1_report(cfg, T):
    L = ["[R1] Reanalysis of the saved records (VOC novel unless noted)", ""]
    voc = cfg[cfg.source != "cd"]
    L.append("  Table 3 again, with kept counts, other calibration measures and 95% head-bootstrap intervals for ECE")
    L.append(f"  {'source:method':28s} {'kept':>6s} {'ECE [95% CI]':>24s} {'aECE':>7s} {'Brier':>7s} {'NLL':>7s} {'LaECE':>7s} {'conf':>6s} {'prec':>6s} {'nAP50':>6s}")
    for src, m in R1_TABLE_METHODS:
        s = voc[(voc.source == src) & (voc.method == m)]
        if s.empty: continue
        e, lo, hi = _cluster_boot(s, "ECE")
        L.append(f"  {src + ':' + m:28s} {s.n.mean():6.1f} {e:8.4f} [{lo:.4f}, {hi:.4f}] {s.aECE.mean():7.4f} {s.Brier.mean():7.4f} "
                 f"{s.NLL.mean():7.4f} {s.LaECE.mean():7.4f} {s.conf.mean():6.3f} {s.prec.mean():6.3f} {s.get('nAP50', pd.Series([np.nan])).mean():6.3f}")
    L += ["", "  ECE by K with 95% head-bootstrap intervals"]
    for src, m in R1_TABLE_METHODS:
        s = voc[(voc.source == src) & (voc.method == m)]
        if s.empty: continue
        parts = []
        for K in SHOTS:
            e, lo, hi = _cluster_boot(s[s.K == K], "ECE"); parts.append(f"K{K}: {e:.3f} [{lo:.3f}, {hi:.3f}]")
        L.append(f"  {src + ':' + m:28s} " + " | ".join(parts))
    L += ["", "  Kept detections per configuration (mean), every method", "  " + " | ".join(
        f"{src}:{m} {g.n.mean():.1f}" for (src, m), g in voc.groupby(["source", "method"]) if src in ("std", "joint"))]
    L += ["", "  Paired tests at three levels. cfg = 60 configurations, head = 15 heads (split x seed), run = 5 runs;",
          "  mixed = d ~ 1 with a random intercept per run and a variance component per split. Holm within F, J, C families.",
          f"  {'id':6s} {'comparison':44s} {'metric':9s} {'cfg mean [CI] p':38s} {'head p':>7s} {'run mean [CI] p':38s} {'mixed p':>8s} {'run Holm':>8s}"]
    for _, r in T.iterrows():
        cfg_s = f"{r.cfg_mean:+.4f} [{r.cfg_lo:+.4f}, {r.cfg_hi:+.4f}] {_fp(r.cfg_p_t)}"
        run_s = f"{r.run_mean:+.4f} [{r.run_lo:+.4f}, {r.run_hi:+.4f}] {_fp(r.run_p_t)}"
        L.append(f"  {r.id:6s} {r.desc[:44]:44s} {r.metric:9s} {cfg_s:38s} {_fp(r.head_p_t):>7s} {run_s:38s} {_fp(r.mix_p):>8s} {_fp(r.run_p_t_holm):>8s}")
    return L

print("R1: loading saved records ...")
R1_CFG = r1_load()
if R1_CFG.empty:
    print("R1: no saved records found under", FW_DIR, "- check the --data folder.")
else:
    R1_TESTS = r1_tests(R1_CFG)
    REPORT["R1"] = r1_report(R1_CFG, R1_TESTS)
    print("\n".join(REPORT["R1"]))

# ======== from notebook cell R2-REPORT ========
# ============================================================
# R2-REPORT) What the new baselines show (reads the R2 units; runs whatever is finished)
# ============================================================
def r2_load():
    rows, recs_b, epis = [], [], []
    for head in R2_HEADS:
        for split in SPLITS:
            for seed in R2_SEEDS:
                for K in SHOTS:
                    p = _r2_unit_path(head, split, K, seed)
                    if not os.path.exists(p): continue
                    with open(p, "rb") as f: U = pickle.load(f)
                    for m, (nap, a) in U["res"].items():
                        met = rec_metrics(a); met_m = rec_metrics(a, label="correct_m") if a else {"ECE": np.nan, "prec": np.nan}
                        rows.append(dict(head=head, method=m, g2=split, K=K, seed=seed, nAP50=nap, ECE_m=met_m["ECE"],
                                         prec_m=met_m["prec"], **met))
                        if m == "bayesian" and a:
                            recs_b.append(pd.DataFrame({k: np.asarray(v) for k, v in a.items()}).assign(head=head, g2=split, seed=seed))
                    epis += [dict(e, head=head, g2=split, seed=seed) for e in U["epis"]]
    return (pd.DataFrame(rows), pd.concat(recs_b, ignore_index=True) if recs_b else pd.DataFrame(), pd.DataFrame(epis))

def r2_compare(C, head_a, a, head_b, b, metric="ECE", K=None):
    A = C[(C["head"] == head_a) & (C.method == a)]; B = C[(C["head"] == head_b) & (C.method == b)]
    if K is not None: A, B = A[A.K == K], B[B.K == K]
    m = A.merge(B, on=["g2", "K", "seed"], suffixes=("_a", "_b"))
    return compare_levels(pd.DataFrame(dict(d=m[f"{metric}_a"] - m[f"{metric}_b"], g2=m["g2"], seed=m["seed"])))

R2_COMPARISONS = [
    ("std", "bayesian", "std", "det_norm", "ECE", "Bayesian - deterministic with expected-length cosine (no sampling)"),
    ("std", "bayesian", "std", "det_norm", "NLL", "  same, NLL"),
    ("std", "det_norm", "std", "deterministic", "ECE", "deterministic with expected-length cosine - Deterministic"),
    ("std", "bayesian", "std", "det_tauK", "ECE", "Bayesian - Det with per-K similarity scale"),
    ("std", "bayesian", "std", "det_plattK", "ECE", "Bayesian - Det with per-K Platt scaling"),
    ("std", "bayesian", "std", "deterministic", "ECE_m", "Bayesian - Deterministic, one-to-one matched labels"),
    ("std", "bayesian_T10", "std", "bayesian", "ECE", "T = 10 - T = 50"),
    ("std", "bayesian_T200", "std", "bayesian", "ECE", "T = 200 - T = 50"),
    ("joint", "bayesian", "joint", "det_norm", "ECE", "joint: Bayesian - expected-length cosine"),
    ("joint", "bayesian", "joint", "det_tauK", "ECE", "joint: Bayesian - per-K similarity scale"),
    ("joint", "bayesian", "joint", "det_plattK", "ECE", "joint: Bayesian - per-K Platt scaling"),
    ("joint", "bayesian", "joint", "det_plattK", "ECE", "joint: Bayesian - per-K Platt, K = 1", 1),
    ("joint", "bayesian", "joint", "deterministic_ts", "ECE_m", "joint: Bayesian - Det + TS, matched labels"),
]

def r2_report():
    C, Bd, E = r2_load()
    L = ["[R2] New baselines on the saved heads (same episodes and prototype noise as FW-1 / FW-2)", ""]
    if C.empty:
        return L + ["  no R2 unit finished yet"]
    n_units = C.groupby("head")[["g2", "K", "seed"]].apply(lambda d: len(d.drop_duplicates())).to_dict()
    L.append(f"  configurations per head type: {n_units}")
    chk = [v for v in RV["check"].values() if v] if "RV" in globals() else []
    if chk:
        same = sum(all(a == b and abs(s1 - s2) < 1e-2 for a, b, s1, s2 in v.values()) for v in chk)
        L.append(f"  reproduction of the FW runs (kept boxes and score sums, det + Bayesian): {same}/{len(chk)} units identical")
    if "RV" in globals() and RV["fits"]:
        rep = sum(bool(x.get("reproduced")) for x in RV["fits"].values())
        L.append(f"  fitting sets rebuilt with the same NLL as fw_fit: {rep}/{len(RV['fits'])}")
        for k in SHOTS:
            L.append(f"    K={k:2d}: per-K similarity scale a_K mean {np.mean([x['tauK'][str(k)] for x in RV['fits'].values()]):.3f}"
                     f" | per-K Platt slope {np.mean([x['plattK'][str(k)][0] for x in RV['fits'].values()]):.3f}"
                     f" intercept {np.mean([x['plattK'][str(k)][1] for x in RV['fits'].values()]):+.3f}")
    for head in R2_HEADS:
        s = C[C["head"] == head]
        if s.empty: continue
        L += ["", f"  {head} heads: mean over configurations",
              f"  {'method':18s} {'kept':>6s} {'ECE':>7s} {'ECE_m':>7s} {'aECE':>7s} {'Brier':>7s} {'NLL':>7s} {'conf':>6s} {'prec':>6s} {'nAP50':>6s}   conf by K / ECE by K"]
        for m in R2_METHODS:
            g = s[s.method == m]
            if g.empty: continue
            cK = " ".join(f"{g[g.K == k].conf.mean():.3f}" for k in SHOTS); eK = " ".join(f"{g[g.K == k].ECE.mean():.3f}" for k in SHOTS)
            L.append(f"  {m:18s} {g.n.mean():6.1f} {g.ECE.mean():7.4f} {g.ECE_m.mean():7.4f} {g.aECE.mean():7.4f} {g.Brier.mean():7.4f} "
                     f"{g.NLL.mean():7.4f} {g.conf.mean():6.3f} {g.prec.mean():6.3f} {g.nAP50.mean():6.3f}   {cK} / {eK}")
    L += ["", "  Paired tests (cfg = configurations, run = training runs, mixed = random run + split effects)",
          f"  {'comparison':62s} {'metric':6s} {'cfg mean [CI] p':38s} {'run mean [CI] p':38s} {'mixed p':>8s}"]
    for row in R2_COMPARISONS:
        ha, a, hb, b, metric, desc = row[:6]; K = row[6] if len(row) > 6 else None
        if C[(C["head"] == ha) & (C.method == a)].empty or C[(C["head"] == hb) & (C.method == b)].empty: continue
        r = r2_compare(C, ha, a, hb, b, metric, K)
        L.append(f"  {desc[:62]:62s} {metric:6s} {_fci(r['cfg']) + ' ' + _fp(r['cfg']['p_t']):38s} "
                 f"{_fci(r['run']) + ' ' + _fp(r['run']['p_t']):38s} {_fp(r['mixed']['p']):>8s}")
    if not Bd.empty:
        L += ["", "  Where the uncertainty penalty comes from (kept Bayesian detections; penalty = p_det - p_bayes)",
              "  norm part = p_det - p_norm (the cosine shrinks because sampled prototypes are longer); averaging part = p_norm - p_bayes",
              f"  {'head':6s} {'K':>3s} {'n':>6s} {'penalty':>8s} {'norm part':>10s} {'averaging':>10s} {'avg share':>10s} {'cos to mean':>12s} {'sampled sim':>12s}"]
        for head in R2_HEADS:
            for k in SHOTS:
                g = Bd[(Bd["head"] == head) & (Bd.K == k)]
                if g.empty: continue
                pen = (g.p_det - g.score).mean(); nrm = (g.p_det - g.p_norm).mean(); jen = (g.p_norm - g.score).mean()
                L.append(f"  {head:6s} {k:3d} {len(g):6d} {pen:8.4f} {nrm:10.4f} {jen:10.4f} {jen / pen if pen else np.nan:10.1%} "
                         f"{g.cos.mean():12.4f} {g.sim_mean.mean():12.4f}")
    if not E.empty:
        L += ["", "  Prototype length and where tr(Sigma) comes from, per support set",
              f"  {'head':6s} {'K':>3s} {'|mu|':>6s} {'sqrt(E|p|^2)':>13s} {'mean |p|':>9s} {'tr Sigma':>9s} {'from spread':>12s} {'from sigma0^2':>14s}"]
        for head in R2_HEADS:
            for k in SHOTS:
                g = E[(E["head"] == head) & (E.K == k)]
                if g.empty: continue
                L.append(f"  {head:6s} {k:3d} {g.mu_norm.mean():6.3f} {g.exp_norm.mean():13.3f} {g.samp_norm.mean():9.3f} {g.tr.mean():9.3f} "
                         f"{(g.tr_v / g.tr).mean():12.1%} {(g.tr_s0 / g.tr).mean():14.1%}")
    C.to_csv(os.path.join(REV_DIR, "tables", "r2_configurations.csv"), index=False)
    return L



# ======== from notebook cell R3 (report only) ========
R3_PATH = os.path.join(REV_DIR, "r3_timing.json")
NUM_PROPOSALS_FIXED = 250
def r3_report():
    if not os.path.exists(R3_PATH): return ["[R3] timing not run"]
    with open(R3_PATH) as f: r = json.load(f)
    tot_d = r["detector"]["mean_ms"] + r["head_det"]["mean_ms"]; tot_b = r["detector"]["mean_ms"] + r["head_bayes50"]["mean_ms"]
    return ["[R3] Wall-clock time per query image and class", f"  device {r['device']} ({r['gpu']}), {r['n_images']} images, K = 5, {r.get('n_props', NUM_PROPOSALS_FIXED)} proposals"] + \
           [f"  {k:14s} {r[k]['mean_ms']:8.2f} ms  (sd {r[k]['sd_ms']:.2f})" for k in ("detector", "head_det", "head_bayes50", "head_bayes200")] + \
           [f"  whole pipeline: deterministic {tot_d:.1f} ms, Bayesian (T = 50) {tot_b:.1f} ms, overhead {100 * (tot_b - tot_d) / tot_d:+.1f}%"]

# ======== from notebook cell R4-REPORT ========
# ============================================================
# R4-REPORT) Explanation checks with the new baselines, per training run
# ============================================================
def _w(a, b, alt="two-sided"):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 6 or np.allclose(a, b): return np.nan
    try: return float(_st.wilcoxon(a, b, alternative=alt).pvalue)
    except ValueError: return np.nan

def r4_report():
    L = ["[R4] Explanations of the recommended model with additional baselines", ""]
    for seed in R4_SEEDS:
        if not os.path.exists(_r4_path(seed)):
            L.append(f"  seed {seed}: not run"); continue
        XR = _fw_load(_r4_path(seed), None)
        eps_ = [o for u in XR["units"].values() for o in u]
        dec = pd.DataFrame([x for o in eps_ for x in o["dec"]]); cam = pd.DataFrame([x for o in eps_ for x in o["cam"]])
        dele = [x for o in eps_ for x in o["dele"]]; loo = [x for o in eps_ for x in o["loo"]]
        L.append(f"  --- training run (seed) {seed}: {len(eps_)} episodes, {len(dec)} detections, {len(cam)} explained, "
                 f"{len(loo)} with leave-one-out | units {len(XR['done'])}/{len(SPLITS) * len(SHOTS)}")
        if len(cam):
            L.append(f"  sanity: max |score through the gradient path - evaluation score| = {cam.score_check.max():.2e}")
        if dele:
            am, ar, ac = (np.array([x[f"auc_{k}"] for x in dele]) for k in ("map", "random", "centre"))
            L.append(f"  X1 deletion area (lower = the order finds what the score rests on): map {am.mean():.4f} | random {ar.mean():.4f} | "
                     f"centre-out {ac.mean():.4f}")
            L.append(f"     map < random: Wilcoxon p {_fp(_w(am, ar, 'less'))}, map better in {np.mean(am < ar):.1%} | "
                     f"map < centre-out: p {_fp(_w(am, ac, 'less'))}, map better in {np.mean(am < ac):.1%} (n = {len(am)})")
        if len(cam) and cam.rho_random_head.notna().any():
            rr = cam.rho_random_head.dropna()
            L.append(f"  model randomisation: Spearman rho between maps of the trained head and a random head, over 8 x 8 cells of the box: "
                     f"mean {rr.mean():.3f}, median {rr.median():.3f}, share above 0.5: {np.mean(rr > 0.5):.1%} (low = the map depends on the head)")
        if loo:
            rows = [(x["cos"][int(np.argmax(x["cos"]))] - x["cos"][int(np.argmin(x["cos"]))], x["delta"][int(np.argmax(x["cos"]))], x["delta"][int(np.argmin(x["cos"]))],
                     _st.spearmanr(x["cos"], x["delta"]).correlation if len(x["cos"]) > 2 and np.std(x["delta"]) > 0 else np.nan) for x in loo]
            top, bot, rho = np.array([r[1] for r in rows]), np.array([r[2] for r in rows]), np.array([r[3] for r in rows], float)
            share = np.mean([d > 0 for x in loo for d in x["delta"]])
            L.append(f"  X2 (a correctness check for a mean prototype): score drop removing the most vs least similar "
                     f"example {top.mean():+.4f} vs {bot.mean():+.4f}, p {_fp(_w(top, bot, 'greater'))}; Spearman(similarity, drop) "
                     f"{np.nanmean(rho):+.3f}; removal lowers the score in {share:.1%} of pairs")
        if len(dec):
            L.append("  X3 by K: Bayesian score, deterministic score, penalty = norm part + averaging part; raw cosine to the mean vs mean sampled similarity")
            for k in SHOTS:
                g = dec[dec.K == k]
                if g.empty: continue
                L.append(f"     K={k:2d} n={len(g):3d} | p_bayes {g.p_bayes.mean():.3f} p_det {g.p_det.mean():.3f} | penalty {g.penalty.mean():.4f}"
                         f" = norm {(g.p_det - g.p_norm).mean():.4f} + averaging {(g.p_norm - g.p_bayes).mean():.4f} | cos {g.cos.mean():.4f}"
                         f" sampled sim {g.sim_mean.mean():.4f}")
            rho_k = _st.spearmanr(dec.K, dec.penalty)
            L.append(f"     Spearman(K, penalty) {rho_k.correlation:+.3f} (p {_fp(rho_k.pvalue)}); raw cosine change K=1->10 "
                     f"{dec[dec.K == SHOTS[-1]].cos.mean() - dec[dec.K == SHOTS[0]].cos.mean():+.4f}; sampled similarity change "
                     f"{dec[dec.K == SHOTS[-1]].sim_mean.mean() - dec[dec.K == SHOTS[0]].sim_mean.mean():+.4f}")
            L.append(f"     penalty, correct vs wrong detections: {dec[dec.correct == 1].penalty.mean():.4f} vs {dec[dec.correct == 0].penalty.mean():.4f}")
        if len(cam):
            cam = cam.assign(excess=cam.mass_in_gt - cam.uniform_in_gt)
            L.append("  X5 heat inside the true box vs a uniform map over the same box (excess = map - uniform)")
            for c_, name in ((1, "correct"), (0, "wrong")):
                g = cam[cam.correct == c_]
                if len(g): L.append(f"     {name:7s} n={len(g):3d}: map {g.mass_in_gt.mean():.3f} | uniform {g.uniform_in_gt.mean():.3f} | "
                                     f"excess {g.excess.mean():+.3f} (Wilcoxon p {_fp(_w(g.mass_in_gt, g.uniform_in_gt))})")
            bins = [0, 0.3, 0.5, 0.7, 1.0001]
            for lo, hi in zip(bins[:-1], bins[1:]):
                g = cam[(cam.iou_prop_gt >= lo) & (cam.iou_prop_gt < hi)]
                if len(g): L.append(f"     box-to-truth IoU [{lo:.1f}, {min(hi, 1):.1f}): n={len(g):3d} map {g.mass_in_gt.mean():.3f} "
                                     f"uniform {g.uniform_in_gt.mean():.3f} excess {g.excess.mean():+.3f} (p {_fp(_w(g.mass_in_gt, g.uniform_in_gt))})")
        L.append("")
    return L



# ======== from notebook cell R6 (definitions only) ========
# ============================================================
# R6) Calibration WITHOUT the 0.5 score cut-off; evaluation only, resumable.
#     Every method is scored on the top 50 boxes per image after NMS (no cut-off), so methods that move scores
#     across 0.5 (per-K Platt) are compared on the same detections as everything else.
#     Same heads, same fitted parameters, same episodes and prototype noise as R2 (and as ABL-2 for the old methods).
# ============================================================
RUN_R6_GPU   = False                 # the evaluation at cut-off 0 (needs the GPU; about 1 h per head type)
R6_HEADS     = ["std", "joint"]     # set ["std"] to halve the time
R6_SEEDS     = list(FW_SEEDS)
R6_PROGRESS  = os.path.join(REV_DIR, "r6_progress.pkl")

def _r6_unit_path(head, split, K, seed):
    return os.path.join(REV_DIR, "units", f"r6_{head}_{split}_K{K}_s{seed}.pkl")

_R6_ABL = {"std": "thr0_standard", "joint": "thr0_joint"}
_R6_REF = {}
def _r6_reference(head, split, K, seed):
    """The same unit from ABL-2 (FW notebook, cut-off 0), for the reproduction check."""
    p = _abl_prog(_R6_ABL[head])
    if not os.path.exists(p): return None
    if p not in _R6_REF: _R6_REF[p] = _fw_load(p, None)
    rel = _R6_REF[p].get("units", {}).get((split, K, seed))
    if rel is None: return None
    with open(os.path.join(FW_DIR, rel), "rb") as f: return pickle.load(f)

R6V = _fw_load(R6_PROGRESS, dict(done=set(), check={}))

# ======== from notebook cell R6-REPORT ========
# ============================================================
# R6-REPORT) Calibration without the cut-off, CIs for Table 3, kappa, fitted sigma0^2, F6-F8,
#            the cross-domain configuration count and the library versions. Reads saved files only.
# ============================================================
def _r6_rows_from_units(path_fn, heads, tag):
    rows, epis = [], []
    for head in heads:
        for split in SPLITS:
            for seed in R6_SEEDS:
                for K in SHOTS:
                    p = path_fn(head, split, K, seed)
                    if not os.path.exists(p): continue
                    with open(p, "rb") as f: U = pickle.load(f)
                    for m, (nap, a) in U["res"].items():
                        met = rec_metrics(a); mm = rec_metrics(a, label="correct_m") if a else {"ECE": np.nan}
                        rows.append(dict(src=tag, head=head, method=m, g2=split, K=K, seed=seed, nAP50=nap, ECE_m=mm["ECE"], **met))
                    epis += [dict(e, head=head, g2=split, seed=seed) for e in U.get("epis", [])]
    return pd.DataFrame(rows), pd.DataFrame(epis)

def _r6_rows_from_abl():
    rows = []
    for head, arm in _R6_ABL.items():
        p = _abl_prog(arm)
        if not os.path.exists(p): continue
        R = _fw_load(p, None); nap = {(n["method"], n["group"], n["K"], n["seed"]): n["nAP50"] for n in R.get("nap", [])}
        for (m, g, K, seed), a in _fw_records(R).items():
            rows.append(dict(src="abl2", head=head, method=m, g2=g, K=int(K), seed=int(seed),
                             nAP50=nap.get((m, g, K, seed), np.nan), ECE_m=np.nan, **rec_metrics(a)))
    return pd.DataFrame(rows)

def _r6_cmp(C, ha, a, hb, b, metric="ECE", K=None):
    A = C[(C["head"] == ha) & (C["method"] == a)]; B = C[(C["head"] == hb) & (C["method"] == b)]
    if K is not None: A, B = A[A["K"] == K], B[B["K"] == K]
    m = A.merge(B, on=["g2", "K", "seed"], suffixes=("_a", "_b"))
    if m.empty: return None
    return compare_levels(pd.DataFrame(dict(d=m[f"{metric}_a"] - m[f"{metric}_b"], g2=m["g2"], seed=m["seed"])))

def _r6_boot(df, metric="ECE", B=None, seed=0):
    B = B or N_BOOT; df = df.dropna(subset=[metric])
    if df.empty: return (np.nan, np.nan, np.nan)
    h = df.groupby(["g2", "seed"])[metric].agg(["sum", "count"]).values; rs = np.random.RandomState(seed)
    est = [(lambda x: x[:, 0].sum() / x[:, 1].sum())(h[rs.randint(len(h), size=len(h))]) for _ in range(B)]
    return float(df[metric].mean()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))

R6_COMPARISONS = [
    ("std", "bayesian", "std", "deterministic", "ECE"), ("std", "bayesian", "std", "deterministic", "NLL"),
    ("std", "bayesian", "std", "deterministic", "Brier"), ("std", "bayesian", "std", "deterministic", "LaECE"),
    ("std", "bayesian", "std", "deterministic", "ECE_m"),
    ("std", "det_norm", "std", "deterministic", "ECE"),
    ("std", "bayesian", "std", "det_norm", "ECE"), ("std", "bayesian", "std", "det_norm", "NLL"),
    ("std", "bayesian", "std", "deterministic_ts", "ECE"), ("std", "bayesian", "std", "deterministic_ts", "NLL"),
    ("std", "bayesian", "std", "deterministic_ts", "Brier"), ("std", "bayesian", "std", "deterministic_ts", "LaECE"),
    ("std", "bayesian", "std", "deterministic_tsk", "ECE"), ("std", "bayesian", "std", "det_tauK", "ECE"),
    ("std", "bayesian", "std", "det_plattK", "ECE"), ("std", "bayesian", "std", "det_plattK", "NLL"),
    ("std", "bayesian", "std", "det_plattK", "Brier"),
    ("std", "det_plattK", "std", "deterministic_ts", "ECE"), ("std", "det_plattK", "std", "deterministic_ts", "NLL"),
    ("joint", "bayesian", "std", "bayesian", "ECE"),
    ("joint", "bayesian", "joint", "deterministic_ts", "ECE"), ("joint", "bayesian", "joint", "deterministic_ts", "NLL"),
    ("joint", "bayesian", "joint", "det_norm", "ECE"), ("joint", "bayesian", "joint", "det_plattK", "ECE"),
    ("joint", "bayesian", "joint", "det_plattK", "NLL"),
]
R6_TABLE = ["deterministic", "deterministic_ts", "deterministic_tsk", "det_tauK", "det_plattK", "det_norm", "bayesian", "bayesian_ts"]

def r6_report():
    L = ["[R6] Evaluation without the score cut-off", ""]
    # ---- A: calibration without the cut-off ----
    C, _ = _r6_rows_from_units(_r6_unit_path, ["std", "joint"], "r6")
    if C.empty:
        C = _r6_rows_from_abl()
        L.append("  A. Calibration without the 0.5 cut-off: R6 GPU units not found; using the ABL-2 records (old methods only)")
    else:
        chk = [v for v in R6V["check"].values() if v] if "R6V" in globals() else []
        ok = sum(all(a == b and abs(s1 - s2) < 1e-2 for a, b, s1, s2 in v.values()) for v in chk)
        L.append(f"  A. Calibration without the 0.5 cut-off (top 50 boxes per image after NMS); "
                 f"reproduction of ABL-2 (det + Bayesian kept boxes and score sums): {ok}/{len(chk)} units identical")
    if not C.empty:
        L.append(f"     configurations per head: {C.groupby('head')[['g2','K','seed']].apply(lambda d: len(d.drop_duplicates())).to_dict()}")
        for head in ("std", "joint"):
            H = C[C["head"] == head]
            if H.empty: continue
            L += ["", f"  {head} heads, cut-off 0: mean over configurations (ECE with 95% head-bootstrap interval)",
                  f"  {'method':18s} {'kept':>6s} {'ECE [95% CI]':>26s} {'ECE_m':>7s} {'aECE':>7s} {'Brier':>7s} {'NLL':>7s} {'LaECE':>7s} {'conf':>6s} {'prec':>6s} {'nAP50':>6s}   ECE by K"]
            for m in R6_TABLE:
                s = H[H["method"] == m]
                if s.empty: continue
                e, lo, hi = _r6_boot(s)
                byk = " ".join(f"{s[s.K == K].ECE.mean():.3f}" for K in SHOTS)
                L.append(f"  {m:18s} {s.n.mean():6.1f} {e:8.4f} [{lo:.4f}, {hi:.4f}] {s.ECE_m.mean():7.4f} {s.aECE.mean():7.4f} "
                         f"{s.Brier.mean():7.4f} {s.NLL.mean():7.4f} {s.LaECE.mean():7.4f} {s.conf.mean():6.3f} {s.prec.mean():6.3f} {s.nAP50.mean():6.3f}   {byk}")
        L += ["", "  Paired tests at cut-off 0 (cfg = configurations, run = training runs, mixed = random run + split effects)",
              f"  {'comparison':52s} {'metric':6s} {'cfg mean [CI] p':38s} {'run mean [CI] p':38s} {'mixed p':>8s}"]
        for ha, a, hb, b, met in R6_COMPARISONS:
            r = _r6_cmp(C, ha, a, hb, b, met)
            if r is None: continue
            L.append(f"  {(ha + ':' + a + ' - ' + hb + ':' + b)[:52]:52s} {met:6s} {_fci(r['cfg']) + ' ' + _fp(r['cfg']['p_t']):38s} "
                     f"{_fci(r['run']) + ' ' + _fp(r['run']['p_t']):38s} {_fp(r['mixed']['p']):>8s}")
    # ---- B: Table 3 at the 0.5 cut-off with head-bootstrap intervals ----
    C2, E2 = _r6_rows_from_units(_r2_unit_path, ["std", "joint"], "r2")
    if not C2.empty:
        L += ["", "  B. Table 3 (cut-off 0.5, from the R2 units): ECE with 95% head-bootstrap intervals, overall and by K"]
        for head in ("std", "joint"):
            for m in R6_TABLE + ["bayesian_T10", "bayesian_T200"]:
                s = C2[(C2["head"] == head) & (C2["method"] == m)]
                if s.empty: continue
                e, lo, hi = _r6_boot(s)
                parts = [("K%d %.3f [%.3f, %.3f]" % ((K,) + _r6_boot(s[s.K == K]))) for K in SHOTS]
                L.append(f"  {head + ':' + m:24s} all {e:.4f} [{lo:.4f}, {hi:.4f}] | " + " | ".join(parts))
    # ---- C: kappa and the prototype lengths, computed two ways ----
    if not E2.empty:
        L += ["", "  C. Shrinkage factor kappa = |mu| / sqrt(|mu|^2 + tr Sigma), per support set (cut-off 0.5 episodes)",
              f"  {'head':6s} {'K':>3s} {'n':>5s} {'mean kappa':>11s} {'sd':>6s} {'kappa of means':>15s} {'mean sqrt(|mu|^2+tr)':>21s} {'sqrt(mean |mu|^2 + mean tr)':>28s}"]
        for (head, K), g in E2.groupby(["head", "K"]):
            kap = g.mu_norm / g.exp_norm
            L.append(f"  {head:6s} {K:3d} {len(g):5d} {kap.mean():11.3f} {kap.std():6.3f} {g.mu_norm.mean() / g.exp_norm.mean():15.3f} "
                     f"{g.exp_norm.mean():21.3f} {math.sqrt((g.mu_norm ** 2).mean() + g.tr.mean()):28.3f}")
    # ---- D: fitted sigma0^2 and temperatures vs the training value ----
    L += ["", f"  D. sigma0^2 used in training: {PRIOR_VAR:g}; fitted on held-out episodes:"]
    for head, sfx in (("std", ""), ("joint", "-joint")):
        s0, td, tb = [], [], []
        for split in SPLITS:
            for seed in R6_SEEDS:
                p = os.path.join(FW_DIR, "fits", f"{split}{sfx}_seed{seed}.json")
                if not os.path.exists(p): continue
                with open(p) as f: P = json.load(f)
                s0.append(P.get("s0", np.nan)); td.append(P.get("T_det", np.nan)); tb.append(P.get("T_bayes", np.nan))
        if s0:
            L.append(f"  {head:6s} n={len(s0):2d} | sigma0^2 median {np.nanmedian(s0):.4f} range {np.nanmin(s0):.4f}-{np.nanmax(s0):.4f} "
                     f"| T_det {np.nanmin(td):.2f}-{np.nanmax(td):.2f} | T_bayes {np.nanmin(tb):.2f}-{np.nanmax(tb):.2f} "
                     f"| D*sigma0^2 at K=1: {256 * np.nanmedian(s0):.2f} (median)")
    # ---- E: F6-F8 (pre-specified) ----
    if "R1_CFG" in globals() and not R1_CFG.empty:
        V = R1_CFG[(R1_CFG.source == "std") & (R1_CFG.cond == "")]
        L += ["", "  E. Pre-specified checks F6-F8 (std heads, cut-off 0.5)"]
        A = V[V.method == "bayesian"].merge(V[V.method == "deterministic"], on=["g2", "K", "seed"], suffixes=("_a", "_b"))
        r = compare_levels(pd.DataFrame(dict(d=A.ECE_a - A.ECE_b, g2=A.g2, seed=A.seed)))
        L.append(f"  F6 run-level 95% CI of Bayesian - Deterministic ECE (n = {r['run']['n']}): {_fci(r['run'])} -> "
                 f"{'met' if r['run']['hi'] < 0 or r['run']['lo'] > 0 else 'not met'}")
        A = V[V.method == "bayesian_dap_sts"].merge(V[V.method == "deterministic"], on=["g2", "K", "seed"], suffixes=("_a", "_b"))
        if not A.empty and "nAP50_a" in A:
            rc = compare_levels(pd.DataFrame(dict(d=A.nAP50_a - A.nAP50_b, g2=A.g2, seed=A.seed)))
            L.append(f"  F7 nAP50 full extension - Deterministic: cfg {_fci(rc['cfg'])}, run {_fci(rc['run'])} -> "
                     f"{'met' if rc['cfg']['lo'] > -0.01 and rc['cfg']['hi'] < 0.01 else 'not met'} (margin +-0.01 on the cfg CI, as written)")
        kmin, kmax = min(SHOTS), max(SHOTS); f8 = []
        for seed in sorted(V.seed.unique()):
            d = {m: V[(V.method == m) & (V.seed == seed)].groupby("K").conf.mean() for m in ("bayesian_dap", "deterministic")}
            if all(kmin in d[m] and kmax in d[m] for m in d):
                f8.append((seed, d["bayesian_dap"][kmax] - d["bayesian_dap"][kmin], d["deterministic"][kmax] - d["deterministic"][kmin]))
        if f8:
            L.append("  F8 confidence change K=%d->%d, DAP vs Deterministic per run: " % (kmin, kmax)
                     + "; ".join(f"run {s}: {a:+.3f} vs {b:+.3f}" for s, a, b in f8)
                     + f" -> {'met' if all(a > b for _, a, b in f8) else 'not met'}")
        # ---- F: the cross-domain C4 configurations ----
        CD = R1_CFG[(R1_CFG.source == "cd") & (R1_CFG.cond == "ft")]
        if not CD.empty:
            A = CD[CD.method == "bayesian"].merge(CD[CD.method == "deterministic"], on=["g2", "K", "seed"], suffixes=("_a", "_b")).dropna(subset=["ECE_a", "ECE_b"])
            L += ["", "  F. Configurations behind C4 (fine-tuned RPN, both heads with detections): "
                  + ", ".join(f"{g}: {n}" for g, n in A.groupby("g2").size().items()) + f" | total {len(A)}"]
            for g, s in A.groupby("g2"):
                L.append(f"     {g}: Bayesian - Det ECE {np.mean(s.ECE_a - s.ECE_b):+.4f} over {len(s)} configurations")
    # ---- G: versions ----
    import sys, platform, scipy, sklearn
    try:
        import statsmodels; smv = statsmodels.__version__
    except Exception: smv = "n/a"
    try:
        import torch, torchvision
    except Exception:
        torch = torchvision = None
    try:
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights as _W
        wtag = f"{_W.DEFAULT} ({_W.DEFAULT.url.rsplit('/', 1)[-1]})"
    except Exception: wtag = "n/a"
    L += ["", "  G. Versions", f"  python {platform.python_version()} | torch {getattr(torch, '__version__', 'n/a')} | torchvision {getattr(torchvision, '__version__', 'n/a')} | "
          f"numpy {np.__version__} | scipy {scipy.__version__} | scikit-learn {sklearn.__version__} | pandas {pd.__version__} | statsmodels {smv}",
          f"  detector weights {wtag} | CUDA {getattr(getattr(torch, 'version', None), 'cuda', None)} | GPU {torch.cuda.get_device_name(0) if torch is not None and torch.cuda.is_available() else 'none'}"]
    return L


# ======== assemble ========
REPORT["R2"] = r2_report(); REPORT["R3"] = r3_report(); REPORT["R4"] = r4_report(); REPORT["R6"] = r6_report()
_txt = "\n".join([f"{'=' * 30} REPRODUCED REPORT {'=' * 30}", f"{time.strftime('%Y-%m-%d %H:%M')} | data {SAVE_DIR}", ""]
                 + REPORT.get("R1", ["[R1] no records"]) + [""] + REPORT["R2"] + [""] + REPORT["R3"] + [""] + REPORT["R4"] + [""] + REPORT["R6"])
_p = os.path.join(REV_DIR, "report", f"reproduced_report_{time.strftime('%Y%m%d_%H%M')}.txt")
with open(_p, "w") as f: f.write(_txt)
print("\n" + _txt); print(f"\nsaved: {_p}")
