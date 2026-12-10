import os
import pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.8, "legend.frameon": False})
K = [1, 3, 5, 10]
NAVY, TEAL, AMBER, GREY, LGREY, RED = "#14213D", "#1F7A8C", "#C7862B", "#6B7280", "#A9AFB8", "#B5483A"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out") + os.sep
os.makedirs(OUT, exist_ok=True)

def label(ax, s):
    ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")

# ---------------- Fig 2: confidence and ECE by K (FW report F1, ablation AB-S / AB-R) ----------------
conf = {"Deterministic": [0.7923, 0.7778, 0.7846, 0.7792],
        "Det. + TS": [0.6979, 0.6866, 0.6917, 0.6857],
        "Det. + TS-K": [0.7012, 0.6890, 0.6877, 0.6854],
        "Bayesian": [0.6487, 0.6889, 0.7176, 0.7354],
        "Det. + length correction": [0.657, 0.696, 0.723, 0.740],
        "Det. + per-K scale": [0.700, 0.688, 0.687, 0.684],
        "Joint loss + Bayesian": [0.6525, 0.6976, 0.7275, 0.7486]}
prec = [0.665, 0.655, 0.701, 0.731]          # precision of kept Bayesian detections (F8, conf >= 0.5)
ece = {"Deterministic": [0.1612, 0.1642, 0.1334, 0.1323],
       "Det. + TS": [0.1103, 0.1314, 0.1289, 0.1362],
       "Det. + TS-K": [0.1037, 0.1316, 0.1266, 0.1364],
       "Bayesian": [0.1164, 0.1280, 0.1222, 0.1231],
       "Det. + length correction": [0.110, 0.129, 0.130, 0.127],
       "Det. + per-K scale": [0.098, 0.129, 0.129, 0.139],
       "Joint loss + Bayesian": [0.0978, 0.1167, 0.1046, 0.1114]}
sty = {"Deterministic": dict(c=AMBER, ls="--", marker="s"),
       "Det. + TS": dict(c=GREY, ls="--", marker="^"),
       "Det. + TS-K": dict(c=LGREY, ls=":", marker="v"),
       "Bayesian": dict(c=TEAL, ls="-", marker="o"),
       "Det. + length correction": dict(c=RED, ls="-.", marker="D", ms=3.5),
       "Det. + per-K scale": dict(c="#8E6C8A", ls=":", marker="P"),
       "Joint loss + Bayesian": dict(c=NAVY, ls="-", marker="o", lw=2.2)}
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.3), dpi=300)
for m, v in conf.items():
    s = dict(lw=1.6, ms=4.5); s.update(sty[m]); axs[0].plot(K, v, label=m, **s)
axs[0].plot(K, prec, color="black", lw=1.2, ls="-", marker="x", ms=5, label="Precision of kept boxes")
axs[0].set_xscale("log"); axs[0].set_xticks(K); axs[0].set_xticklabels(K); axs[0].minorticks_off()
axs[0].set_xlabel("Support examples per class (K)"); axs[0].set_ylabel("Mean confidence of kept detections")
axs[0].set_ylim(0.62, 0.81)
for m, v in ece.items():
    s = dict(lw=1.6, ms=4.5); s.update(sty[m]); axs[1].plot(K, v, label=m, **s)
axs[1].set_xscale("log"); axs[1].set_xticks(K); axs[1].set_xticklabels(K); axs[1].minorticks_off()
axs[1].set_xlabel("Support examples per class (K)"); axs[1].set_ylabel("Expected calibration error")
axs[1].set_ylim(0.09, 0.17)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.8, bbox_to_anchor=(0.5, -0.01))
label(axs[0], "A"); label(axs[1], "B")
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(OUT + "fig2.png", dpi=300); plt.close(fig)

# ---------------- Fig 3: precision of confident detections (F8) ----------------
thr = ["0.7", "0.8", "0.9"]
P = {  # (precision, n) at K=1 and K=10 for conf >= 0.7, 0.8, 0.9
    "Deterministic": {1: [(0.711, 1419), (0.750, 1104), (0.786, 679)], 10: [(0.790, 1245), (0.817, 925), (0.872, 530)]},
    "Det. + TS": {1: [(0.767, 998), (0.795, 551), (0.871, 155)], 10: [(0.835, 826), (0.890, 409), (0.965, 115)]},
    "Bayesian": {1: [(0.761, 653), (0.821, 235), (0.944, 36)], 10: [(0.808, 1080), (0.863, 681), (0.940, 318)]}}
cols = {"Deterministic": AMBER, "Det. + TS": GREY, "Bayesian": TEAL}
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.1), dpi=300, sharey=True)
for ai, k in enumerate([1, 10]):
    ax = axs[ai]; x = np.arange(3); w = 0.26
    for j, m in enumerate(P):
        vals = [p for p, n in P[m][k]]; ns = [n for p, n in P[m][k]]
        b = ax.bar(x + (j - 1) * w, vals, w, color=cols[m], label=m, edgecolor="white", lw=0.5)
        for xi, v, n in zip(x + (j - 1) * w, vals, ns):
            ax.text(xi, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8)
            ax.text(xi, 0.515, f"n={n}", ha="center", va="bottom", fontsize=5.9, color="white", rotation=90)
    for j, t in enumerate(thr):
        ax.plot([j - 0.42, j + 0.42], [float(t), float(t)], color="black", lw=0.9, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([f"conf. ≥ {t}" for t in thr])
    ax.set_ylim(0.5, 1.02); ax.set_title(f"K = {k}", fontsize=9.5)
axs[0].set_ylabel("Precision of those detections")
axs[0].legend(loc="upper left", fontsize=7.6)
label(axs[0], "A"); label(axs[1], "B")
fig.tight_layout(); fig.savefig(OUT + "fig4.png", dpi=300); plt.close(fig)

# ---------------- Fig 4: joint loss ablation (AB-T, Bayesian head; AB-C) ----------------
arms = ["Standard", "Calibration\nterm only", "Ranking\nterm only", "Joint\n(both terms)"]
ece_b = [0.1224, 0.1188, 0.1159, 0.1077]
nap_b = [0.3567, 0.3672, 0.4057, 0.4018]
fig, axs = plt.subplots(1, 3, figsize=(7.5, 2.9), dpi=300, gridspec_kw=dict(width_ratios=[1, 1, 0.85]))
cl = [LGREY, "#7FB8C4", "#7FB8C4", NAVY]
axs[0].bar(range(4), ece_b, color=cl, edgecolor="white")
for i, v in enumerate(ece_b): axs[0].text(i, v + 0.001, f"{v:.3f}", ha="center", fontsize=7)
axs[0].axhline(0.1478, color=AMBER, ls="--", lw=1); axs[0].text(3.45, 0.1478, "plain head,\nstandard loss", fontsize=6.6, color=AMBER, ha="right", va="bottom")
axs[0].set_ylim(0.09, 0.16); axs[0].set_xticks(range(4)); axs[0].set_xticklabels(arms, fontsize=6.6)
axs[0].set_ylabel("Expected calibration error")
axs[1].bar(range(4), nap_b, color=cl, edgecolor="white")
for i, v in enumerate(nap_b): axs[1].text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=7)
axs[1].set_ylim(0.3, 0.43); axs[1].set_xticks(range(4)); axs[1].set_xticklabels(arms, fontsize=6.6)
axs[1].set_ylabel("nAP$_{50}$ (score ≥ 0.5)")
# cut-off panel: gain of joint over standard (deterministic), with and without 0.5 cut-off
g = [0.0455, 0.0057]; lo = [0.0297, 0.0007]; hi = [0.0613, 0.0106]
axs[2].bar([0, 1], g, color=[NAVY, LGREY], edgecolor="white", yerr=[[a - b for a, b in zip(g, lo)], [c - a for a, c in zip(g, hi)]],
           capsize=3, error_kw=dict(lw=0.8))
for i, v in enumerate(g): axs[2].text(i + 0.06, v + 0.003, f"+{v:.3f}", ha="left", fontsize=7)
axs[2].set_xticks([0, 1]); axs[2].set_xticklabels(["score ≥ 0.5", "every box\n(top 50)"], fontsize=7)
axs[2].set_ylabel("nAP$_{50}$ gain, joint − standard"); axs[2].set_ylim(0, 0.07)
label(axs[0], "A"); label(axs[1], "B"); label(axs[2], "C")
fig.tight_layout(); fig.savefig(OUT + "fig5.png", dpi=300); plt.close(fig)


# ---------------- Fig 3: where the calibration comes from (revision report R2) ----------------
pen_len = [0.1345, 0.0821, 0.0618, 0.0376]; pen_avg = [0.0080, 0.0058, 0.0053, 0.0037]
mu = [1.000, 0.955, 0.947, 0.939]; ep = [2.595, 1.702, 1.448, 1.220]
kap = [0.409, 0.581, 0.669, 0.778]   # mean over support sets (round-2 report, part C)
aK = [0.556, 0.550, 0.535, 0.548]
fig, axs = plt.subplots(1, 3, figsize=(7.5, 2.9), dpi=300, gridspec_kw=dict(width_ratios=[1.1, 1, 0.95]))
ax = axs[0]; xi = np.arange(4)
ax.bar(xi, pen_len, 0.58, color=TEAL, label="Longer prototype")
ax.bar(xi, pen_avg, 0.58, bottom=pen_len, color=AMBER, label="Averaging")
for i in range(4):
    ax.text(i, pen_len[i] + pen_avg[i] + 0.003, f"{100*pen_avg[i]/(pen_len[i]+pen_avg[i]):.0f}%", ha="center", fontsize=6.8, color="#8A5A12")
ax.set_xticks(xi); ax.set_xticklabels(K); ax.set_xlabel("Support examples per class (K)")
ax.set_ylabel("Penalty, deterministic − Bayesian score"); ax.set_ylim(0, 0.165); ax.legend(fontsize=7, loc="upper right")
ax = axs[1]
ax.plot(K, kap, color=TEAL, marker="o", lw=2, ms=4.5, label=r"$\kappa$ implied by the\nvariance floor")
ax.plot(K, aK, color="#8E6C8A", marker="P", ls=":", lw=1.6, ms=5, label="per-K scale fitted\non held-out data")
ax.set_xscale("log"); ax.set_xticks(K); ax.set_xticklabels(K); ax.minorticks_off(); ax.set_ylim(0.3, 0.85)
ax.set_xlabel("Support examples per class (K)"); ax.set_ylabel("Factor on the similarity scale")
ax.legend(fontsize=6.8, loc="upper left")
ax = axs[2]
lab = ["closed\nform", "T = 10", "T = 50", "T = 200"]; v = [0.1239, 0.1217, 0.1224, 0.1254]
ax.bar(range(4), v, 0.6, color=[RED, "#7FB8C4", TEAL, "#7FB8C4"], edgecolor="white")
for i, x in enumerate(v): ax.text(i, x + 0.0015, f"{x:.3f}", ha="center", fontsize=7)
ax.axhline(0.1478, color=AMBER, ls="--", lw=1); ax.text(3.4, 0.1478 + 0.002, "plain\ndeterministic", fontsize=6.4, color=AMBER, ha="right", va="bottom")
ax.axhline(0.1267, color=GREY, ls=":", lw=1); ax.text(3.4, 0.1267 + 0.0045, "Det. + TS", fontsize=6.4, color=GREY, ha="right", va="bottom")
ax.set_ylim(0.10, 0.165); ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=7)
ax.set_ylabel("Expected calibration error")
label(axs[0], "A"); label(axs[1], "B"); label(axs[2], "C")
fig.tight_layout(); fig.savefig(OUT + "fig3.png", dpi=300); plt.close(fig)

# ---------------- Fig 7: testing the explanations (revision report R4, seeds 0 and 1) ----------------
fig, axs = plt.subplots(1, 3, figsize=(7.5, 2.9), dpi=300, gridspec_kw=dict(width_ratios=[1, 1.25, 1]))
ax = axs[0]
D = {"Run 0": [0.2362, 0.2663, 0.2818], "Run 1": [0.2960, 0.3156, 0.3315]}
w = 0.26; cs = [TEAL, "#8E6C8A", GREY]; nm = ["Hottest first", "Centre outwards", "Random"]
for j in range(3):
    vals = [D[r][j] for r in D]
    ax.bar(np.arange(2) + (j - 1) * w, vals, w, color=cs[j], label=nm[j], edgecolor="white")
    for x, v_ in zip(np.arange(2) + (j - 1) * w, vals): ax.text(x, v_ + 0.004, f"{v_:.2f}", ha="center", fontsize=6.2)
ax.set_xticks([0, 1]); ax.set_xticklabels(list(D)); ax.set_ylim(0.15, 0.37)
ax.set_ylabel("Deletion area (lower = better)"); ax.legend(fontsize=6.4, loc="upper left")
ax = axs[1]
strata = ["0–0.3", "0.3–0.5", "0.5–0.7", "0.7–1"]
n0 = [52, 12, 37, 89]; m0 = [0.176, 0.832, 0.920, 0.913]; u0 = [0.204, 0.775, 0.840, 0.914]
n1 = [59, 9, 43, 94]; m1 = [0.279, 0.750, 0.922, 0.910]; u1 = [0.285, 0.694, 0.847, 0.909]
nn = [a + b for a, b in zip(n0, n1)]
mm = [(a * x + b * y) / (a + b) for a, b, x, y in zip(n0, n1, m0, m1)]
uu = [(a * x + b * y) / (a + b) for a, b, x, y in zip(n0, n1, u0, u1)]
xi = np.arange(4)
ax.bar(xi - 0.19, uu, 0.38, color=LGREY, label="Uniform map", edgecolor="white")
ax.bar(xi + 0.19, mm, 0.38, color=TEAL, label="Saliency map", edgecolor="white")
for i in range(4):
    ax.text(i, max(mm[i], uu[i]) + 0.03, f"{mm[i]-uu[i]:+.3f}", ha="center", fontsize=6.6, color=NAVY)
ax.set_xticks(xi); ax.set_xticklabels([f"{a}\n(n={b})" for a, b in zip(strata, nn)], fontsize=6.8); ax.set_xlabel("IoU of the detection with the true box")
ax.set_ylabel("Share of heat inside the true box"); ax.set_ylim(0, 1.1); ax.legend(fontsize=6.6, loc="upper left")
ax = axs[2]
cosm = [0.1848, 0.1746, 0.1816, 0.1780]; samp = [0.0783, 0.1039, 0.1238, 0.1406]
ax.plot(K, cosm, color=NAVY, marker="o", lw=2, ms=4.5, label="cosine to the mean\nprototype")
ax.plot(K, samp, color=TEAL, marker="s", ls="--", lw=1.6, ms=4, label="mean similarity to\nsampled prototypes")
ax.set_xscale("log"); ax.set_xticks(K); ax.set_xticklabels(K); ax.minorticks_off(); ax.set_ylim(0.05, 0.21)
ax.set_xlabel("Support examples per class (K)"); ax.set_ylabel("Similarity of kept detections")
ax.legend(fontsize=6.6, loc="lower right")
label(axs[0], "A"); label(axs[1], "B"); label(axs[2], "C")
fig.tight_layout(); fig.savefig(OUT + "fig7.png", dpi=300); plt.close(fig)
print("kappa", np.round(kap, 3), "X5 pooled", [round(m - u, 3) for m, u in zip(mm, uu)], nn)
