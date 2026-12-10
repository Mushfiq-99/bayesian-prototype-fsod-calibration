import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out") + os.sep
os.makedirs(OUT, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9})
W, H = 7.5, 4.6
fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 61.33); ax.axis("off")

NAVY, TEAL, AMBER, GREY, INK = "#14213D", "#1F7A8C", "#B4701B", "#8C96A3", "#1B2A41"
LT = "#E9F3F5"; LA = "#F8EEDD"; LG = "#F1F2F4"


def box(x, y, w, h, title, body=None, fc="white", ec=INK, lw=1.0, tc=INK, fs=8.5, bs=7.6, dashed=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=lw,
                       ls=(0, (4, 2)) if dashed else "-")
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=fs, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h - 4.7, body, ha="center", va="top", fontsize=bs, color=INK, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)


def arrow(x0, y0, x1, y1, c=INK, ls="-", lw=1.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=c, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0))

# region frames
ax.add_patch(FancyBboxPatch((15.5, 14.5), 21.5, 44.5, boxstyle="round,pad=0.3,rounding_size=1.2", fc=LG, ec=GREY, lw=1.0, ls=(0, (4, 2))))
ax.text(26.25, 57.6, "Frozen detector", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#4A5568")
ax.add_patch(FancyBboxPatch((39.5, 14.5), 59.5, 44.5, boxstyle="round,pad=0.3,rounding_size=1.2", fc=LT, ec=TEAL, lw=1.2))
ax.text(69.25, 57.6, "Bayesian prototype head (trained)", ha="center", va="top", fontsize=8.5, fontweight="bold", color=TEAL)

# inputs
box(0.5, 41, 12.5, 12, "Support set", "K boxed\nexamples\nof class c")
box(0.5, 19, 12.5, 12, "Query image", "image to\nsearch for c")

# frozen detector
box(17, 40, 18.5, 13, "ResNet-50 + FPN", "each support crop\n(224 x 224) pooled\nas one region")
box(17, 18, 18.5, 15, "RPN + RoIAlign", "top 250 proposals\nof the query, each\npooled to a\n1024-d feature")
arrow(13.3, 47, 16.7, 47); arrow(13.3, 25, 16.7, 25)

# head: support branch
box(41.5, 41.5, 12, 11.5, "Projection", r"$\phi_s$: 1024 $\rightarrow$ 256" + "\nunit length")
box(56, 41.5, 19.5, 11.5, "Prototype as a cloud", r"mean $\mu_c$" + "\n" + r"spread $\Sigma_c = (\hat{v}_c + \sigma_0^2)/K$")
box(78, 41.5, 19.5, 11.5, "50 sampled prototypes", r"$p^{(m)} = \mu_c + \epsilon^{(m)} \odot \Sigma_c^{1/2}$" + "\nwide at K = 1,\nnarrow at K = 10", bs=7.4)
arrow(35.8, 47, 41.2, 47); arrow(53.8, 47, 55.7, 47); arrow(75.8, 47, 77.7, 47)

# head: query branch
box(41.5, 19.5, 12, 11.5, "Projection", r"$\phi_q$: 1024 $\rightarrow$ 256" + "\nunit length")
box(56, 19.5, 19.5, 11.5, "Score each sample", r"$\sigma(\tau \cos(z_q, p^{(m)}) - b)$" + "\nfor m = 1 ... 50", bs=7.6)
box(78, 19.5, 19.5, 11.5, "Average of 50", r"confidence $\bar{p}$" + "\n" + r"$\approx\sigma(\tau\kappa_c\cos(z_q,\mu_c)-b)$" + "\n" + r"(closed form, no sampling)", fc="white", ec=NAVY, lw=1.4, bs=7.3)
arrow(35.8, 25, 41.2, 25); arrow(53.8, 25, 55.7, 25); arrow(75.8, 25, 77.7, 25)
arrow(87.75, 41.2, 70, 31.3, c=TEAL)
ax.text(81.5, 36.8, "samples", fontsize=7.2, color=TEAL, ha="left")

# box regressor
ax.text(47.5, 16.2, r"box regressor $g([f_q ; \mu_c])$ refines each proposal", fontsize=7.2, color="#4A5568", ha="left")

# outputs
box(78, 2.0, 21, 9.5, "Detections", "score >= 0.5, NMS,\nat most 50 per image", fc=LA, ec=AMBER, tc=AMBER)
arrow(87.75, 19.2, 87.75, 11.9, c=AMBER)

# training + fitting band
box(0.5, 2.0, 37.5, 9.5, "Training loss (head only)", r"$L = L_{cls} + L_{box} + \beta\,\mathrm{Tr}(\Sigma)$" + "\n" + r"$+ \lambda_{cal} L_{cal} + \lambda_{rank} L_{rank}$", fc="white", ec=TEAL, tc=TEAL, bs=7.4)
box(40, 2.0, 35.5, 9.5, "Fitted on held-out data", r"$\sigma_0^2$ and temperatures from base-class" + "\nand pseudo-novel episodes; no novel class", fc="white", ec=GREY, tc="#4A5568", bs=7.3)


fig.savefig(OUT + "fig1.png", dpi=300)
print("ok")
