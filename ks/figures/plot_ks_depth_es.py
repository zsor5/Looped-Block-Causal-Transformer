"""
All early-stopped KS models on one plot: test error vs. computational depth.

  - Looped models (one shared block, 205,520 params): one line each, tested at 1/2/4/6/8 loops
  - Stacked models (separate layers): one point per trained model, at its layer count

Numbers: test one-step relative L2 at the last frame, from the early-stopping logs.

>>> Fill in the 8-layer stacked result below (from log_ks_L8_es.txt, "last position"). <<<

Run:
    python plot_all_es.py            # saves all_models_es.png
"""

import matplotlib.pyplot as plt

STACKED_8 = 5.9530e-03  # 8-layer stacked, last position (log_ks_L8_es.txt)

loops = [1, 2, 4, 6, 8]

# ---- looped models (205,520 params) ----
loopformer = [3.6268e-02, 1.9543e-02, 1.2161e-02, 9.5932e-03, 9.1884e-03]
elastic    = [2.9879e-02, 2.0140e-02, 1.6575e-02, 1.6784e-02, 1.8482e-02]
fixed4     = [4.6624e-01, 2.2579e-01, 7.4512e-03, 1.6147e-01, 2.8995e-01]

# ---- stacked models (separate layers; params grow with depth) ----
stacked = {1: 9.7423e-03, 2: 5.1202e-03, 4: 6.6063e-03}
stacked_params = {1: "205K", 2: "404K", 4: "800K", 8: "1.59M"}
if STACKED_8 is not None:
    stacked[8] = STACKED_8

copy_last_frame = 1.2588e-01     # reference: predict "next frame = current frame"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

fig, ax = plt.subplots(figsize=(9, 5.5))

def line(y, color, label, marker):
    ax.plot(loops, y, color=color, lw=2, marker=marker, ms=8,
            markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=3)

line(loopformer, BLUE, "Looped, LoopFormer loss (205K params)", "o")
line(elastic, ORANGE, "Looped, elastic depth (205K params)", "s")
line(fixed4, AQUA, "Looped, fixed 4 loops (205K params)", "^")

xs = sorted(stacked)
ax.scatter(xs, [stacked[k] for k in xs], marker="D", s=70, color=INK,
           edgecolor="white", linewidth=1.5, zorder=4,
           label="Stacked layers (separate models)")
for k in xs:
    ax.annotate(f"{k} layer{'s' if k > 1 else ''} ({stacked_params[k]})", (k, stacked[k]),
                textcoords="offset points", xytext=(9, -11), fontsize=8.5, color=MUTED)

ax.axhline(copy_last_frame, color=MUTED, lw=1, ls=":", zorder=1)
ax.text(8.2, copy_last_frame, "copy last frame", va="center", fontsize=8.5, color=MUTED)

ax.set_yscale("log")
ax.set_xticks(loops)
ax.set_xlim(0.6, 9.4)
ax.set_xlabel("loops (looped models) / layers (stacked models)", color=INK)
ax.set_ylabel("test one-step relative L2, last frame (log scale)", color=INK)
ax.set_title("KS: error vs. computational depth (early stopping)", color=INK, loc="left")
ax.grid(True, which="major", color=GRID, lw=0.8)
ax.grid(True, which="minor", color=GRID, lw=0.4, alpha=0.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(MUTED)
ax.tick_params(colors=MUTED)
ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)

fig.tight_layout()
fig.savefig("all_models_es.png", dpi=150, bbox_inches="tight")
print("saved all_models_es.png")
plt.show()