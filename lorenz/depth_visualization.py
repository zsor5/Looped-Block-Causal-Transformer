import re
import matplotlib.pyplot as plt

depths = [1, 2, 4, 8]
err_all, err_last, val_curves = [], [], {}

num = r"([0-9.]+e[+-][0-9]+)"
for L in depths:
    prefix = "log_xyz_L"        # "log_L" for the x-only sweep
    with open(f"{prefix}{L}.txt") as f:
        text = f.read()
    err_all.append(float(re.search(r"\(all positions\):\s+" + num, text).group(1)))
    err_last.append(float(re.search(r"\(last position\):\s+" + num, text).group(1)))
    val_curves[L] = [float(v) for v in re.findall(r"val\s+" + num, text)]

print("layers | rel L2 (all positions) | rel L2 (last position) | final val MSE")
for L, a, b in zip(depths, err_all, err_last):
    print(f"{L:6d} | {a:22.4e} | {b:22.4e} | {val_curves[L][-1]:.4e}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# ---- left: error vs depth ----
ax1.plot(depths, err_last, "o-", label="last position (full history)")
ax1.plot(depths, err_all, "s--", label="all positions")
ax1.set_xscale("log", base=2)
ax1.set_xticks(depths)
ax1.set_xticklabels([str(d) for d in depths])
ax1.set_xlabel("number of layers")
ax1.set_ylabel("test one-step relative L2")
ax1.set_title("Test error vs. depth")
ax1.legend()
ax1.grid(alpha=0.3)

# ---- right: val loss over training, one line per depth ----
for L in depths:
    ax2.plot(range(1, len(val_curves[L]) + 1), val_curves[L], label=f"{L} layer{'s' if L > 1 else ''}")
ax2.set_yscale("log")
ax2.set_xlabel("epoch")
ax2.set_ylabel("validation MSE (normalized)")
ax2.set_title("Validation loss during training")
ax2.legend()
ax2.grid(alpha=0.3)

fig.suptitle("Depth sweep: full (x, y, z) input, predict (x, y, z), dt = 0.22")
fig.tight_layout()
fig.savefig("depth_sweep_xyz.png", dpi=150)
plt.show()