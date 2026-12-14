"""
Looped KS model trained with the LoopFormer objective (Jeddi et al., ICLR 2026),
adapted from language modeling to KS next-frame prediction.

    L = L_L + lambda1 * L_S + lambda2 * L_cons,      lambda1 = lambda2 = 0.1

Every batch runs the full depth L = n_loops and samples a shortcut depth S in [1, L-1]:
    L_L    = MSE(f_L, y)                 longest trajectory vs. the true next frame
    L_S    = MSE(f_S, y)                 shortcut trajectory vs. the true next frame
    L_cons = MSE(f_S, stopgrad(f_L))     shortcut pulled toward the longest trajectory

f_l = predicted next frame after l loops (the shared final norm + decoder are applied
after each pass; no extra parameters). In the paper L_L / L_S are next-token losses and
L_cons aligns per-token logits; here the outputs are predicted frames, so all three use MSE.

Not included: LoopFormer's time / step-size conditioning of each loop. Without it, the
shortcut trajectory is the first S loops of the full trajectory.

Same data, model and evaluation as ks_looped_elastic.py.

Run:
    python ks_loopformer.py            # L = 8 loops
    python ks_loopformer.py 8          # same, explicit
"""
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# =============================================================================
# 0. Config
# =============================================================================
class Config:
    # ---- KS system ----
    L_domain = 32 * np.pi    # domain length (~100); larger = more chaotic
    N = 128                  # heights recorded per frame (grid points)
    h = 0.25                 # internal solver step (ETDRK4)
    save_every = 2           # one frame every save_every solver steps -> data dt = 0.5
    burn_in = 1000           # frames discarded at the start

    n_train = 20000          # frames per trajectory
    n_val = 4000
    n_test = 4000
    # ---- loops ----
    n_loops = 8                      # L: full depth used every batch
    eval_loops = [1, 2, 4, 6, 8]     # loop counts to test after training

    # ---- LoopFormer loss: L = L_L + lambda1 * L_S + lambda2 * L_cons (paper: 0.1, 0.1) ----
    lambda1 = 0.1
    lambda2 = 0.1

    # ---- tokens ----
    patch_size = 16          # heights per patch -> 128 / 16 = 8 tokens per frame
    seq_len = 16             # frames per window -> 16 * 8 = 128 tokens per window

    # ---- model ----
    d_model = 128
    n_heads = 4

    # ---- training ----
    batch_size = 64
    lr = 3e-4
    max_epochs = 200     # safety cap
    patience = 5         # stop after 5 epochs with no new best val loss
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 0


# =============================================================================
# 1. Data: KS solver (ETDRK4, Kassam & Trefethen 2005)
# =============================================================================
def generate_ks(n_frames, L_domain, N, h, save_every, burn_in):
    """Return an array of shape (n_frames, N): one KS field per row."""
    x = L_domain * np.arange(N) / N

    # random smooth initial condition: a few low Fourier modes
    u = np.zeros(N)
    for m in range(1, 6):
        u += 0.1 * np.random.randn() * np.cos(2 * np.pi * m * x / L_domain + 2 * np.pi * np.random.rand())

    # Real FFTs (rfft/irfft) keep the field exactly real. With complex FFTs, roundoff
    # builds an imaginary part that grows until the run blows up (around t ~ 300).
    v = np.fft.rfft(u)

    # wavenumbers and linear operator (u_xx + u_xxxx -> k^2 - k^4 in Fourier space)
    k = 2 * np.pi / L_domain * np.fft.rfftfreq(N, d=1.0 / N)
    k[-1] = 0.0                                      # zero the Nyquist mode
    Lin = k ** 2 - k ** 4
    E = np.exp(h * Lin)
    E2 = np.exp(h * Lin / 2)

    # ETDRK4 coefficients via contour integral (stable for small Lin)
    M = 16
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = h * Lin[:, None] + r[None, :]
    Q = h * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
    f1 = h * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, axis=1))
    f2 = h * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3, axis=1))
    f3 = h * np.real(np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, axis=1))

    g = -0.5j * k                                    # nonlinear term: -u u_x = -(1/2) (u^2)_x

    def nonlin(vv):
        return g * np.fft.rfft(np.fft.irfft(vv, n=N) ** 2)

    total = n_frames + burn_in
    frames = np.empty((total, N))
    for i in range(total):
        for _ in range(save_every):
            Nv = nonlin(v)
            a = E2 * v + Q * Nv
            Na = nonlin(a)
            b = E2 * v + Q * Na
            Nb = nonlin(b)
            c = E2 * a + Q * (2 * Nb - Nv)
            Nc = nonlin(c)
            v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
        frames[i] = np.fft.irfft(v, n=N)

    return frames[burn_in:]


def normalize(train, *others):
    """One mean and one std for the whole field (KS looks the same at every x)."""
    mean, std = train.mean(), train.std()
    return ((train - mean) / std, *[(o - mean) / std for o in others]), mean, std


class FrameWindows(torch.utils.data.Dataset):
    """input = frames[i : i+T], target = frames[i+1 : i+T+1]; each is (T, N)."""

    def __init__(self, frames, seq_len):
        self.frames = torch.tensor(frames, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.frames) - self.seq_len

    def __getitem__(self, i):
        x = self.frames[i : i + self.seq_len]
        y = self.frames[i + 1 : i + self.seq_len + 1]
        return x, y


def plot_data(frames, cfg, data_dt, fname="ks_data.png", n_show=400):
    """Space-time image of the first n_show frames, to check the data looks right."""
    fig, ax = plt.subplots(figsize=(10, 3.5))
    im = ax.imshow(frames[:n_show].T, aspect="auto", origin="lower", cmap="RdBu_r",
                   extent=[0, n_show * data_dt, 0, cfg.L_domain])
    ax.set_xlabel("time")
    ax.set_ylabel("x")
    ax.set_title(f"KS training data (L = {cfg.L_domain:.1f}, N = {cfg.N}, dt = {data_dt})")
    fig.colorbar(im, ax=ax, label="u")
    fig.tight_layout()
    fig.savefig(fname, dpi=130)
    plt.close(fig)


# =============================================================================
# 2. Block-causal mask
# =============================================================================
def block_causal_mask(n_frames, patches_per_frame, device=None):
    """(T*P, T*P) boolean mask. True = allowed to attend.
    Token i may attend to token j if j's frame is the same as or earlier than i's frame."""
    frame_of = torch.arange(n_frames * patches_per_frame, device=device) // patches_per_frame
    return frame_of[None, :] <= frame_of[:, None]      # row = query token, column = key token


# =============================================================================
# 3. Model pieces (same as the Lorenz model, attention now takes a mask)
# =============================================================================
class BlockCausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = D // self.n_heads

        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)

    def forward(self, x, mask):                          # x: (B, S, D), S = T * P tokens
        B, S, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)   # block-causal instead of is_causal

        y = y.transpose(1, 2).contiguous().view(B, S, D)
        return self.proj(y)


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D = cfg.d_model
        self.net = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        # (later BCAT upgrade: replace with SwiGLU)

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Pre-norm Transformer block:
        x = x + attn(norm1(x), mask)
        x = x + ff(norm2(x))
    """

    def __init__(self, cfg):
        super().__init__()
        D = cfg.d_model
        self.norm1 = nn.RMSNorm(D)
        self.attn = BlockCausalSelfAttention(cfg)
        self.norm2 = nn.RMSNorm(D)
        self.ff = FeedForward(cfg)

    def forward(self, x, mask):
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.ff(self.norm2(x))
        return x


# =============================================================================
# 4. Full model: patch encoder -> one shared block, looped -> patch decoder
# =============================================================================
class KSPatchTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D = cfg.d_model
        assert cfg.N % cfg.patch_size == 0, "patch_size must divide N"
        self.patch_size = cfg.patch_size
        self.P = cfg.N // cfg.patch_size                 # patches (tokens) per frame

        self.encoder = nn.Linear(cfg.patch_size, D)      # one patch -> one token
        self.time_emb = nn.Embedding(cfg.seq_len, D)     # which frame (time)
        self.space_emb = nn.Embedding(self.P, D)         # which patch (space)
        self.block = Block(cfg)                          # ONE block, reused every loop
        self.n_loops = cfg.n_loops                       # default loops (training value)
        self.final_norm = nn.RMSNorm(D)
        self.decoder = nn.Linear(D, cfg.patch_size)      # one token -> one patch of the next frame

    def decode(self, x, B, T):
        """Hidden tokens (B, T*P, D) -> predicted next frames (B, T, N). Shared by every loop."""
        x = self.decoder(self.final_norm(x))             # (B, T*P, patch_size)
        return x.reshape(B, T, self.P * self.patch_size)

    def forward(self, x, n_loops=None, return_all=False):   # x: (B, T, N)
        """return_all=False: prediction after n_loops, shape (B, T, N).
        return_all=True: list of predictions after loops 1..n_loops."""
        if n_loops is None:
            n_loops = self.n_loops
        B, T, N = x.shape
        P, ps = self.P, self.patch_size

        # ---- encoder: split each frame into patches, embed each patch ----
        x = x.view(B, T, P, ps)                          # (B, T, P, patch_size)
        x = self.encoder(x)                              # (B, T, P, D)

        # ---- positions: time (which frame) + space (which patch) ----
        t_pos = self.time_emb(torch.arange(T, device=x.device))    # (T, D)
        s_pos = self.space_emb(torch.arange(P, device=x.device))   # (P, D)
        x = x + t_pos[:, None, :] + s_pos[None, :, :]               # (B, T, P, D)

        # ---- one token sequence: frame 0's patches, then frame 1's, ... ----
        x = x.reshape(B, T * P, -1)                      # (B, T*P, D)
        mask = block_causal_mask(T, P, device=x.device)  # (T*P, T*P)

        preds = []
        for _ in range(n_loops):                         # same weights every pass
            x = self.block(x, mask)
            if return_all:
                preds.append(self.decode(x, B, T))       # f_l(x): prediction after this loop

        if return_all:
            return preds
        return self.decode(x, B, T)                      # (B, T, N)


# =============================================================================
# 5. LoopFormer loss
# =============================================================================
def loopformer_loss(preds, y, cfg):
    """LoopFormer-style. preds = [f_1, ..., f_L] from ONE run at full depth L.
    A shortcut depth S is sampled uniformly from 1..L-1 each batch.
    Returns (total, parts) with parts = (L_full, L_short, L_cons)."""
    L = len(preds)
    full = preds[-1]
    S = random.randint(1, L - 1)
    short = preds[S - 1]
    l_full = F.mse_loss(full, y)                      # longest trajectory vs truth
    l_short = F.mse_loss(short, y)                    # shortcut trajectory vs truth
    l_cons = F.mse_loss(short, full.detach())         # shortcut pulled toward the full result (stop-grad)
    total = l_full + cfg.lambda1 * l_short + cfg.lambda2 * l_cons
    return total, (l_full, l_short, l_cons)


# =============================================================================
# 6. Training
# =============================================================================
def train(model, train_loader, val_loader, cfg):
    """Trains with the LoopFormer objective. Returns lists of per-epoch train/val losses."""
    import copy
    best_val, best_state, best_epoch, bad_epochs = float("inf"), None, 0, 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    train_hist, val_hist = [], []

    for epoch in range(cfg.max_epochs):
        t0 = time.time()

        model.train()
        total, count = 0.0, 0
        part_sums = None
        for x, y in train_loader:
            x, y = x.to(cfg.device), y.to(cfg.device)
            preds = model(x, cfg.n_loops, return_all=True)        # [f_1, ..., f_L], full depth
            loss, parts = loopformer_loss(preds, y, cfg)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * x.shape[0]
            vals = [p.item() * x.shape[0] for p in parts]
            part_sums = vals if part_sums is None else [a + b for a, b in zip(part_sums, vals)]
            count += x.shape[0]
        train_loss = total / count
        names = ("L_L", "L_S", "L_cons")
        parts_str = ", ".join(f"{nm} {v / count:.3e}" for nm, v in zip(names, part_sums))

        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(cfg.device), y.to(cfg.device)
                total += F.mse_loss(model(x), y).item() * x.shape[0]
                count += x.shape[0]
        val_loss = total / count

        train_hist.append(train_loss)
        val_hist.append(val_loss)
        print(f"epoch {epoch + 1:3d}/{cfg.max_epochs} | train {train_loss:.3e} ({parts_str}) | "
              f"val {val_loss:.3e} | {time.time() - t0:.1f}s")
        if val_loss < best_val:
            best_val, best_epoch, bad_epochs = val_loss, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())     # snapshot of the best weights
        else:
            bad_epochs += 1
        if bad_epochs >= cfg.patience:
            print(f"early stop at epoch {epoch + 1}; best epoch {best_epoch} (val {best_val:.3e})")
            break

    model.load_state_dict(best_state)                          # return the best network

    return train_hist, val_hist


# =============================================================================
# 7. Evaluation
# =============================================================================
def relative_l2(pred, true, eps=1e-8):
    """||pred - true|| / (||true|| + eps) over the last dimension (the N heights)."""
    err = torch.linalg.vector_norm(pred - true, dim=-1)
    size = torch.linalg.vector_norm(true, dim=-1)
    return err / (size + eps)


@torch.no_grad()
def evaluate_one_step(model, test_loader, mean, std, cfg, n_loops=None):
    """One-step relative L2 over the whole field, in physical units.
    Returns (average over all frames in the window, average at the last frame)."""
    model.eval()
    total_all, count_all, total_last, count_last = 0.0, 0, 0.0, 0
    for x, y in test_loader:
        x, y = x.to(cfg.device), y.to(cfg.device)
        pred = model(x, n_loops) * std + mean
        true = y * std + mean
        err = relative_l2(pred, true)                    # (B, T): one value per frame
        total_all += err.sum().item()
        count_all += err.numel()
        total_last += err[:, -1].sum().item()            # full-history predictions only
        count_last += err.shape[0]
    return total_all / count_all, total_last / count_last


def copy_last_frame_error(test_frames, seq_len):
    """Reference: error of predicting 'next frame = current frame' (no learning)."""
    f = torch.tensor(test_frames, dtype=torch.float32)
    return relative_l2(f[seq_len:-1], f[seq_len + 1:]).mean().item()


# =============================================================================
# 8. Main
# =============================================================================
@torch.no_grad()
def time_per_batch(model, x, n_loops, reps=5):
    """Average seconds for one forward pass on batch x at a given loop count."""
    model.eval()
    model(x, n_loops)                                    # warm-up
    t0 = time.perf_counter()
    for _ in range(reps):
        model(x, n_loops)
    return (time.perf_counter() - t0) / reps


if __name__ == "__main__":
    cfg = Config()
    if len(sys.argv) > 1:
        cfg.n_loops = int(sys.argv[1])
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    data_dt = cfg.h * cfg.save_every
    P = cfg.N // cfg.patch_size
    tag = f"ks_loopformer_es_p{cfg.patch_size}_n{cfg.n_loops}"
    print(f"run: {tag}, L_domain = {cfg.L_domain:.2f}, N = {cfg.N}, data dt = {data_dt}")
    print(f"patch size {cfg.patch_size} -> {P} tokens per frame, "
          f"{cfg.seq_len} frames -> {cfg.seq_len * P} tokens per window")
    print(f"loss: LoopFormer, L = L_L + {cfg.lambda1} * L_S + {cfg.lambda2} * L_cons, "
          f"full depth {cfg.n_loops}, shortcut S in [1, {cfg.n_loops - 1}]")

    # ---- data (same seed and calls as ks_patch.py -> same trajectories) ----
    t0 = time.time()
    gen = dict(L_domain=cfg.L_domain, N=cfg.N, h=cfg.h, save_every=cfg.save_every, burn_in=cfg.burn_in)
    train_f = generate_ks(cfg.n_train, **gen)
    val_f = generate_ks(cfg.n_val, **gen)
    test_f = generate_ks(cfg.n_test, **gen)
    print(f"data generated in {time.time() - t0:.1f}s, train shape {train_f.shape}")
    plot_data(train_f, cfg, data_dt)

    (train_n, val_n, test_n), mean, std = normalize(train_f, val_f, test_f)
    train_loader = torch.utils.data.DataLoader(
        FrameWindows(train_n, cfg.seq_len), batch_size=cfg.batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(
        FrameWindows(val_n, cfg.seq_len), batch_size=cfg.batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(
        FrameWindows(test_n, cfg.seq_len), batch_size=cfg.batch_size, shuffle=False)

    # ---- model ----
    model = KSPatchTransformer(cfg).to(cfg.device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ---- train ----
    t_start = time.time()
    train_hist, val_hist = train(model, train_loader, val_loader, cfg)
    print(f"training time: {time.time() - t_start:.1f}s")
    torch.save(model.state_dict(), f"{tag}.pt")

    # ---- evaluate the same trained model at every loop count ----
    x_bench = next(iter(test_loader))[0].to(cfg.device)
    print(f"reference, copy last frame: {copy_last_frame_error(test_f, cfg.seq_len):.4e}")
    print(f"\ntrained with the LoopFormer loss (L = {cfg.n_loops} loops); tested at:")
    print("loops | rel L2 (all positions) | rel L2 (last position) | ms per batch")
    for n in cfg.eval_loops:
        err_all, err_last = evaluate_one_step(model, test_loader, mean, std, cfg, n)
        ms = time_per_batch(model, x_bench, n) * 1000
        print(f"{n:5d} | {err_all:22.4e} | {err_last:22.4e} | {ms:12.1f}")