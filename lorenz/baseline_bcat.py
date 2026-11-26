
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.integrate import solve_ivp

# =============================================================================
# 0. Config
# =============================================================================
class Config:
    seq_len = 32        # how many past steps the model sees
    d_model = 128       # embedding size
    n_heads = 4         # attention heads (d_model must be divisible by this)
    n_layers = 4        # number of Transformer blocks
    dropout = 0.0
    batch_size = 64
    lr = 3e-4
    epochs = 20
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # for harder runs
    sample_every = 22    # same coarse time step as before (dt = 0.22)
    observe = "xyz"      # full state this time
    n_in = 3 if observe == "xyz" else 1    # what the model SEES

    dt = 0.01
    n_train = 20000
    n_val = 5000
    n_test = 5000
    rollout_steps = 500
    seed = 0


# =============================================================================
# 1. Data
# =============================================================================
def generate_lorenz(n_steps, dt=0.01, sigma=10.0, rho=28.0, beta=8/3, x0=None):
    """Return an array of shape (n_steps, 3) with a Lorenz trajectory."""
    """ dx/dt = σ(y − x), dy/dt = x(ρ − z) − y, dz/dt = xy − βz"""
    
    def f(t, state):
        x, y, z = state
        dx_dt = sigma * (y - x)
        dy_dt = x * (rho - z) - y
        dz_dt = (x * y) - (beta * z)
        return [dx_dt, dy_dt, dz_dt]

    if x0 is None:
        x0 = [np.random.randn() for _ in range(3)]

    total_steps = n_steps + 1000
    t_eval = np.arange(total_steps) * dt
    sol = solve_ivp(f, (0, t_eval[-1]), x0, t_eval=t_eval, rtol=1e-9, atol=1e-9)
    traj = sol.y.T[1000:]

    return traj


def normalize(train, *others):
    """Normalize each coordinate using the TRAINING mean and std only."""
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    train = (train - mean) / std
    others = [(o - mean) / std for o in others]
    return (train, *others), mean, std

class LorenzWindows(torch.utils.data.Dataset):
    """Cuts a trajectory into (input, target) windows.

    input  = traj[i : i + seq_len]          shape (T, 3)
    target = traj[i + 1 : i + seq_len + 1]  shape (T, 3)  (shifted by one step)
    """

    def __init__(self, traj, seq_len, n_in):
        self.traj = torch.tensor(traj, dtype=torch.float32)
        self.seq_len = seq_len
        self.n_in = n_in
    
    def __len__(self):
        return len(self.traj) - self.seq_len

    def __getitem__(self, i):
        x = self.traj[i : i + self.seq_len, :self.n_in]    # (T, n_in): x only, or full state
        y = self.traj[i + 1 : i + self.seq_len + 1]        # (T, 3): always the full next state
        return x, y
        


# =============================================================================
# 2. Model
# =============================================================================
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = D // self.n_heads

        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)    # 128 in, 128 out
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)

    def forward(self, x):          
        B, T, D = x.shape          
        q, k, v = self.qkv(x).chunk(3, dim = -1)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, D)

        return self.proj(y)


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D = cfg.d_model
        self.net = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        # (later BCAT upgrade: replace with SwiGLU)

    def forward(self, x):                      # x: (B, T, D)
        return self.net(x)

class Block(nn.Module):
    """One Transformer block (pre-norm):
        x = x + attn(norm1(x))
        x = x + ff(norm2(x))
    """

    def __init__(self, cfg):
        super().__init__()

        D = cfg.d_model

        self.norm1 = nn.RMSNorm(D)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = nn.RMSNorm(D)
        self.ff = FeedForward(cfg)
       
        # (start with nn.LayerNorm; later BCAT upgrade: RMSNorm)

    def forward(self, x):                      # x: (B, T, D)
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x    

class LorenzTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        D = cfg.d_model
        seq_len = cfg.seq_len
        n_layers = cfg.n_layers
        self.emb = nn.Linear(cfg.n_in, D)
        self.pos_emb = nn.Embedding(seq_len, D)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(n_layers)])

        self.final_norm = nn.RMSNorm(D)
        self.output_head = nn.Linear(D, 3)    # predict full state (x, y, z) at next step

    def forward(self, x):                      # x: (B, T, 3)
        x = self.emb(x)
        T = x.shape[1]
        pos = torch.arange(T, device=x.device)
        x = x + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        x = self.output_head(x)
        return x
        # return shape: (B, T, 3), the predicted NEXT state at every position


# =============================================================================
# 3. Training
# =============================================================================
def train(model, train_loader, val_loader, cfg):
    """Train with MSE (teacher forcing). Returns lists of per-epoch train/val losses."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    train_hist, val_hist = [], []

    for epoch in range(cfg.epochs):
        t0 = time.time()

        # ---- training pass ----
        model.train()
        total, count = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(cfg.device), y.to(cfg.device)
            pred = model(x)                                # (B, T, 3)
            loss = F.mse_loss(pred, y)

            optimizer.zero_grad()                          # clear old gradients
            loss.backward()                                # compute new gradients
            optimizer.step()                               # update weights

            total += loss.item() * x.shape[0]
            count += x.shape[0]
        train_loss = total / count

        # ---- validation pass ----
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(cfg.device), y.to(cfg.device)
                loss = F.mse_loss(model(x), y)
                total += loss.item() * x.shape[0]
                count += x.shape[0]
        val_loss = total / count

        train_hist.append(train_loss)
        val_hist.append(val_loss)
        print(f"epoch {epoch + 1:3d}/{cfg.epochs} | train {train_loss:.3e} | "
              f"val {val_loss:.3e} | {time.time() - t0:.1f}s")

    return train_hist, val_hist


# =============================================================================
# 4. Evaluation: one-step relative L2 + autoregressive rollout
# =============================================================================
def relative_l2(pred, true, eps=1e-8):
    """Per-timestep relative L2 error, BCAT-style: ||pred - true|| / (||true|| + eps).
    pred, true: tensors of shape (..., 3). Returns shape (...): one value per timestep."""
    err = torch.linalg.vector_norm(pred - true, dim=-1)
    size = torch.linalg.vector_norm(true, dim=-1)
    return err / (size + eps)



@torch.no_grad()
def evaluate_one_step(model, test_loader, mean, std, cfg):
    """One-step relative L2 on the test set, in physical units.
    Returns (average over all positions, average at the last position only)."""
    model.eval()
    mean_t = torch.tensor(mean, dtype=torch.float32, device=cfg.device)
    std_t = torch.tensor(std, dtype=torch.float32, device=cfg.device)

    total_all, count_all, total_last, count_last = 0.0, 0, 0.0, 0
    for x, y in test_loader:
        x, y = x.to(cfg.device), y.to(cfg.device)
        pred_phys = model(x) * std_t + mean_t
        y_phys = y * std_t + mean_t
        err = relative_l2(pred_phys, y_phys)              # (B, T)
        total_all += err.sum().item()
        count_all += err.numel()
        total_last += err[:, -1].sum().item()             # full-history predictions only
        count_last += err.shape[0]
    return total_all / count_all, total_last / count_last


@torch.no_grad()
def rollout(model, context, n_steps, seq_len):
    """context: (T0, 3) true starting states (normalized tensor).
    Returns (n_steps, 3) predictions, made by feeding the model its own outputs."""
    model.eval()
    seq = context.clone()                                  # running sequence
    preds = []
    for _ in range(n_steps):
        window = seq[-seq_len:].unsqueeze(0)               # (1, T, 3)
        next_state = model(window)[0, -1]                  # prediction at LAST position, (3,)
        preds.append(next_state)
        seq = torch.cat([seq, next_state.unsqueeze(0)], dim=0)
    return torch.stack(preds)                              # (n_steps, 3)


# =============================================================================
# 5. Main
# =============================================================================
if __name__ == "__main__":
    cfg = Config()

    import sys
    if len(sys.argv) > 1:
        cfg.n_layers = int(sys.argv[1])

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # ---- data: separate trajectories from different random starts ----
    data_dt = cfg.dt * cfg.sample_every
    train_traj = generate_lorenz(cfg.n_train, dt=data_dt)
    val_traj = generate_lorenz(cfg.n_val, dt=data_dt)
    test_traj = generate_lorenz(cfg.n_test, dt=data_dt)

    tag = f"{cfg.observe}_every{cfg.sample_every}_L{cfg.n_layers}"
    print(f"run: {tag}, data dt = {data_dt}")

    (train_n, val_n, test_n), mean, std = normalize(train_traj, val_traj, test_traj)

    train_loader = torch.utils.data.DataLoader(
        LorenzWindows(train_n, cfg.seq_len, cfg.n_in), batch_size=cfg.batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(
        LorenzWindows(val_n, cfg.seq_len, cfg.n_in), batch_size=cfg.batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(
        LorenzWindows(test_n, cfg.seq_len, cfg.n_in), batch_size=cfg.batch_size, shuffle=False)

    # ---- model ----
    model = LorenzTransformer(cfg).to(cfg.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}")

    # ---- train ----
    t_start = time.time()
    train_hist, val_hist = train(model, train_loader, val_loader, cfg)
    print(f"training time: {time.time() - t_start:.1f}s")
    torch.save(model.state_dict(), f"lorenz_baseline_{tag}.pt")

    # ---- one-step evaluation (main metric for now) ----

    err_all, err_last = evaluate_one_step(model, test_loader, mean, std, cfg)
    print(f"test one-step relative L2 (all positions):  {err_all:.4e}")
    print(f"test one-step relative L2 (last position): {err_last:.4e}")
