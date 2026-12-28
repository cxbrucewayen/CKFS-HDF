"""PyTorch field-grouped neural and soft-tree selectors: LassoNet, STG, SAND, Skinny Trees, GradEnFS."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ckfs_hdf.baselines.common import prefilter_nonconstant_channels
from ckfs_hdf.data.encoding import EncodedFold


def _prepare_tensors(encoded: EncodedFold, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    torch.manual_seed(seed)
    x_nc, owner_nc = prefilter_nonconstant_channels(encoded)
    unique_fields, compact_g = np.unique(owner_nc, return_inverse=True)
    x_t = torch.tensor(x_nc, dtype=torch.float32)
    y_t = torch.tensor(encoded.y, dtype=torch.long)
    g_t = torch.tensor(compact_g, dtype=torch.long)
    return x_t, y_t, g_t, unique_fields


def _class_risks(y: torch.Tensor) -> torch.Tensor:
    counts = torch.bincount(y, minlength=3).to(torch.float32)
    return float(len(y)) / (3.0 * counts)


def _mini_batches(n: int, batch_size: int) -> tuple[torch.Tensor, ...]:
    return torch.randperm(n).split(batch_size)


def _reduce_by_group(values: torch.Tensor, group_ids: torch.Tensor, mode: str = "sum") -> torch.Tensor:
    n_groups = int(group_ids.max().item()) + 1
    out = values.new_zeros(n_groups)
    out.index_add_(0, group_ids, values)
    if mode == "mean":
        out = out / torch.bincount(group_ids, minlength=n_groups).to(values.dtype)
    return out


def _hierarchical_prox(v: torch.Tensor, u: torch.Tensor, lam: float, m_hier: float = 10.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact group-LassoNet hierarchical proximal operator."""
    onedim = v.ndim == 1
    if onedim:
        v = v.unsqueeze(-1)
        u = u.unsqueeze(-1)
    u_sorted = torch.sort(u.abs(), dim=0, descending=True).values
    k_dim, batch = u.shape
    s_grid = torch.arange(k_dim + 1.0, device=v.device, dtype=v.dtype).view(-1, 1)
    zeros = torch.zeros((1, batch), device=u.device, dtype=u.dtype)
    a_s = lam - m_hier * torch.cat([zeros, torch.cumsum(u_sorted, dim=0)], dim=0)
    norm_v = torch.norm(v, p=2, dim=0)
    nonzero = norm_v > 0
    safe_norm = torch.where(nonzero, norm_v, torch.ones_like(norm_v))
    scale_x = F.relu(1.0 - a_s / safe_norm) / (1.0 + s_grid * (m_hier**2))
    scale_x = torch.where(nonzero, scale_x, torch.zeros_like(scale_x))
    w_grid = m_hier * scale_x * norm_v
    lower = torch.cat([u_sorted, zeros], dim=0)
    idx = torch.sum(lower > w_grid, dim=0).unsqueeze(0)
    x_star = torch.gather(scale_x, 0, idx).view(1, batch)
    w_star = torch.gather(w_grid, 0, idx).view(1, batch)
    beta_star = x_star * v
    sign_u = torch.where(u >= 0, torch.ones_like(u), -torch.ones_like(u))
    theta_star = sign_u * torch.minimum(u.abs(), w_star)
    if onedim:
        return beta_star.squeeze(-1), theta_star.squeeze(-1)
    return beta_star, theta_star


class _GroupedLassoNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.skip = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.fc2(F.relu(self.fc1(x)))


def select_lassonet(
    encoded: EncodedFold,
    *,
    budget_k: int = 32,
    m_hier: float = 10.0,
    max_levels: int = 180,
    dense_epochs: int = 160,
    path_epochs: int = 12,
    seed: int = 42,
) -> np.ndarray:
    """Field-grouped LassoNet path ranking surviving groups first, then latest removal step."""
    x, y, g, unique_fields = _prepare_tensors(encoded, seed=seed)
    n_groups = len(unique_fields)
    groups = [torch.where(g == i)[0].tolist() for i in range(n_groups)]
    by_width = [
        torch.tensor([grp for grp in groups if len(grp) == w], dtype=torch.long)
        for w in sorted(set(map(len, groups)))
    ]

    model = _GroupedLassoNet(x.size(1), 64, 3)
    weights = _class_risks(y)

    @torch.no_grad()
    def apply_prox(penalty: float) -> None:
        for idx in by_width:
            v_pack = model.skip.weight[:, idx].transpose(1, 2).flatten(0, 1)
            u_pack = model.fc1.weight[:, idx].transpose(1, 2).flatten(0, 1)
            a_new, b_new = _hierarchical_prox(v_pack, u_pack, lam=penalty, m_hier=m_hier)
            model.skip.weight[:, idx] = a_new.view(model.skip.weight.size(0), idx.size(1), -1).transpose(1, 2)
            model.fc1.weight[:, idx] = b_new.view(model.fc1.weight.size(0), idx.size(1), -1).transpose(1, 2)

    def run_steps(opt: torch.optim.Optimizer, epochs: int, lam: float = 0.0) -> None:
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y, weight=weights).backward()
            opt.step()
            if lam > 0.0:
                apply_prox(opt.param_groups[0]["lr"] * lam)

    def group_norms() -> torch.Tensor:
        return _reduce_by_group(model.skip.weight.detach().square().sum(dim=0), g, "sum").sqrt()

    run_steps(torch.optim.Adam(model.parameters(), lr=0.003), dense_epochs)
    sgd = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    prev = group_norms()
    exits = torch.full((n_groups,), max_levels, dtype=torch.long)
    strength = prev.clone()

    for level in range(max_levels):
        run_steps(sgd, path_epochs, lam=0.002 * (1.08**level))
        now = group_norms()
        newly_zero = (now == 0) & (exits == max_levels)
        strength[newly_zero] = prev[newly_zero]
        exits[newly_zero] = level
        if not bool((now > 0).any()):
            break
        prev = now

    strength[exits == max_levels] = prev[exits == max_levels]
    order = sorted(range(n_groups), key=lambda f: (-int(exits[f]), -float(strength[f]), int(unique_fields[f])))
    return unique_fields[order[:budget_k]].astype(int)


def select_stg(
    encoded: EncodedFold,
    *,
    budget_k: int = 32,
    epochs: int = 180,
    sigma: float = 0.5,
    lam: float = 0.5,
    seed: int = 42,
) -> np.ndarray:
    """Field-level Stochastic Gates (STG) broadcasting one Gaussian gate per original field."""
    x, y, g, unique_fields = _prepare_tensors(encoded, seed=seed)
    n_groups = len(unique_fields)
    net = nn.Sequential(nn.Linear(x.size(1), 64), nn.ReLU(), nn.Linear(64, 3))
    mu = nn.Parameter(0.01 * torch.randn(n_groups))
    weights = _class_risks(y)
    opt = torch.optim.Adam([*net.parameters(), mu], lr=0.005)

    for _ in range(epochs):
        for batch in _mini_batches(len(x), 64):
            opt.zero_grad(set_to_none=True)
            z_gate = torch.clamp(mu + sigma * torch.randn_like(mu) + 0.5, 0.0, 1.0)
            logits = net(x[batch] * z_gate[g])
            reg = 0.5 * (1.0 + torch.erf((mu + 0.5) / (sigma * math.sqrt(2.0)))).mean()
            (F.cross_entropy(logits, y[batch], weight=weights) + lam * reg).backward()
            opt.step()

    order = torch.argsort(mu.detach(), descending=True, stable=True).tolist()
    return unique_fields[order[:budget_k]].astype(int)


def _sand_project(gains: torch.Tensor, target_k: int) -> torch.Tensor:
    raw = gains.clone().abs()
    clipped = raw - F.relu(raw - 1.0)
    return clipped * (math.sqrt(float(target_k)) / clipped.norm().clamp_min(1e-12))


def select_sand(
    encoded: EncodedFold,
    *,
    budget_k: int = 32,
    epochs: int = 200,
    seed: int = 42,
) -> np.ndarray:
    """Field-level SAND with shared per-field gains and additive noise distortion."""
    x, y, g, unique_fields = _prepare_tensors(encoded, seed=seed)
    n_groups = len(unique_fields)
    weights = _class_risks(y)
    schedules = (16, budget_k) if budget_k == 32 and n_groups >= 32 else (min(budget_k, n_groups),)
    final_gains = torch.zeros(n_groups)

    for k_run in schedules:
        net = nn.Sequential(nn.Linear(x.size(1), 64), nn.ReLU(), nn.Linear(64, 3))
        a = nn.Parameter(x.new_full((n_groups,), math.sqrt(float(k_run) / float(n_groups))))
        opt = torch.optim.Adam([a, *net.parameters()], lr=0.001)
        for _ in range(epochs):
            for batch in _mini_batches(len(y), 64):
                opt.zero_grad(set_to_none=True)
                proj = _sand_project(a, k_run)
                with torch.no_grad():
                    a.copy_(proj)
                v = proj[g]
                noisy = x[batch] * v + torch.randn_like(x[batch]) * (1.5 * (1.0 - v).abs())
                F.cross_entropy(net(noisy), y[batch], weight=weights).backward()
                opt.step()
        final_gains = a.detach().abs()

    order = torch.argsort(final_gains, descending=True, stable=True).tolist()
    return unique_fields[order[:budget_k]].astype(int)


class _SoftForest(nn.Module):
    def __init__(self, in_dim: int, n_trees: int = 5) -> None:
        super().__init__()
        self.n_trees = n_trees
        self.split = nn.Linear(in_dim, 7 * n_trees)
        nn.init.xavier_uniform_(self.split.weight)
        nn.init.zeros_(self.split.bias)
        bound = math.sqrt(6.0 / (n_trees + 3.0))
        self.leaves = nn.Parameter(torch.empty(n_trees, 8, 3).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.split(x).view(len(x), self.n_trees, 7).sigmoid()
        mass: torch.Tensor | float = 1.0
        for level in range(3):
            left = gates[:, :, 2**level - 1 : 2 ** (level + 1) - 1]
            mass = torch.stack([mass * left, mass * (1.0 - left)], dim=-1).flatten(2)
        return mass.flatten(1) @ self.leaves.flatten(0, 1)


def select_skinny_trees(
    encoded: EncodedFold,
    *,
    budget_k: int = 32,
    epochs: int = 180,
    seed: int = 42,
) -> np.ndarray:
    """Field-grouped Skinny Trees across five depth-three differentiable soft trees."""
    x, y, g, unique_fields = _prepare_tensors(encoded, seed=seed)
    n_groups = len(unique_fields)
    net = _SoftForest(x.size(1), n_trees=5)
    w = net.split.weight
    lr = 0.4
    coef = 100.0 / float(n_groups)
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    weights = _class_risks(y)
    latest = torch.zeros(n_groups, dtype=torch.long)
    norm = _reduce_by_group(w.detach().square().sum(dim=0), g, "sum").sqrt()

    step = 0
    for _ in range(epochs):
        for batch in _mini_batches(len(y), 64):
            step += 1
            opt.zero_grad(set_to_none=True)
            (F.cross_entropy(net(x[batch]), y[batch], weight=weights) + 0.003 * w.square().sum()).backward()
            opt.step()
            with torch.no_grad():
                cut = math.sqrt(2.0 * lr * coef * (1.0 - math.exp(-0.004 * step)))
                sizes = _reduce_by_group(w.square().sum(dim=0), g, "sum").sqrt()
                keep = sizes > cut
                w.mul_(keep[g])
                latest[keep] = step
                norm[keep] = sizes[keep]

    order = sorted(range(n_groups), key=lambda f: (-int(latest[f]), -float(norm[f]), int(unique_fields[f])))
    return unique_fields[order[:budget_k]].astype(int)


@torch.no_grad()
def _rewire_sparse_layer(weight: torch.Tensor, mask: torch.Tensor, is_final_epoch: bool) -> None:
    flat_mask = mask.view(-1)
    flat_w = weight.view(-1)
    active = torch.where(flat_mask)[0]
    n_drop = round(0.30 * len(active))
    if n_drop <= 0:
        return
    smallest = flat_w[active].abs().argsort(stable=True)[:n_drop]
    flat_mask[active[smallest]] = False
    if not is_final_epoch:
        vacant = torch.where(~flat_mask)[0]
        if len(vacant) > 0:
            regrow = vacant[torch.randperm(len(vacant))[: min(n_drop, len(vacant))]]
            flat_mask[regrow] = True
    weight.mul_(mask)


def select_gradenfs(
    encoded: EncodedFold,
    *,
    budget_k: int = 32,
    epochs: int = 100,
    hidden_width: int = 128,
    seed: int = 42,
) -> np.ndarray:
    """Field-grouped GradEnFS accumulating batchwise input gradients in a dynamically rewired sparse MLP."""
    x, y, g, unique_fields = _prepare_tensors(encoded, seed=seed)
    layers: list[nn.Module] = []
    in_dim = x.size(1)
    for _ in range(3):
        layers.extend([nn.Linear(in_dim, hidden_width), nn.BatchNorm1d(hidden_width), nn.ReLU()])
        in_dim = hidden_width
    layers.extend([nn.Linear(in_dim, 3), nn.Softmax(dim=1)])
    net = nn.Sequential(*layers)

    linear_weights = [m.weight for m in net if isinstance(m, nn.Linear)]
    masks = [torch.rand_like(w) < min(1.0, float(sum(w.shape)) / float(w.numel())) for w in linear_weights]
    with torch.no_grad():
        for w, m in zip(linear_weights, masks):
            w.mul_(m)

    risk_w = _class_risks(y)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    grad_accum = x.new_zeros(x.size(1))

    net.train()
    for epoch in range(epochs):
        for batch in _mini_batches(len(y), min(100, max(16, len(y) // 2))):
            if len(batch) < 2:
                continue
            xb = x[batch].detach().requires_grad_(True)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(xb), y[batch], weight=risk_w).backward()
            assert xb.grad is not None
            grad_accum.mul_(0.9).add_(xb.grad.abs().mean(dim=0))
            opt.step()
        for w, m in zip(linear_weights, masks):
            _rewire_sparse_layer(w, m, is_final_epoch=(epoch == epochs - 1))

    grouped = _reduce_by_group(grad_accum, g, "mean")
    order = torch.argsort(grouped, descending=True, stable=True).tolist()
    return unique_fields[order[:budget_k]].astype(int)
