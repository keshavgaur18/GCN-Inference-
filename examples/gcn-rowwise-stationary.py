"""
GCN with Row-Stationary SpMM Aggregation
==========================================
Based on: GROW paper (Hwang et al., ISCA 2022)

This code is structurally identical to gcn.py EXCEPT:
  - GCNConv is replaced by RowStationaryGCNConv
  - The aggregation step (A x XW) uses row-stationary SpMM
    (Gustavson's algorithm) instead of PyTorch's built-in sparse ops

Everything else is IDENTICAL to gcn.py:
  - Same dataset (Cora by default, swap to Reddit same as gcn.py)
  - Same model depth (2 layers)
  - Same hidden channels, lr, epochs
  - Same optimizer, loss, evaluation

Purpose: Benchmark comparison of aggregation strategies
  gcn.py                → PyTorch built-in GCNConv (baseline)
  gcn_row_stationary.py → Row-stationary SpMM (GROW approach)
"""

import argparse
import os.path as osp
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import torch_geometric
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid
from torch_geometric.logging import init_wandb, log
from torch_geometric.utils import add_self_loops, degree

# ─────────────────────────────────────────────────────────────
# Argument Parser  (identical to gcn.py)
# ─────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='Cora')
parser.add_argument('--hidden_channels', type=int, default=16)
parser.add_argument('--lr', type=float, default=0.01)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--wandb', action='store_true', help='Track experiment')
args = parser.parse_args()

device = torch_geometric.device('auto')

init_wandb(
    name=f'GCN-RowStationary-{args.dataset}',
    lr=args.lr,
    epochs=args.epochs,
    hidden_channels=args.hidden_channels,
    device=device,
)

# ─────────────────────────────────────────────────────────────
# Dataset Loading  (identical to gcn.py)
# ─────────────────────────────────────────────────────────────
path = osp.join(osp.dirname(osp.realpath(__file__)), '..', 'data', 'Planetoid')
dataset = Planetoid(path, args.dataset, transform=T.NormalizeFeatures())
data = dataset[0].to(device)

# ─────────────────────────────────────────────────────────────
# Row-Stationary SpMM
# ─────────────────────────────────────────────────────────────
# This is the ONLY part that differs from gcn.py.
#
# PyTorch GCNConv internally computes: Output = Â * (X * W)
# It does this using torch.sparse matrix ops (outer/inner product style).
#
# We replace that aggregation with row-stationary SpMM:
#   For each row i of Â:
#     For each non-zero â[i][j] in row i:
#       Output[i] += â[i][j] * XW[j]
#
# This is Gustavson's row-wise product — the GROW dataflow.
# ─────────────────────────────────────────────────────────────

def row_stationary_spmm(edge_index: Tensor,
                        edge_weight: Tensor,
                        XW: Tensor,
                        num_nodes: int) -> Tensor:
    """
    Row-stationary SpMM: Output = Â × XW

    Args:
        edge_index  : [2, nnz] — COO format edge list (src, dst)
        edge_weight : [nnz]    — normalized adjacency weights
        XW          : [N, F]   — dense feature matrix (after W transform)
        num_nodes   : N        — number of graph nodes

    Returns:
        Output : [N, F] — aggregated feature matrix

    Dataflow (GROW row-stationary):
        Output[dst] += edge_weight * XW[src]
        for each edge (src -> dst)
        i.e., each output row accumulates contributions
        from all its neighbors — one row at a time.
    """
    src = edge_index[0]   # source nodes (columns of A)
    dst = edge_index[1]   # destination nodes (rows of A)

    feat_dim = XW.size(1)

    # Initialize output — equivalent to O-BUFdense in GROW
    Output = torch.zeros(num_nodes, feat_dim,
                         dtype=XW.dtype, device=XW.device)

    # ── Row-stationary accumulation ──
    # For each non-zero â[dst, src]:
    #   Output[dst] += â[dst,src] * XW[src]
    #
    # This is the scalar × vector MAC operation from GROW:
    #   a_val * xw_row → accumulated into out_row
    #
    # edge_weight[e] is the scalar (â value)
    # XW[src[e]]     is the dense row fetched from I-BUFdense
    # Output[dst[e]] is the stationary accumulator (O-BUFdense)
    #
    # torch.index_add_ performs:
    #   Output[dst[e]] += contribution[e]  for all e
    # which is exactly the row-stationary accumulation.

    contribution = edge_weight.unsqueeze(1) * XW[src]  # [nnz, F]: scalar x vector
    Output.index_add_(0, dst, contribution)             # accumulate into output rows

    return Output


def compute_gcn_norm(edge_index: Tensor, num_nodes: int,
                     device: torch.device) -> tuple:
    """
    Compute normalized adjacency weights (Â) with self-loops.
    Â = D^{-1/2} (A + I) D^{-1/2}

    This is the same normalization GCNConv applies internally.
    We expose it explicitly here so the row-stationary kernel
    can use the same Â as the baseline GCNConv.
    """
    # Add self-loops: A + I
    edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)

    # Compute degree for normalization
    row, col = edge_index
    deg = degree(col, num_nodes, dtype=torch.float)

    # D^{-1/2}
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0.0

    # Edge weights: d_i^{-1/2} * d_j^{-1/2}
    edge_weight = deg_inv_sqrt[row] * deg_inv_sqrt[col]

    return edge_index, edge_weight


# ─────────────────────────────────────────────────────────────
# Row-Stationary GCN Convolution Layer
# ─────────────────────────────────────────────────────────────
class RowStationaryGCNConv(nn.Module):
    """
    GCN convolution layer using row-stationary SpMM for aggregation.

    Forward pass:
        1. Combination : XW = X @ W          (dense GEMM — same as GCNConv)
        2. Aggregation : Output = Â × XW     (row-stationary SpMM — GROW style)

    This is A×(XW) execution order — same as GROW/AWB-GCN/GCNAX.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # Learnable weight matrix W: [in_channels x out_channels]
        self.W = nn.Linear(in_channels, out_channels, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W.weight)

    def forward(self, x: Tensor, edge_index: Tensor,
                edge_weight: Tensor) -> Tensor:
        """
        Args:
            x           : [N, in_channels]  — input node features
            edge_index  : [2, nnz]          — normalized edge list
            edge_weight : [nnz]             — normalized adjacency weights

        Returns:
            [N, out_channels] — aggregated + transformed features
        """
        # ── Step 1: Combination (X × W) ──
        # Dense GEMM — identical to GCNConv's linear transform
        XW = self.W(x)   # [N, out_channels]

        # ── Step 2: Aggregation (Â × XW) ──
        # Row-stationary SpMM — THIS is the GROW difference
        out = row_stationary_spmm(edge_index, edge_weight,
                                  XW, x.size(0))
        return out


# ─────────────────────────────────────────────────────────────
# GCN Model  (same structure as gcn.py)
# ─────────────────────────────────────────────────────────────
class GCN(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int,
                 out_channels: int):
        super().__init__()
        # Two GCN layers — same as gcn.py
        # Only difference: uses RowStationaryGCNConv instead of GCNConv
        self.conv1 = RowStationaryGCNConv(in_channels, hidden_channels)
        self.conv2 = RowStationaryGCNConv(hidden_channels, out_channels)

    def forward(self, x: Tensor, edge_index: Tensor,
                edge_weight: Tensor) -> Tensor:
        # Identical structure to gcn.py forward pass
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv1(x, edge_index, edge_weight).relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index, edge_weight)
        return x


# ─────────────────────────────────────────────────────────────
# Precompute normalized adjacency (done once, reused every epoch)
# In GROW: this is the offline preprocessing step
# ─────────────────────────────────────────────────────────────
edge_index, edge_weight = compute_gcn_norm(
    data.edge_index, data.num_nodes, device
)
edge_index = edge_index.to(device)
edge_weight = edge_weight.to(device)

# ─────────────────────────────────────────────────────────────
# Model, Optimizer  (identical to gcn.py)
# ─────────────────────────────────────────────────────────────
model = GCN(
    in_channels=dataset.num_features,
    hidden_channels=args.hidden_channels,
    out_channels=dataset.num_classes,
).to(device)

optimizer = torch.optim.Adam([
    dict(params=model.conv1.parameters(), weight_decay=5e-4),
    dict(params=model.conv2.parameters(), weight_decay=0),
], lr=args.lr)


# ─────────────────────────────────────────────────────────────
# Train / Test  (identical to gcn.py)
# ─────────────────────────────────────────────────────────────
def train():
    model.train()
    optimizer.zero_grad()
    out = model(data.x, edge_index, edge_weight)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def test():
    model.eval()
    pred = model(data.x, edge_index, edge_weight).argmax(dim=-1)
    accs = []
    for mask in [data.train_mask, data.val_mask, data.test_mask]:
        accs.append(int((pred[mask] == data.y[mask]).sum()) / int(mask.sum()))
    return accs


# ─────────────────────────────────────────────────────────────
# Training Loop  (identical to gcn.py)
# ─────────────────────────────────────────────────────────────
best_val_acc = test_acc = 0
times = []

for epoch in range(1, args.epochs + 1):
    start = time.time()
    loss = train()
    train_acc, val_acc, tmp_test_acc = test()
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        test_acc = tmp_test_acc
    log(Epoch=epoch, Loss=loss, Train=train_acc, Val=val_acc, Test=test_acc)
    times.append(time.time() - start)

print(f'Median time per epoch: {torch.tensor(times).median():.4f}s')
print(f'Best Val Acc: {best_val_acc:.4f}, Test Acc: {test_acc:.4f}')