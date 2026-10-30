"""
Train a molecular graph neural network (GINE-style message passing) from SMILES.

Usage examples
--------------
Regression:
  python train_mol_gnn.py --csv data.csv --smiles_col smiles --target_cols logP --task regression

Multi-task classification (NaN labels are masked):
  python train_mol_gnn.py --csv tox21.csv --smiles_col smiles \
      --target_cols NR-AR NR-AhR SR-MMP --task classification

Requires: torch, rdkit, numpy, pandas, scikit-learn
"""
import argparse
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

RDLogger.DisableLog("rdApp.*")

# --------------------------------------------------------------------------- #
# Featurization
# --------------------------------------------------------------------------- #
ATOMS = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 34]  # C N O F P S Cl Br I B Si Se
HYB = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
CHIRAL = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
]
BONDS = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
STEREO = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
]


def one_hot(x, choices, allow_unknown=True):
    v = [float(x == c) for c in choices]
    if allow_unknown:
        v.append(float(x not in choices))
    return v


def atom_features(a):
    return (
        one_hot(a.GetAtomicNum(), ATOMS)
        + one_hot(a.GetDegree(), [0, 1, 2, 3, 4, 5])
        + one_hot(a.GetFormalCharge(), [-1, 0, 1])
        + one_hot(a.GetTotalNumHs(), [0, 1, 2, 3, 4])
        + one_hot(a.GetHybridization(), HYB)
        + one_hot(a.GetChiralTag(), CHIRAL)
        + [float(a.GetIsAromatic()), float(a.IsInRing()), a.GetMass() * 0.01]
    )


def bond_features(b):
    return (
        one_hot(b.GetBondType(), BONDS, allow_unknown=False)
        + one_hot(b.GetStereo(), STEREO)
        + [float(b.GetIsConjugated()), float(b.IsInRing())]
    )


ATOM_DIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
BOND_DIM = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


def smiles_to_graph(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    src, dst, ea = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = bond_features(b)
        src += [i, j]
        dst += [j, i]
        ea += [f, f]
    if src:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(ea, dtype=torch.float)
    else:  # single-atom molecule
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_DIM), dtype=torch.float)
    return x, edge_index, edge_attr


class MolDataset(torch.utils.data.Dataset):
    def __init__(self, smiles, y):
        self.items = []
        for s, t in zip(smiles, y):
            g = smiles_to_graph(s)
            if g is not None:
                self.items.append((*g, torch.tensor(t, dtype=torch.float)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    xs, eis, eas, ys, batch_idx = [], [], [], [], []
    offset = 0
    for k, (x, ei, ea, y) in enumerate(batch):
        xs.append(x)
        eis.append(ei + offset)
        eas.append(ea)
        ys.append(y)
        batch_idx.append(torch.full((x.size(0),), k, dtype=torch.long))
        offset += x.size(0)
    return (
        torch.cat(xs),
        torch.cat(eis, dim=1),
        torch.cat(eas),
        torch.cat(batch_idx),
        torch.stack(ys),
    )


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class GINELayer(nn.Module):
    """GIN layer that also uses edge features (GINE)."""

    def __init__(self, dim, edge_dim, dropout):
        super().__init__()
        self.edge_proj = nn.Linear(edge_dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
        self.eps = nn.Parameter(torch.zeros(1))
        self.norm = nn.BatchNorm1d(dim)
        self.dropout = dropout

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index
        msg = F.relu(h[src] + self.edge_proj(edge_attr))
        agg = torch.zeros_like(h).index_add_(0, dst, msg)
        out = self.mlp((1 + self.eps) * h + agg)
        out = self.norm(out)
        out = F.relu(out)
        out = F.dropout(out, self.dropout, self.training)
        return h + out  # residual


class MolGNN(nn.Module):
    def __init__(self, atom_dim, bond_dim, hidden=256, layers=4, n_tasks=1, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(atom_dim, hidden)
        self.layers = nn.ModuleList([GINELayer(hidden, bond_dim, dropout) for _ in range(layers)])
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_tasks)
        )

    def forward(self, x, edge_index, edge_attr, batch):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        n_graphs = int(batch.max()) + 1
        sum_pool = torch.zeros(n_graphs, h.size(1), device=h.device).index_add_(0, batch, h)
        cnt = torch.zeros(n_graphs, device=h.device).index_add_(0, batch, torch.ones_like(batch, dtype=torch.float))
        mean_pool = sum_pool / cnt.clamp(min=1).unsqueeze(1)
        return self.head(torch.cat([mean_pool, sum_pool / 10.0], dim=1))


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def scaffold_split(smiles, frac=(0.8, 0.1, 0.1), seed=0):
    groups = defaultdict(list)
    for i, s in enumerate(smiles):
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False)
        except Exception:
            scaf = s
        groups[scaf].append(i)
    sets = sorted(groups.values(), key=lambda g: (len(g), g[0]), reverse=True)
    n = len(smiles)
    tr, va, te = [], [], []
    for g in sets:
        if len(tr) + len(g) <= frac[0] * n:
            tr += g
        elif len(va) + len(g) <= frac[1] * n:
            va += g
        else:
            te += g
    return tr, va, te


def random_split(n, frac=(0.8, 0.1, 0.1), seed=0):
    idx = np.random.RandomState(seed).permutation(n).tolist()
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    return idx[:a], idx[a:b], idx[b:]


# --------------------------------------------------------------------------- #
# Train / eval
# --------------------------------------------------------------------------- #
def masked_loss(pred, y, task):
    mask = ~torch.isnan(y)
    if mask.sum() == 0:
        return pred.sum() * 0
    y0 = torch.where(mask, y, torch.zeros_like(y))
    if task == "classification":
        l = F.binary_cross_entropy_with_logits(pred, y0, reduction="none")
    else:
        l = F.smooth_l1_loss(pred, y0, reduction="none")
    return (l * mask).sum() / mask.sum()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    P, Y = [], []
    for x, ei, ea, b, y in loader:
        P.append(model(x.to(device), ei.to(device), ea.to(device), b.to(device)).cpu())
        Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def metrics(pred, y, task, mu=None, sd=None):
    out = []
    for t in range(y.shape[1]):
        m = ~np.isnan(y[:, t])
        if m.sum() == 0:
            continue
        if task == "classification":
            if len(np.unique(y[m, t])) < 2:
                continue
            out.append(roc_auc_score(y[m, t], pred[m, t]))
        else:
            p = pred[m, t] * sd[t] + mu[t]
            out.append((mean_absolute_error(y[m, t], p), mean_squared_error(y[m, t], p) ** 0.5, r2_score(y[m, t], p)))
    if task == "classification":
        return {"ROC-AUC": float(np.mean(out))}
    a = np.mean(out, axis=0)
    return {"MAE": a[0], "RMSE": a[1], "R2": a[2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--smiles_col", default="smiles")
    ap.add_argument("--target_cols", nargs="+", required=True)
    ap.add_argument("--task", choices=["regression", "classification"], default="regression")
    ap.add_argument("--split", choices=["scaffold", "random"], default="scaffold")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="best_model.pt")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.csv).dropna(subset=[args.smiles_col])
    valid = [Chem.MolFromSmiles(s) is not None for s in df[args.smiles_col]]
    if not all(valid):
        print(f"Dropping {len(valid) - sum(valid)} unparsable SMILES")
        df = df[valid]
    smiles = df[args.smiles_col].tolist()
    Y = df[args.target_cols].to_numpy(dtype=np.float32)
    n_tasks = Y.shape[1]

    tr, va, te = (scaffold_split if args.split == "scaffold" else random_split)(
        smiles if args.split == "scaffold" else len(smiles), seed=args.seed
    )
    print(f"{len(smiles)} molecules | train {len(tr)} val {len(va)} test {len(te)} | device {device}")

    # Standardize regression targets using train statistics only
    mu = sd = None
    Yn = Y.copy()
    if args.task == "regression":
        mu = np.nanmean(Y[tr], axis=0)
        sd = np.nanstd(Y[tr], axis=0) + 1e-8
        Yn = (Y - mu) / sd

    def make_loader(idx, shuffle):
        ds = MolDataset([smiles[i] for i in idx], Yn[idx])
        return torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate)

    train_dl, val_dl, test_dl = make_loader(tr, True), make_loader(va, False), make_loader(te, False)

    model = MolGNN(ATOM_DIM, BOND_DIM, args.hidden, args.layers, n_tasks, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)

    best, best_ep = None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for x, ei, ea, b, y in train_dl:
            x, ei, ea, b, y = x.to(device), ei.to(device), ea.to(device), b.to(device), y.to(device)
            opt.zero_grad()
            loss = masked_loss(model(x, ei, ea, b), y, args.task)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item(); nb += 1

        p, y = predict(model, val_dl, device)
        vm = metrics(p, y, args.task, mu, sd)
        # lower is better: RMSE for regression, -AUC for classification
        score = vm["RMSE"] if args.task == "regression" else -vm["ROC-AUC"]
        sched.step(score)
        if best is None or score < best:
            best, best_ep = score, ep
            torch.save({"state": model.state_dict(), "args": vars(args), "mu": mu, "sd": sd}, args.out)
        if ep % 5 == 0 or ep == 1:
            print(f"ep {ep:3d} | train loss {tot / nb:.4f} | val " + " ".join(f"{k} {v:.4f}" for k, v in vm.items()))
        if ep - best_ep >= args.patience:
            print(f"Early stopping at epoch {ep} (best {best_ep})")
            break

    ckpt = torch.load(args.out, weights_only=False)
    model.load_state_dict(ckpt["state"])
    p, y = predict(model, test_dl, device)
    print("TEST:", {k: round(float(v), 4) for k, v in metrics(p, y, args.task, mu, sd).items()})


if __name__ == "__main__":
    main()