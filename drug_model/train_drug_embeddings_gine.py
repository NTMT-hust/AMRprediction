"""Train GINE molecular embeddings from SMILES without requiring target labels.

This adapts the supplied GINE-style model to the available drug table, which has
SMILES but no assay targets: two masked views of each molecule are trained with
an NT-Xent objective. Saved vectors are the model's mean + scaled-sum graph
readout and can be loaded by the project's DRIAMS training pipeline.

Run from the project root:
  python drug_model/train_drug_embeddings_gine.py
"""
import argparse
import copy
import os
import random
from random import randint
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch.utils.data import Dataset, DataLoader, Subset

RDLogger.DisableLog("rdApp.*")

ATOMS = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 34]
HYB = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
       Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
       Chem.rdchem.HybridizationType.SP3D2]
CHIRAL = [Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
          Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
          Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW]
BONDS = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
         Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC]
STEREO = [Chem.rdchem.BondStereo.STEREONONE, Chem.rdchem.BondStereo.STEREOZ,
          Chem.rdchem.BondStereo.STEREOE]


def one_hot(value, choices, allow_unknown=True):
    values = [float(value == item) for item in choices]
    if allow_unknown:
        values.append(float(value not in choices))
    return values


def atom_features(atom):
    return (one_hot(atom.GetAtomicNum(), ATOMS)
            + one_hot(atom.GetDegree(), [0, 1, 2, 3, 4, 5])
            + one_hot(atom.GetFormalCharge(), [-1, 0, 1])
            + one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
            + one_hot(atom.GetHybridization(), HYB)
            + one_hot(atom.GetChiralTag(), CHIRAL)
            + [float(atom.GetIsAromatic()), float(atom.IsInRing()), atom.GetMass() * 0.01])


def bond_features(bond):
    return (one_hot(bond.GetBondType(), BONDS, allow_unknown=False)
            + one_hot(bond.GetStereo(), STEREO)
            + [float(bond.GetIsConjugated()), float(bond.IsInRing())])


ATOM_DIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
BOND_DIM = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
    src, dst, edge_values = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = bond_features(bond)
        src.extend((i, j)); dst.extend((j, i)); edge_values.extend((features, features))
    edge_index = (torch.tensor([src, dst], dtype=torch.long) if src
                  else torch.empty((2, 0), dtype=torch.long))
    edge_attr = (torch.tensor(edge_values, dtype=torch.float32) if edge_values
                 else torch.empty((0, BOND_DIM), dtype=torch.float32))
    return x, edge_index, edge_attr


class DrugDataset(Dataset):
    def __init__(self, csv_path):
        frame = pd.read_csv(csv_path)
        required = {"drug", "smiles"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Input CSV needs columns {sorted(required)}; found {list(frame.columns)}")
        frame = frame.dropna(subset=["drug", "smiles"])
        self.items = []
        invalid = []
        for _, row in frame.iterrows():
            graph = smiles_to_graph(row["smiles"])
            if graph is None:
                invalid.append(str(row["drug"]))
            else:
                self.items.append((str(row["drug"]).strip(), str(row["smiles"]), graph))
        names = [item[0] for item in self.items]
        if len(names) != len(set(names)):
            raise ValueError("Drug names must be unique in the input CSV.")
        if not self.items:
            raise ValueError("No valid SMILES found.")
        print(f"Parsed {len(self.items)} drugs; skipped {len(invalid)} invalid SMILES")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def augment(graph, atom_mask_prob, bond_mask_prob):
    x, edge_index, edge_attr = graph
    x, edge_attr = x.clone(), edge_attr.clone()
    if x.numel():
        x[torch.rand(x.shape[0]) < atom_mask_prob] = 0
    if edge_attr.numel():
        edge_attr[torch.rand(edge_attr.shape[0]) < bond_mask_prob] = 0
    return x, edge_index, edge_attr


def collate_views(items, atom_mask_prob, bond_mask_prob):
    names = [item[0] for item in items]
    views = []
    for view_number in range(2):
        xs, eis, eas, batches = [], [], [], []
        offset = 0
        for graph_number, (_, _, graph) in enumerate(items):
            x, ei, ea = augment(graph, atom_mask_prob, bond_mask_prob)
            xs.append(x)
            eis.append(ei + offset)
            eas.append(ea)
            batches.append(torch.full((x.size(0),), graph_number, dtype=torch.long))
            offset += x.size(0)
        views.append((torch.cat(xs), torch.cat(eis, dim=1), torch.cat(eas), torch.cat(batches)))
    return views[0], views[1], names


class GINELayer(nn.Module):
    """GINE message passing layer matching the supplied model."""
    def __init__(self, dim, edge_dim, dropout):
        super().__init__()
        self.edge_proj = nn.Linear(edge_dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
        self.eps = nn.Parameter(torch.zeros(1))
        self.norm = nn.BatchNorm1d(dim)
        self.dropout = dropout

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index
        if src.numel():
            msg = F.relu(h[src] + self.edge_proj(edge_attr))
            agg = torch.zeros_like(h).index_add_(0, dst, msg)
        else:
            agg = torch.zeros_like(h)
        out = self.mlp((1 + self.eps) * h + agg)
        out = F.dropout(F.relu(self.norm(out)), self.dropout, self.training)
        return h + out


class MolGNN(nn.Module):
    def __init__(self, hidden=256, layers=4, dropout=0.1, projection_dim=128):
        super().__init__()
        self.embed = nn.Linear(ATOM_DIM, hidden)
        self.layers = nn.ModuleList([GINELayer(hidden, BOND_DIM, dropout) for _ in range(layers)])
        self.projector = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                       nn.Dropout(dropout), nn.Linear(hidden, projection_dim))

    def encode(self, x, edge_index, edge_attr, batch):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        n_graphs = int(batch.max().item()) + 1
        summed = torch.zeros(n_graphs, h.size(1), device=h.device).index_add_(0, batch, h)
        counts = torch.zeros(n_graphs, device=h.device).index_add_(0, batch, torch.ones_like(batch, dtype=h.dtype))
        mean = summed / counts.clamp(min=1).unsqueeze(1)
        return torch.cat((mean, summed / 10.0), dim=1)

    def forward(self, graph):
        embedding = self.encode(*graph)
        return embedding, self.projector(embedding)


def nt_xent(z1, z2, temperature):
    z1, z2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    batch_size = z1.size(0)
    z = torch.cat((z1, z2), dim=0)
    logits = (z @ z.T) / temperature
    logits.fill_diagonal_(float("-inf"))
    labels = torch.cat((torch.arange(batch_size, 2 * batch_size, device=z.device),
                        torch.arange(batch_size, device=z.device)))
    return F.cross_entropy(logits, labels)


def move_graph(graph, device):
    return tuple(t.to(device, non_blocking=True) for t in graph)


def epoch(model, loader, device, optimizer=None, temperature=0.2, label="Train"):
    training = optimizer is not None
    model.train(training)
    total_loss, total_n = 0.0, 0
    for first, second, _ in loader:
        first, second = move_graph(first, device), move_graph(second, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            _, z1 = model(first)
            _, z2 = model(second)
            loss = nt_xent(z1, z2, temperature)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        n = int(first[3].max().item()) + 1
        total_loss += loss.detach().item() * n
        total_n += n
    return total_loss / max(total_n, 1)


def scaffold_split(dataset, seed, val_fraction, test_fration):
    groups = defaultdict(list)
    for i, (_, smiles, _) in enumerate(dataset.items):
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles, includeChirality=False)
        except Exception:
            scaffold = smiles
        groups[scaffold].append(i)
    ordered = sorted(groups.values(), key=lambda group: (len(group), group[0]), reverse=True)
    random.shuffle(ordered)
    train, val, test = [], [], []
    target_val = max(1, round(len(dataset) * val_fraction))
    target_test = max(1, round(len(dataset) * test_fration))
    for group in ordered:
        if len(val) < target_val and (len(val) + len(group) <= target_val or not train):
            val.extend(group)
        elif len(test) < target_test and (len(test) + len(group) <= target_test or not train):
            test.extend(group)
        else:
            train.extend(group)
    if not train:
        train, val = val[1:], val[:1]
    rng = random.Random(seed)
    rng.shuffle(train); rng.shuffle(val)
    return train, val, test


def save_embeddings(model, dataset, device, output_dir, batch_size):
    model.eval()
    vectors = {}
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            items = dataset.items[start:start + batch_size]
            xs, eis, eas, batches = [], [], [], []
            offset = 0
            for graph_number, (_, _, (x, ei, ea)) in enumerate(items):
                xs.append(x); eis.append(ei + offset); eas.append(ea)
                batches.append(torch.full((x.size(0),), graph_number, dtype=torch.long))
                offset += x.size(0)
            graph = move_graph((torch.cat(xs), torch.cat(eis, dim=1), torch.cat(eas), torch.cat(batches)), device)
            embeddings = model.encode(*graph).cpu().numpy().astype(np.float32)
            for (name, _, _), vector in zip(items, embeddings):
                vectors[name] = vector
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "drug_embeddings_all.npy"), vectors, allow_pickle=True)
    pd.DataFrame.from_dict(vectors, orient="index").rename_axis("drug").to_csv(
        os.path.join(output_dir, "drug_embeddings_all.csv"))
    print(f"Saved {len(vectors)} drug embeddings ({len(next(iter(vectors.values())))} dimensions)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_train_val", default="drug_model/drugcentral_name_smiles.csv")
    parser.add_argument("--data_test", default="drug_model/drug_smiles_mapping (1).csv")
    parser.add_argument("--output_dir", default="drug_model/drug_embeddings_gine")
    parser.add_argument("--train-ratio", default=0.7)
    parser.add_argument("--val-ratio", default=0.2)
    parser.add_argument("--test-ratio", default=0.1)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--projection_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--atom_mask_prob", type=float, default=0.15)
    parser.add_argument("--bond_mask_prob", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    dataset = DrugDataset(args.data_train_val)
    drug = DrugDataset(args.data_test)
    if len(dataset) < 3:
        raise ValueError("At least three valid drug SMILES are needed for contrastive training.")
    train_indices, val_indices, test_indices = scaffold_split(dataset, args.seed, args.val_ratio, args.test_ratio)
    collate = lambda items: collate_views(items, args.atom_mask_prob, args.bond_mask_prob)
    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate, num_workers=0,
                              pin_memory=device.type == "cuda", drop_last=len(train_indices) > args.batch_size)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate, num_workers=0,
                            pin_memory=device.type == "cuda")
    model = MolGNN(args.hidden, args.layers, args.dropout, args.projection_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=8, factor=0.5)
    best_val, best_state, stale, history = float("inf"), None, 0, []
    print(f"Drugs: {len(dataset)} | train: {len(train_indices)} | validation: {len(val_indices)} | embedding dim: {2 * args.hidden}")
    for ep in range(1, args.epochs + 1):
        train_loss = epoch(model, train_loader, device, optimizer, args.temperature)
        val_loss = epoch(model, val_loader, device, None, args.temperature, "Validation")
        scheduler.step(val_loss)
        history.append({"epoch": ep, "train_loss": train_loss, "val_loss": val_loss,
                        "lr": optimizer.param_groups[0]["lr"]})
        print(f"Epoch {ep:03d}/{args.epochs} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")
        if val_loss < best_val:
            best_val, stale = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
            os.makedirs(args.output_dir, exist_ok=True)
            torch.save({"model_state_dict": best_state, "args": vars(args),
                        "best_val_loss": best_val, "epoch": ep},
                       os.path.join(args.output_dir, "best_model.pt"))
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping at epoch {ep}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    os.makedirs(args.output_dir, exist_ok=True)
    pd.DataFrame(history).to_csv(os.path.join(args.output_dir, "training_history.csv"), index=False)
    with open(os.path.join(args.output_dir, "split_info.txt"), "w", encoding="utf-8") as f:
        f.write("Train drugs:\n" + "\n".join(dataset.items[i][0] for i in train_indices))
        f.write("\n\nValidation drugs:\n" + "\n".join(dataset.items[i][0] for i in val_indices))
    save_embeddings(model, drug, device, args.output_dir, args.batch_size)
    print(f"Training complete. Best validation loss: {best_val:.4f}. Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
