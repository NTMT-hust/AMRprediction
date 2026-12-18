"""Self-supervised molecular GNN for learning drug embeddings from SMILES.

Trains with SGD + Stochastic Weight Averaging (SWA) on DrugCentral molecules
(drugcentral_name_smiles.csv, split into train/val) and evaluates on the >100
DRIAMS antibiotics (drug_smiles_mapping (1).csv) as the held-out test set.
Saves embeddings for the DRIAMS antibiotics to drug_embeddings_all.npy / .csv.
"""

import argparse
import copy
import os
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.utils.data import Dataset, DataLoader, Subset
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINEConv, global_mean_pool, global_max_pool
from rdkit import Chem, RDLogger
from sklearn.model_selection import train_test_split
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

# Categorical feature sizes. Each feature has an additional MASK category.
ATOM_VOCAB_SIZES = [120, 8, 12, 10, 3, 6]
EDGE_VOCAB_SIZES = [6, 3, 3]
SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_data_path(path_str: str) -> str:
    p = Path(path_str)
    if p.exists():
        return str(p)
    alt = SCRIPT_DIR / p.name
    if alt.exists():
        return str(alt)
    return path_str


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def canonical_smiles(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return str(smiles).strip()


def atom_features(atom) -> List[int]:
    atomic_num = min(max(int(atom.GetAtomicNum()), 0), 118)
    degree = min(max(int(atom.GetDegree()), 0), 6)
    formal_charge = min(max(int(atom.GetFormalCharge()), -5), 5) + 5
    hybridization = min(max(int(atom.GetHybridization()), 0), 8)
    aromatic = int(atom.GetIsAromatic())
    total_h = min(max(int(atom.GetTotalNumHs()), 0), 4)
    return [atomic_num, degree, formal_charge, hybridization, aromatic, total_h]


def bond_features(bond) -> List[int]:
    bond_type = bond.GetBondType()
    if bond_type == Chem.rdchem.BondType.SINGLE:
        bond_type_id = 0
    elif bond_type == Chem.rdchem.BondType.DOUBLE:
        bond_type_id = 1
    elif bond_type == Chem.rdchem.BondType.TRIPLE:
        bond_type_id = 2
    elif bond_type == Chem.rdchem.BondType.AROMATIC:
        bond_type_id = 3
    else:
        bond_type_id = 4
    return [bond_type_id, int(bond.GetIsConjugated()), int(bond.IsInRing())]


def smiles_to_graph(smiles: str) -> Optional[Data]:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    x = torch.tensor([atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.long)
    edge_pairs, edge_attrs = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = bond_features(bond)
        edge_pairs.extend([[i, j], [j, i]])
        edge_attrs.extend([features, features])

    if edge_pairs:
        edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 3), dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def augment_graph(graph: Data, node_mask_prob: float = 0.15,
                  edge_mask_prob: float = 0.10) -> Data:
    view = graph.clone()
    x = view.x.clone()
    for col, vocab_size in enumerate(ATOM_VOCAB_SIZES):
        mask = torch.rand(x.size(0)) < node_mask_prob
        x[mask, col] = vocab_size - 1
    view.x = x

    edge_attr = view.edge_attr.clone()
    for col, vocab_size in enumerate(EDGE_VOCAB_SIZES):
        if edge_attr.size(0) > 0:
            mask = torch.rand(edge_attr.size(0)) < edge_mask_prob
            edge_attr[mask, col] = vocab_size - 1
    view.edge_attr = edge_attr
    return view


class MolecularGraphDataset(Dataset):
    """Pre-parse and cache valid molecules, optionally returning two graph views."""

    def __init__(self, csv_path: str, augment: bool = False,
                 exclude_names=None, exclude_canonical_smiles=None):
        csv_path = resolve_data_path(csv_path)
        df = pd.read_csv(csv_path)
        if "drug" not in df.columns and "name" in df.columns:
            df = df.rename(columns={"name": "drug"})
        required = {"drug", "smiles"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CSV must contain columns {sorted(required)}; missing {sorted(missing)}")

        df = df.dropna(subset=["drug", "smiles"]).copy()
        df["drug"] = df["drug"].astype(str).str.strip()
        df = df[df["drug"] != ""]
        df = df.drop_duplicates(subset=["drug"], keep="first")

        exclude_names = {n.lower() for n in (exclude_names or set())}
        exclude_canonical_smiles = set(exclude_canonical_smiles or set())

        self.rows = []
        self.graphs = []
        self.canonical_smiles_set = set()
        self.augment = augment
        invalid = 0
        excluded = 0
        for _, row in df.iterrows():
            drug = str(row["drug"]).strip()
            smi = str(row["smiles"]).strip()
            can_smi = canonical_smiles(smi)
            if can_smi is None:
                invalid += 1
                continue
            if drug.lower() in exclude_names or can_smi in exclude_canonical_smiles:
                excluded += 1
                continue
            graph = smiles_to_graph(smi)
            if graph is None:
                invalid += 1
                continue
            self.rows.append({"drug": drug, "smiles": smi})
            self.graphs.append(graph)
            self.canonical_smiles_set.add(can_smi)

        self.df = pd.DataFrame(self.rows)
        if len(self.graphs) == 0:
            raise ValueError(f"No valid SMILES were found in {csv_path}.")
        msg = f"[{csv_path}] Loaded {len(self.graphs)} valid molecular graphs ({invalid} invalid SMILES skipped"
        if excluded:
            msg += f", {excluded} overlapping test drugs excluded"
        print(msg + ")")

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        graph = self.graphs[idx]
        drug = self.rows[idx]["drug"]
        if self.augment:
            return augment_graph(graph), augment_graph(graph), drug
        return graph.clone(), drug


class MolecularGINE(nn.Module):
    """Bond-aware GINE encoder with residual message passing and graph pooling."""

    def __init__(self, hidden_dim: int = 128, embedding_dim: int = 512,
                  num_layers: int = 3, dropout: float = 0.2, projection_dim: int = 512):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        self.atom_embeddings = nn.ModuleList(
            [nn.Embedding(vocab_size, hidden_dim) for vocab_size in ATOM_VOCAB_SIZES]
        )
        self.bond_embeddings = nn.ModuleList(
            [nn.Embedding(vocab_size, hidden_dim) for vocab_size in EDGE_VOCAB_SIZES]
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(mlp, edge_dim=hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.encoder_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.projector = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, projection_dim),
        )

    def encode(self, data: Data) -> torch.Tensor:
        x = sum(emb(data.x[:, i]) for i, emb in enumerate(self.atom_embeddings))
        edge_attr = sum(emb(data.edge_attr[:, i]) for i, emb in enumerate(self.bond_embeddings))

        for conv, norm in zip(self.convs, self.norms):
            update = conv(x, data.edge_index, edge_attr)
            x = norm(x + F.dropout(F.gelu(update), p=self.dropout, training=self.training))

        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        pooled = torch.cat(
            [global_mean_pool(x, batch), global_max_pool(x, batch)], dim=-1
        )
        return self.encoder_head(pooled)

    def forward(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encode(data)
        projection = self.projector(embedding)
        return embedding, projection


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    if z1.size(0) < 2:
        return (z1.sum() + z2.sum()) * 0.0

    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    z = torch.cat([z1, z2], dim=0)
    logits = torch.matmul(z, z.T) / temperature
    logits.fill_diagonal_(float("-inf"))
    batch_size = z1.size(0)
    labels = torch.cat([
        torch.arange(batch_size, 2 * batch_size, device=z.device),
        torch.arange(0, batch_size, device=z.device),
    ])
    return F.cross_entropy(logits, labels)


def collate_fn(batch):
    if not batch:
        return None, None, None
    if len(batch[0]) == 3:
        graphs1, graphs2, names = zip(*batch)
        return Batch.from_data_list(list(graphs1)), Batch.from_data_list(list(graphs2)), list(names)
    graphs, names = zip(*batch)
    return Batch.from_data_list(list(graphs)), None, list(names)


def run_epoch(model, loader, device, optimizer=None, temperature=0.2, desc="Train"):
    training = optimizer is not None
    model.train(training)
    total_loss, total_items = 0.0, 0

    for graph1, graph2, _ in tqdm(loader, desc=desc, leave=False):
        if graph1 is None:
            continue
        graph1 = graph1.to(device)
        if graph2 is not None:
            graph2 = graph2.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            if graph2 is None:
                raise RuntimeError("Contrastive training requires two augmented graph views.")
            _, z1 = model(graph1)
            _, z2 = model(graph2)
            loss = nt_xent_loss(z1, z2, temperature)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        n = graph1.num_graphs
        total_loss += float(loss.detach().item()) * n
        total_items += n

    return total_loss / max(total_items, 1)


def unwrap_model(model):
    return model.module if isinstance(model, AveragedModel) else model


def save_embeddings(model, dataset, device, output_path):
    base_model = unwrap_model(model)
    base_model.eval()
    embeddings = {}
    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc="Generating embeddings"):
            graph, drug_name = dataset[idx]
            batch = Batch.from_data_list([graph]).to(device)
            embedding = base_model.encode(batch).squeeze(0).cpu().numpy().astype(np.float32)
            embeddings[drug_name] = embedding

    np.save(output_path, embeddings, allow_pickle=True)
    pd.DataFrame.from_dict(embeddings, orient="index").rename_axis("drug").to_csv(
        output_path.replace(".npy", ".csv")
    )
    print(f"Saved {len(embeddings)} embeddings with dimension {len(next(iter(embeddings.values())))} to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Self-supervised bond-aware GNN drug embeddings from SMILES with SGD+SWA")
    parser.add_argument("--data", "--train-data", dest="train_data", type=str, default="drug_model/drugcentral_name_smiles.csv")
    parser.add_argument("--test-data", type=str, default="drug_model/drug_smiles_mapping (1).csv")
    parser.add_argument("--output_dir", type=str, default="drug_embeddings_improved")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--embedding_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--swa-lr", type=float, default=5e-3)
    parser.add_argument("--swa-start", type=int, default=None)
    parser.add_argument("--swa-epochs", type=int, default=25)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--node_mask_prob", type=float, default=0.15)
    parser.add_argument("--edge_mask_prob", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    test_base = MolecularGraphDataset(args.test_data, augment=False)
    test_names = {r["drug"] for r in test_base.rows}

    train_val_dataset = MolecularGraphDataset(
        args.train_data,
        augment=False,
        exclude_names=test_names,
        exclude_canonical_smiles=test_base.canonical_smiles_set,
    )
    if len(train_val_dataset) < 5:
        raise ValueError("At least 5 valid molecules are recommended for this training setup.")

    indices = np.arange(len(train_val_dataset))
    train_indices, val_indices = train_test_split(
        indices, test_size=args.val_ratio, random_state=args.seed, shuffle=True
    )
    train_base = Subset(train_val_dataset, train_indices.tolist())
    val_base = Subset(train_val_dataset, val_indices.tolist())

    class TwoViewSubset(Dataset):
        def __init__(self, base, node_p, edge_p):
            self.base, self.node_p, self.edge_p = base, node_p, edge_p
        def __len__(self):
            return len(self.base)
        def __getitem__(self, i):
            graph, name = self.base[i]
            return (augment_graph(graph, self.node_p, self.edge_p),
                    augment_graph(graph, self.node_p, self.edge_p), name)

    train_dataset = TwoViewSubset(train_base, args.node_mask_prob, args.edge_mask_prob)
    val_dataset = TwoViewSubset(val_base, args.node_mask_prob, args.edge_mask_prob)
    test_dataset = TwoViewSubset(test_base, args.node_mask_prob, args.edge_mask_prob)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, collate_fn=collate_fn, drop_last=len(train_dataset) > args.batch_size)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=0, collate_fn=collate_fn)

    model = MolecularGINE(
        hidden_dim=args.hidden_dim, embedding_dim=args.embedding_dim,
        num_layers=args.num_layers, dropout=args.dropout,
        projection_dim=args.embedding_dim,
    ).to(device)
    print(f"DrugCentral (train+val): {len(train_val_dataset)} (Train={len(train_base)}, Val={len(val_base)}) | DRIAMS test only: {len(test_base)}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum,
        weight_decay=args.weight_decay, nesterov=True
    )
    swa_start = args.swa_start if args.swa_start is not None else max(10, int(0.5 * args.epochs))
    swa_model = AveragedModel(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, swa_start))
    swa_scheduler = SWALR(optimizer, swa_lr=args.swa_lr)

    best_val, best_state, bad_epochs = float("inf"), None, 0
    swa_updates = 0
    in_swa = False
    history = []

    for epoch in range(1, args.epochs + 1):
        if epoch >= swa_start and not in_swa:
            in_swa = True
            if best_state is not None:
                model.load_state_dict(best_state)
            print(f"[SWA] Starting Stochastic Weight Averaging at epoch {epoch} (swa_lr={args.swa_lr})")

        train_loss = run_epoch(model, train_loader, device, optimizer, args.temperature, f"Train {epoch}")
        val_loss = run_epoch(model, val_loader, device, None, args.temperature, f"Val {epoch}")
        test_loss = run_epoch(model, test_loader, device, None, args.temperature, f"Test {epoch}")

        if in_swa:
            swa_model.update_parameters(model)
            swa_scheduler.step()
            swa_updates += 1
        else:
            scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "test_loss": test_loss, "lr": lr, "swa_active": in_swa
        })
        print(
            f"Epoch {epoch:03d}/{args.epochs} | train={train_loss:.4f} | "
            f"val={val_loss:.4f} | test(DRIAMS)={test_loss:.4f} | lr={lr:.2e}{' [SWA]' if in_swa else ''}"
        )

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
            torch.save({"model_state_dict": best_state, "args": vars(args),
                        "best_val_loss": best_val, "test_loss": test_loss, "epoch": epoch},
                       os.path.join(args.output_dir, "best_sgd_model.pt"))
        else:
            bad_epochs += 1

        if not in_swa and bad_epochs >= args.patience:
            in_swa = True
            bad_epochs = 0
            if best_state is not None:
                model.load_state_dict(best_state)
            print(f"[SWA] Validation plateaued at epoch {epoch}; transitioning to SWA phase.")
        elif in_swa and swa_updates >= args.swa_epochs and bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch} after {swa_updates} SWA updates.")
            break

    if swa_updates > 0:
        final_model = swa_model.module
        final_val_loss = run_epoch(final_model, val_loader, device, None, args.temperature, "SWA Val")
        final_test_loss = run_epoch(final_model, test_loader, device, None, args.temperature, "SWA Test")
        print(f"[SWA] Final SWA val={final_val_loss:.4f} | SWA test(DRIAMS)={final_test_loss:.4f}")
    else:
        if best_state is not None:
            model.load_state_dict(best_state)
        final_model = model
        final_val_loss = best_val
        final_test_loss = run_epoch(final_model, test_loader, device, None, args.temperature, "Test")

    torch.save(
        {
            "model_state_dict": copy.deepcopy(final_model.state_dict()),
            "args": vars(args),
            "best_val_loss": final_val_loss,
            "test_loss": final_test_loss,
            "swa_updates": swa_updates,
        },
        os.path.join(args.output_dir, "best_model.pt"),
    )
    pd.DataFrame(history).to_csv(os.path.join(args.output_dir, "training_history.csv"), index=False)
    with open(os.path.join(args.output_dir, "split_info.txt"), "w", encoding="utf-8") as f:
        f.write(f"Seed: {args.seed}\nTrain drugs (DrugCentral, {len(train_indices)}):\n")
        for i in train_indices:
            f.write(f"  {train_val_dataset.rows[int(i)]['drug']}\n")
        f.write(f"\nValidation drugs (DrugCentral, {len(val_indices)}):\n")
        for i in val_indices:
            f.write(f"  {train_val_dataset.rows[int(i)]['drug']}\n")
        f.write(f"\nTest drugs (DRIAMS antibiotics, {len(test_base)}):\n")
        for row in test_base.rows:
            f.write(f"  {row['drug']}\n")

    save_embeddings(final_model, test_base, device, os.path.join(args.output_dir, "drug_embeddings_all.npy"))
    print(f"\nTraining complete. Final SWA validation loss: {final_val_loss:.4f} | DRIAMS test loss: {final_test_loss:.4f}")
    print(f"Outputs: {args.output_dir}/")


if __name__ == "__main__":
    main()
