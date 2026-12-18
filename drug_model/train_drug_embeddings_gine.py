"""Train GINE molecular embeddings from SMILES without requiring target labels.

Trains with SGD + Stochastic Weight Averaging (SWA) on DrugCentral molecules
(drugcentral_name_smiles.csv, split into train/val) and evaluates on the >100
DRIAMS antibiotics (drug_smiles_mapping (1).csv) as the held-out test set.
Saved embeddings (drug_embeddings_all.npy / .csv) are generated for the DRIAMS
test antibiotics for downstream IsolateDrugSHINE training.

Run from the project root:
  python drug_model/train_drug_embeddings_gine.py
"""
import argparse
import copy
import os
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, SWALR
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


def canonical_smiles(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return str(smiles).strip()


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
    def __init__(self, csv_path, exclude_names=None, exclude_canonical_smiles=None):
        frame = pd.read_csv(csv_path)
        if "drug" not in frame.columns and "name" in frame.columns:
            frame = frame.rename(columns={"name": "drug"})
        required = {"drug", "smiles"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Input CSV needs columns {sorted(required)} (or 'name', 'smiles'); found {list(frame.columns)}")
        frame = frame.dropna(subset=["drug", "smiles"]).copy()
        frame["drug"] = frame["drug"].astype(str).str.strip()
        frame = frame[frame["drug"] != ""]
        frame = frame.drop_duplicates(subset=["drug"], keep="first")

        exclude_names = {n.lower() for n in (exclude_names or set())}
        exclude_canonical_smiles = set(exclude_canonical_smiles or set())

        self.items = []
        self.canonical_smiles_set = set()
        invalid = []
        excluded = 0
        for _, row in frame.iterrows():
            name = str(row["drug"]).strip()
            smi = str(row["smiles"]).strip()
            can_smi = canonical_smiles(smi)
            if can_smi is None:
                invalid.append(name)
                continue
            if name.lower() in exclude_names or can_smi in exclude_canonical_smiles:
                excluded += 1
                continue
            graph = smiles_to_graph(smi)
            if graph is None:
                invalid.append(name)
            else:
                self.items.append((name, smi, graph))
                self.canonical_smiles_set.add(can_smi)
        names = [item[0] for item in self.items]
        if len(names) != len(set(names)):
            raise ValueError("Drug names must be unique in the input CSV.")
        if not self.items:
            raise ValueError(f"No valid SMILES found in {csv_path}.")
        msg = f"[{csv_path}] Parsed {len(self.items)} drugs; skipped {len(invalid)} invalid SMILES"
        if excluded:
            msg += f"; excluded {excluded} overlapping test drugs"
        print(msg, flush=True)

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
    for _ in range(2):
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
        n = int(first[3].max().item()) + 1
        if n < 2:
            continue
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
        total_loss += loss.detach().item() * n
        total_n += n
    return total_loss / max(total_n, 1)


@torch.no_grad()
def update_swa_bn(swa_model, loader, device):
    """Recompute BatchNorm running mean/var on the SWA model over graph batches."""
    bn_modules = [
        m for m in swa_model.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
    ]
    if not bn_modules:
        return
    momenta = {}
    for module in bn_modules:
        module.reset_running_stats()
        momenta[module] = module.momentum
        module.momentum = None

    was_training = swa_model.training
    swa_model.train()
    for first, second, _ in loader:
        first = move_graph(first, device)
        second = move_graph(second, device)
        swa_model(first)
        swa_model(second)

    for module, momentum in momenta.items():
        module.momentum = momentum
    swa_model.train(was_training)


def scaffold_split_train_val(dataset, seed, val_fraction=0.1):
    """Split a dataset (DrugCentral) into train and validation indices by Murcko scaffold."""
    groups = defaultdict(list)
    for i, (_, smiles, _) in enumerate(dataset.items):
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles, includeChirality=False)
        except Exception:
            scaffold = smiles
        groups[scaffold].append(i)
    ordered = sorted(groups.values(), key=lambda group: (len(group), group[0]), reverse=True)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    train, val = [], []
    target_val = max(1, round(len(dataset) * val_fraction))
    for group in ordered:
        if len(val) < target_val and (len(val) + len(group) <= target_val or not train):
            val.extend(group)
        else:
            train.extend(group)
    if not train:
        train, val = val[1:], val[:1]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def unwrap_model(model):
    return model.module if isinstance(model, AveragedModel) else model


def save_embeddings(model, dataset, device, output_dir, batch_size, filename_prefix="drug_embeddings_all"):
    base_model = unwrap_model(model)
    base_model.eval()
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
            embeddings = base_model.encode(*graph).cpu().numpy().astype(np.float32)
            for (name, _, _), vector in zip(items, embeddings):
                vectors[name] = vector
    os.makedirs(output_dir, exist_ok=True)
    npy_path = os.path.join(output_dir, f"{filename_prefix}.npy")
    csv_path = os.path.join(output_dir, f"{filename_prefix}.csv")
    np.save(npy_path, vectors, allow_pickle=True)
    pd.DataFrame.from_dict(vectors, orient="index").rename_axis("drug").to_csv(csv_path)
    print(f"Saved {len(vectors)} drug embeddings ({len(next(iter(vectors.values())))} dims) to {csv_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", "--train-data", dest="train_data",
        default="drug_model/drugcentral_name_smiles.csv",
        help="Training/validation drug SMILES CSV (default: drugcentral_name_smiles.csv).",
    )
    parser.add_argument(
        "--test-data",
        default="drug_model/drug_smiles_mapping (1).csv",
        help="DRIAMS antibiotic SMILES CSV used strictly for testing and final DRIAMS embedding export.",
    )
    parser.add_argument("--output_dir", default="drug_model/drug_embeddings_gine")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--projection_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-2, help="Initial SGD learning rate.")
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum.")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--swa-lr", type=float, default=5e-3, help="SWA learning rate for SGD.")
    parser.add_argument(
        "--swa-start", type=int, default=None,
        help="Epoch to start Stochastic Weight Averaging (default: max(10, int(0.5 * epochs))).",
    )
    parser.add_argument(
        "--swa-epochs", type=int, default=25,
        help="Minimum number of SWA averaging epochs before early stopping can terminate training.",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--atom_mask_prob", type=float, default=0.15)
    parser.add_argument("--bond_mask_prob", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # Load held-out DRIAMS test antibiotics (>100 antibiotics) first.
    test_dataset = DrugDataset(args.test_data)
    test_names = {item[0] for item in test_dataset.items}

    # Load DrugCentral training/validation set, excluding any molecules overlapping with DRIAMS test drugs.
    train_val_dataset = DrugDataset(
        args.train_data,
        exclude_names=test_names,
        exclude_canonical_smiles=test_dataset.canonical_smiles_set,
    )
    if len(train_val_dataset) < 3:
        raise ValueError("At least three valid training drug SMILES are needed for contrastive training.")

    train_indices, val_indices = scaffold_split_train_val(train_val_dataset, args.seed, args.val_ratio)
    collate = lambda items: collate_views(items, args.atom_mask_prob, args.bond_mask_prob)

    train_loader = DataLoader(
        Subset(train_val_dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=len(train_indices) > args.batch_size,
    )
    val_loader = DataLoader(
        Subset(train_val_dataset, val_indices),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = MolGNN(args.hidden, args.layers, args.dropout, args.projection_dim).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    swa_start = args.swa_start if args.swa_start is not None else max(10, int(0.5 * args.epochs))
    swa_model = AveragedModel(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, swa_start))
    swa_scheduler = SWALR(optimizer, swa_lr=args.swa_lr)

    best_val, best_state, stale, history = float("inf"), None, 0, []
    swa_updates = 0
    in_swa = False

    print(
        f"DrugCentral (train+val): {len(train_val_dataset)} (train={len(train_indices)}, val={len(val_indices)}) | "
        f"DRIAMS antibiotics (test only): {len(test_dataset)} | "
        f"embedding dim: {2 * args.hidden} | optimizer: SGD+SWA (swa_start={swa_start})",
        flush=True,
    )

    for ep in range(1, args.epochs + 1):
        if ep >= swa_start and not in_swa:
            in_swa = True
            if best_state is not None:
                model.load_state_dict(best_state)
            print(f"[SWA] Starting Stochastic Weight Averaging at epoch {ep} (swa_lr={args.swa_lr})", flush=True)

        train_loss = epoch(model, train_loader, device, optimizer, args.temperature, "Train")
        val_loss = epoch(model, val_loader, device, None, args.temperature, "Validation")
        test_loss = epoch(model, test_loader, device, None, args.temperature, "Test")

        if in_swa:
            swa_model.update_parameters(model)
            swa_scheduler.step()
            swa_updates += 1
        else:
            scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": ep,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "test_loss": test_loss,
            "lr": lr,
            "swa_active": in_swa,
        })
        print(
            f"Epoch {ep:03d}/{args.epochs} | train loss {train_loss:.4f} | "
            f"val loss {val_loss:.4f} | test (DRIAMS) loss {test_loss:.4f} | "
            f"lr {lr:.2e}{' [SWA]' if in_swa else ''}",
            flush=True,
        )

        if val_loss < best_val:
            best_val, stale = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
            os.makedirs(args.output_dir, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": best_state,
                    "args": vars(args),
                    "best_val_loss": best_val,
                    "test_loss": test_loss,
                    "epoch": ep,
                },
                os.path.join(args.output_dir, "best_sgd_model.pt"),
            )
        else:
            stale += 1
            if not in_swa and stale >= args.patience:
                in_swa = True
                stale = 0
                if best_state is not None:
                    model.load_state_dict(best_state)
                print(
                    f"[SWA] Validation plateaued at epoch {ep}; transitioning to SWA phase for {args.swa_epochs} epochs.",
                    flush=True,
                )
            elif in_swa and swa_updates >= args.swa_epochs and stale >= args.patience:
                print(f"Early stopping at epoch {ep} after {swa_updates} SWA updates.", flush=True)
                break

    if swa_updates > 0:
        print(f"[SWA] Updating BatchNorm statistics over {len(train_loader)} training batches ({swa_updates} SWA snapshots)...", flush=True)
        update_swa_bn(swa_model, train_loader, device)
        swa_val_loss = epoch(swa_model, val_loader, device, None, args.temperature, "SWA-Validation")
        swa_test_loss = epoch(swa_model, test_loader, device, None, args.temperature, "SWA-Test")
        print(
            f"[SWA] Final SWA val loss: {swa_val_loss:.4f} | SWA test (DRIAMS >100 antibiotics) loss: {swa_test_loss:.4f}",
            flush=True,
        )
        final_model = swa_model.module
        final_val_loss = swa_val_loss
        final_test_loss = swa_test_loss
    else:
        if best_state is not None:
            model.load_state_dict(best_state)
        final_model = model
        final_val_loss = best_val
        final_test_loss = epoch(model, test_loader, device, None, args.temperature, "Test")

    os.makedirs(args.output_dir, exist_ok=True)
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
        f.write(f"Train drugs (DrugCentral, n={len(train_indices)}):\n")
        f.write("\n".join(train_val_dataset.items[i][0] for i in train_indices))
        f.write(f"\n\nValidation drugs (DrugCentral, n={len(val_indices)}):\n")
        f.write("\n".join(train_val_dataset.items[i][0] for i in val_indices))
        f.write(f"\n\nTest drugs (DRIAMS antibiotics, n={len(test_dataset)}):\n")
        f.write("\n".join(item[0] for item in test_dataset.items))

    # Export embeddings for the DRIAMS test antibiotics (used by SHINE) and DrugCentral.
    save_embeddings(final_model, test_dataset, device, args.output_dir, args.batch_size, filename_prefix="drug_embeddings_all")
    save_embeddings(final_model, train_val_dataset, device, args.output_dir, args.batch_size, filename_prefix="drugcentral_embeddings")
    print(
        f"Training complete. Final SWA val loss: {final_val_loss:.4f} | "
        f"DRIAMS test loss: {final_test_loss:.4f}. Outputs: {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
