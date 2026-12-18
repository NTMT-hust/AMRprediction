import torch
from torch_geometric.nn import GATConv, HeteroConv, Linear, SAGEConv
import torch.nn.functional as F


class GraphSAGE(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels, num_layers, num_features, sage_aggr='add', project=False, dropout=False, normalize=False):
        super().__init__()
        
        self.num_layers = num_layers
        self.convs = torch.nn.ModuleList()
        self.project = project
        self.dropout = dropout
        self.sage_aggr = sage_aggr
        self.num_features  = num_features
        self.hidden_channels = hidden_channels
        self.normalize = normalize
        
        first_conv = SAGEConv((self.num_features, self.num_features), self.hidden_channels, aggr=self.sage_aggr, project=self.project, normalize=self.normalize)
           
        self.convs.append(first_conv)

        for _ in range(num_layers-1):
            self.convs.append(SAGEConv((self.hidden_channels, self.hidden_channels), hidden_channels, aggr=self.sage_aggr, project=self.project, normalize=self.normalize))
        

        self.linear = Linear(self.hidden_channels, out_channels)

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = conv(x, edge_index).relu()
            if self.dropout:
                x = F.dropout(x, p=0.5, training=self.training)
        x = self.linear(x)

        return x



class HeteroGNN_concat(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels, sage_aggr='add', project=False):
        super().__init__()

        #self.convs = torch.nn.ModuleList()
        self.conv1 = HeteroConv({
            ('cardholder', 'pays', 'transaction'): SAGEConv((1,85), hidden_channels, aggr=sage_aggr, project=project),
            ('merchant', 'receives', 'transaction'): SAGEConv((1, 85), hidden_channels, aggr=sage_aggr,project=project),
            ('transaction', 'rev_pays', 'cardholder'): SAGEConv((85, 1), hidden_channels, aggr=sage_aggr,project=project),
            ('transaction', 'rev_receives', 'merchant'): SAGEConv((85, 1), hidden_channels, aggr=sage_aggr,project=project)
        }, aggr='sum')
        self.conv2 = HeteroConv({
            ('cardholder', 'pays', 'transaction'): SAGEConv((hidden_channels,hidden_channels), hidden_channels, aggr=sage_aggr, project=project),
            ('merchant', 'receives', 'transaction'): SAGEConv((hidden_channels,hidden_channels), hidden_channels, aggr=sage_aggr, project=project),
            ('transaction', 'rev_pays', 'cardholder'): SAGEConv((hidden_channels,hidden_channels), hidden_channels, aggr=sage_aggr, project=project),
            ('transaction', 'rev_receives', 'merchant'): SAGEConv((hidden_channels,hidden_channels), hidden_channels, aggr=sage_aggr, project=project)
        }, aggr=None)
        
        self.lin = Linear(128, out_channels)

    def forward(self, x_dict, edge_index_dict):
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {key: x.relu() for key, x in x_dict.items()}

        x_dict = self.conv2(x_dict, edge_index_dict)
        x_dict = {key: x.relu() for key, x in x_dict.items()}
        
        x_dict['transaction'] = torch.reshape(x_dict['transaction'], (x_dict['transaction'].size()[0],128))
        x_dict['merchant'] = torch.reshape(x_dict['merchant'], (x_dict['merchant'].size()[0],64))
        x_dict['cardholder'] = torch.reshape(x_dict['cardholder'], (x_dict['cardholder'].size()[0],64))

        return self.lin(x_dict['transaction'])


class HeteroGraphSAGE(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels, num_layers, num_features, metadata, sage_aggr='mean', hetero_aggr = 'sum', project=False, dropout=False, normalize=False):
        super().__init__()

        self.project = project
        self.dropout = dropout
        self.sage_aggr = sage_aggr
        self.hetero_aggr = hetero_aggr
        self.hidden_channels = hidden_channels
        self.normalize = normalize

        self.convs = torch.nn.ModuleList()
        edge_types = metadata[1]
        first_conv = HeteroConv({ edge_type: SAGEConv((num_features[edge_type[0]],num_features[edge_type[2]]), hidden_channels, aggr=sage_aggr, project=project, normalize=self.normalize) for edge_type in edge_types}, aggr='sum')
           
        self.convs.append(first_conv)

        for _ in range(num_layers-1):
            conv = HeteroConv({
                ('cardholder', 'pays', 'transaction'): SAGEConv((hidden_channels,hidden_channels), hidden_channels, aggr=self.sage_aggr, project=self.project, normalize=self.normalize),
                ('merchant', 'receives', 'transaction'): SAGEConv((hidden_channels,hidden_channels), hidden_channels, aggr=self.sage_aggr,project=self.project, normalize=self.normalize),
                ('transaction', 'rev_pays', 'cardholder'): SAGEConv((hidden_channels,hidden_channels), hidden_channels, aggr=self.sage_aggr,project=self.project, normalize=self.normalize),
                ('transaction', 'rev_receives', 'merchant'): SAGEConv((hidden_channels,hidden_channels), hidden_channels, aggr=self.sage_aggr,project=self.project, normalize=self.normalize),
            }, aggr=self.hetero_aggr)
            self.convs.append(conv)

        
        self.lin = Linear(-1, out_channels)

    def forward(self, x_dict, edge_index_dict):
        for layer, conv in enumerate(self.convs):
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {key: x.relu() for key, x in x_dict.items()}
            if self.dropout:
                x_dict = {key: F.dropout(x, p=0.5, training=self.training)  for key, x in x_dict.items()}
            if (self.hetero_aggr == None) & (layer > 0):
                # these tensors have one extra dimensions because no hetero_aggr was applied. 
                # These tensors are reshaped in order to concatenate the last two dimensions into one.
                x_dict['transaction'] = torch.reshape(x_dict['transaction'], (-1,2*self.hidden_channels))
                x_dict['merchant'] = torch.reshape(x_dict['merchant'], (-1,self.hidden_channels))
                x_dict['cardholder'] = torch.reshape(x_dict['cardholder'], (-1,self.hidden_channels))

        return self.lin(x_dict['transaction'])
    
class IsolatePeerEdgeConv(torch.nn.Module):
    """Message passing over temporary DRIAMS isolate-isolate edges with 2 features [positive, negative]."""

    def __init__(self, in_channels: int, out_channels: int, edge_dim: int = 2):
        super().__init__()
        self.lin_self = Linear(in_channels, out_channels)
        self.lin_pos = Linear(in_channels, out_channels, bias=False)
        self.lin_neg = Linear(in_channels, out_channels, bias=False)
        self.edge_mlp = torch.nn.Sequential(
            Linear(edge_dim, out_channels),
            torch.nn.ReLU(),
            Linear(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        out = self.lin_self(x)
        if edge_index.numel() == 0:
            # Touch parameters with zero-weight contribution so lazy modules initialize cleanly
            dummy_attr = torch.zeros((1, 2), device=x.device, dtype=x.dtype)
            _ = self.lin_pos(x[:1]) * 0.0 + self.lin_neg(x[:1]) * 0.0 + self.edge_mlp(dummy_attr) * 0.0
            return out
        src, dst = edge_index[0], edge_index[1]
        pos_feat = edge_attr[:, 0:1]
        neg_feat = edge_attr[:, 1:2]
        total_weight = (pos_feat + neg_feat).clamp_min(1e-6)
        msg = (
            self.lin_pos(x[src]) * pos_feat
            + self.lin_neg(x[src]) * neg_feat
            + self.edge_mlp(edge_attr) * total_weight
        )
        agg = torch.zeros_like(out).index_add_(0, dst, msg)
        deg = torch.zeros((out.size(0), 1), device=out.device, dtype=out.dtype).index_add_(
            0, dst, total_weight
        )
        return out + agg / deg.clamp_min(1.0)


class SBGNNUpdateMLP(torch.nn.Module):
    """Two-layer PReLU + Dropout MLP update function from SBGNN (Eq. 8-9 in 2108.09638v2)."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.5):
        super().__init__()
        self.lin1 = Linear(in_channels, out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.prelu = torch.nn.PReLU()
        self.lin2 = Linear(out_channels, out_channels)
        self.norm = torch.nn.LayerNorm(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lin1(x)
        x = self.dropout(x)
        x = self.prelu(x)
        x = self.lin2(x)
        return self.norm(x)


class SBGNNHeteroLayer(torch.nn.Module):
    """Single SBGNN heterograph message-passing and concatenation-update layer (Section 5.1-5.2).

    Utilizes PyTorch Geometric `HeteroConv` over:
      - Set_1 cross-type edges (`isolate <-> drug`):
        * `set1_mode == "unsigned"` (default): unlabeled `("isolate", "tested", "drug")` and
          `("drug", "rev_tested", "isolate")` so all isolate-drug labels remain hidden.
        * `set1_mode == "signed"`: signed `("isolate", "pos_tested", "drug")`,
          `("isolate", "neg_tested", "drug")`, `("drug", "pos_rev_tested", "isolate")`, and
          `("drug", "neg_rev_tested", "isolate")` (Eq. 2-3).
      - Set_2 same-type signed isolate edges (`isolate <-> isolate`, Eq. 4):
        * `("isolate", "pos_peer", "isolate")` (N_{u ->+ u}, ++ => + and -- => +)
        * `("isolate", "neg_peer", "isolate")` (N_{u ->- u}, +- => - and -+ => -)
        carrying 2D edge features `[positive_ratio, negative_ratio]`.
    """

    def __init__(
        self,
        hidden_channels: int,
        set1_mode: str = "unsigned",
        sbgnn_aggr: str = "gat",
        dropout: float = 0.5,
    ):
        super().__init__()
        if set1_mode not in ("unsigned", "signed"):
            raise ValueError(f"Unsupported set1_mode: {set1_mode}")
        if sbgnn_aggr not in ("gat", "mean"):
            raise ValueError(f"Unsupported sbgnn_aggr: {sbgnn_aggr}")

        self.hidden_channels = hidden_channels
        self.set1_mode = set1_mode
        self.sbgnn_aggr = sbgnn_aggr

        if set1_mode == "unsigned":
            self.iso_to_drug_rels = [("isolate", "tested", "drug")]
            self.drug_to_iso_rels = [("drug", "rev_tested", "isolate")]
        else:
            self.iso_to_drug_rels = [
                ("isolate", "pos_tested", "drug"),
                ("isolate", "neg_tested", "drug"),
            ]
            self.drug_to_iso_rels = [
                ("drug", "pos_rev_tested", "isolate"),
                ("drug", "neg_rev_tested", "isolate"),
            ]

        self.peer_rels = [
            ("isolate", "pos_peer", "isolate"),
            ("isolate", "neg_peer", "isolate"),
        ]

        convs = {}
        for et in self.iso_to_drug_rels + self.drug_to_iso_rels:
            if sbgnn_aggr == "gat":
                convs[et] = GATConv(
                    (hidden_channels, hidden_channels),
                    hidden_channels,
                    heads=1,
                    concat=False,
                    negative_slope=0.2,
                    add_self_loops=False,
                )
            else:
                convs[et] = SAGEConv(
                    (hidden_channels, hidden_channels),
                    hidden_channels,
                    aggr="mean",
                    root_weight=False,
                )

        for et in self.peer_rels:
            if sbgnn_aggr == "gat":
                convs[et] = GATConv(
                    (hidden_channels, hidden_channels),
                    hidden_channels,
                    heads=1,
                    concat=False,
                    negative_slope=0.2,
                    add_self_loops=False,
                    edge_dim=2,
                )
            else:
                convs[et] = IsolatePeerEdgeConv(
                    hidden_channels, hidden_channels, edge_dim=2
                )

        # Store all relation-specific message functions inside a PyG HeteroConv container
        self.hetero_conv = HeteroConv(convs, aggr=None)

        # Eq. 8-9: Concatenate [h_u^(l) || m_{v->u}^(l) || m_{u->+u}^(l) || m_{u->-u}^(l)]
        iso_num_blocks = 1 + len(self.drug_to_iso_rels) + len(self.peer_rels)
        drug_num_blocks = 1 + len(self.iso_to_drug_rels)
        self.update_isolate = SBGNNUpdateMLP(
            iso_num_blocks * hidden_channels, hidden_channels, dropout=dropout
        )
        self.update_drug = SBGNNUpdateMLP(
            drug_num_blocks * hidden_channels, hidden_channels, dropout=dropout
        )

    def _relation_message(
        self,
        edge_type,
        x_dict,
        edge_index_dict,
        edge_attr_dict,
    ) -> torch.Tensor:
        src_type, _, dst_type = edge_type
        x_src = x_dict[src_type]
        x_dst = x_dict[dst_type]
        conv = self.hetero_conv.convs[edge_type]

        edge_index = edge_index_dict.get(edge_type, None)
        if edge_index is None or edge_index.numel() == 0:
            return torch.zeros(
                (x_dst.size(0), self.hidden_channels),
                device=x_dst.device,
                dtype=x_dst.dtype,
            )

        if edge_type in self.peer_rels:
            edge_attr = None if edge_attr_dict is None else edge_attr_dict.get(edge_type, None)
            if edge_attr is None:
                edge_attr = torch.zeros(
                    (edge_index.size(1), 2),
                    device=x_dst.device,
                    dtype=x_dst.dtype,
                )
            if isinstance(conv, IsolatePeerEdgeConv):
                return conv(x_src, edge_index, edge_attr)
            return conv((x_src, x_dst), edge_index, edge_attr=edge_attr)

        return conv((x_src, x_dst), edge_index)

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict,
        edge_attr_dict: dict | None = None,
    ) -> dict[str, torch.Tensor]:
        h_u = x_dict["isolate"]
        h_v = x_dict["drug"]

        iso_msgs = [h_u]
        for et in self.drug_to_iso_rels:
            iso_msgs.append(
                self._relation_message(et, x_dict, edge_index_dict, edge_attr_dict)
            )
        for et in self.peer_rels:
            iso_msgs.append(
                self._relation_message(et, x_dict, edge_index_dict, edge_attr_dict)
            )

        drug_msgs = [h_v]
        for et in self.iso_to_drug_rels:
            drug_msgs.append(
                self._relation_message(et, x_dict, edge_index_dict, edge_attr_dict)
            )

        h_u_next = self.update_isolate(torch.cat(iso_msgs, dim=-1))
        h_v_next = self.update_drug(torch.cat(drug_msgs, dim=-1))
        return {"isolate": h_u_next, "drug": h_v_next}


class IsolateDrugSHINE(torch.nn.Module):
    """Signed Bipartite Graph Neural Network (SBGNN, 2108.09638v2) heterograph encoder-decoder.

    - Projects raw `isolate` and `drug` features into `hidden_channels`.
    - Masks out target `pair_batch` links during message passing.
    - Supports `set1_mode="unsigned"` (default: all labels on isolate-drug edges hidden)
      and `set1_mode="signed"` (Eq. 2-3 signed cross-type relations).
    - Dynamically constructs signed `isolate <-> isolate` heterograph relations
      `("isolate", "pos_peer", "isolate")` and `("isolate", "neg_peer", "isolate")`
      with 2D edge features `[positive, negative]` via SBGNN Sign Construction
      (`++ => +`, `-- => +`, `+- => -`, `-+ => -`) before each layer and deletes them
      right after each layer's message passing.
    """

    def __init__(
        self,
        metadata,
        hidden_channels: int = 128,
        num_classes: int = 2,
        set1_mode: str = "unsigned",
        sbgnn_aggr: str = "gat",
        dropout: float = 0.5,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.set1_mode = set1_mode
        self.sbgnn_aggr = sbgnn_aggr
        self.dropout = dropout

        self.input_proj = torch.nn.ModuleDict(
            {
                "isolate": torch.nn.Sequential(
                    Linear(-1, hidden_channels),
                    torch.nn.LayerNorm(hidden_channels),
                ),
                "drug": torch.nn.Sequential(
                    Linear(-1, hidden_channels),
                    torch.nn.LayerNorm(hidden_channels),
                ),
            }
        )

        self.layer1 = SBGNNHeteroLayer(
            hidden_channels=hidden_channels,
            set1_mode=set1_mode,
            sbgnn_aggr=sbgnn_aggr,
            dropout=dropout,
        )
        self.layer2 = SBGNNHeteroLayer(
            hidden_channels=hidden_channels,
            set1_mode=set1_mode,
            sbgnn_aggr=sbgnn_aggr,
            dropout=dropout,
        )

        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(2 * hidden_channels, hidden_channels),
            torch.nn.PReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(hidden_channels, num_classes),
        )

    @staticmethod
    def _build_peer_edges(pos_conn_u: torch.Tensor, neg_conn_u: torch.Tensor):
        """Construct combined isolate-isolate edges with 2 features [positive, negative]."""
        pos_mat = pos_conn_u @ pos_conn_u.T + neg_conn_u @ neg_conn_u.T
        neg_mat = pos_conn_u @ neg_conn_u.T + neg_conn_u @ pos_conn_u.T
        pos_mat.fill_diagonal_(0.0)
        neg_mat.fill_diagonal_(0.0)

        peer_mask = (pos_mat + neg_mat) > 0
        src, dst = peer_mask.nonzero(as_tuple=True)
        if src.numel() == 0:
            empty_ei = torch.empty((2, 0), dtype=torch.long, device=pos_conn_u.device)
            empty_ea = torch.empty((0, 2), dtype=pos_conn_u.dtype, device=pos_conn_u.device)
            return empty_ei, empty_ea

        pos_vals = pos_mat[src, dst]
        neg_vals = neg_mat[src, dst]
        total = (pos_vals + neg_vals).clamp_min(1.0)
        edge_index = torch.stack((src, dst), dim=0)
        edge_attr = torch.stack((pos_vals / total, neg_vals / total), dim=-1)
        return edge_index, edge_attr

    @staticmethod
    def _build_sbgnn_peer_relations(
        pos_conn_u: torch.Tensor,
        neg_conn_u: torch.Tensor,
        max_peers_per_node: int = 64,
    ):
        """Construct SBGNN Set_2 signed isolate-isolate heterograph relations (Section 3.3, Fig. 2d).

        - Positive closure (`++ => +` and `-- => +`): `pos_mat = S_u S_u^T + R_u R_u^T`
          defines `("isolate", "pos_peer", "isolate")` (N_{u ->+ u}).
        - Negative closure (`+- => -` and `-+ => -`): `neg_mat = S_u R_u^T + R_u S_u^T`
          defines `("isolate", "neg_peer", "isolate")` (N_{u ->- u}).
        - Every edge carries the 2D feature vector `[pos_ratio, neg_ratio]`.
        """
        pos_mat = pos_conn_u @ pos_conn_u.T + neg_conn_u @ neg_conn_u.T
        neg_mat = pos_conn_u @ neg_conn_u.T + neg_conn_u @ pos_conn_u.T
        pos_mat.fill_diagonal_(0.0)
        neg_mat.fill_diagonal_(0.0)
        total_mat = (pos_mat + neg_mat).clamp_min(1.0)

        num_u = pos_conn_u.size(0)
        if max_peers_per_node > 0 and num_u > max_peers_per_node:
            # Keep top-K strongest positive and negative peer neighbors per destination isolate (row)
            pos_keep = torch.zeros_like(pos_mat, dtype=torch.bool)
            _, top_pos_idx = torch.topk(pos_mat, k=max_peers_per_node, dim=1)
            pos_keep.scatter_(1, top_pos_idx, True)
            pos_mask = (pos_mat > 0) & pos_keep

            neg_keep = torch.zeros_like(neg_mat, dtype=torch.bool)
            _, top_neg_idx = torch.topk(neg_mat, k=max_peers_per_node, dim=1)
            neg_keep.scatter_(1, top_neg_idx, True)
            neg_mask = (neg_mat > 0) & neg_keep
        else:
            pos_mask = pos_mat > 0
            neg_mask = neg_mat > 0

        pos_src, pos_dst = pos_mask.nonzero(as_tuple=True)
        if pos_src.numel() == 0:
            pos_ei = torch.empty((2, 0), dtype=torch.long, device=pos_conn_u.device)
            pos_ea = torch.empty((0, 2), dtype=pos_conn_u.dtype, device=pos_conn_u.device)
        else:
            pos_ei = torch.stack((pos_src, pos_dst), dim=0)
            pos_ea = torch.stack(
                (
                    pos_mat[pos_src, pos_dst] / total_mat[pos_src, pos_dst],
                    neg_mat[pos_src, pos_dst] / total_mat[pos_src, pos_dst],
                ),
                dim=-1,
            )

        neg_src, neg_dst = neg_mask.nonzero(as_tuple=True)
        if neg_src.numel() == 0:
            neg_ei = torch.empty((2, 0), dtype=torch.long, device=pos_conn_u.device)
            neg_ea = torch.empty((0, 2), dtype=pos_conn_u.dtype, device=pos_conn_u.device)
        else:
            neg_ei = torch.stack((neg_src, neg_dst), dim=0)
            neg_ea = torch.stack(
                (
                    pos_mat[neg_src, neg_dst] / total_mat[neg_src, neg_dst],
                    neg_mat[neg_src, neg_dst] / total_mat[neg_src, neg_dst],
                ),
                dim=-1,
            )

        return pos_ei, pos_ea, neg_ei, neg_ea

    def _project_inputs(self, x_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            "isolate": self.input_proj["isolate"](x_dict["isolate"]),
            "drug": self.input_proj["drug"](x_dict["drug"]),
        }

    def encode(
        self,
        x_dict,
        edge_index_dict,
        peer_edge_index=None,
        peer_edge_attr=None,
    ):
        h0 = self._project_inputs(x_dict)
        ei_dict = dict(edge_index_dict)
        ea_dict = {}
        if peer_edge_index is not None:
            ei_dict[("isolate", "pos_peer", "isolate")] = peer_edge_index
            ei_dict[("isolate", "neg_peer", "isolate")] = peer_edge_index
            if peer_edge_attr is not None:
                ea_dict[("isolate", "pos_peer", "isolate")] = peer_edge_attr
                ea_dict[("isolate", "neg_peer", "isolate")] = peer_edge_attr

        h1 = self.layer1(h0, ei_dict, ea_dict)
        h2 = self.layer2(h1, ei_dict, ea_dict)
        return h2

    def forward_batch(self, graph, pair_batch: torch.Tensor) -> torch.Tensor:
        """Encode and decode a batch of (isolate, drug) pairs using SBGNN heterograph message passing.

        1. Masks out `pair_batch` from the isolate-drug connection matrices `S_u` and `R_u`.
        2. Builds Set_1 cross-type edges on `batch_graph`:
           - `set1_mode == "unsigned"` (default): unlabeled `tested` / `rev_tested` edges (all labels hidden).
           - `set1_mode == "signed"`: signed `pos_tested` / `neg_tested` / `pos_rev_tested` / `neg_rev_tested`.
        3. Before Layer 1 message passing, dynamically constructs Set_2 `pos_peer` and `neg_peer`
           heterograph edges with 2 features `[positive, negative]`, runs Layer 1 SBGNN message
           passing + PReLU-MLP update, and deletes those peer edges immediately after.
        4. Before Layer 2 message passing, dynamically constructs a fresh set of Set_2 `pos_peer`
           and `neg_peer` heterograph edges with 2 features `[positive, negative]`, runs Layer 2
           SBGNN message passing + PReLU-MLP update, and deletes those peer edges immediately after.
        5. Decodes the target `pair_batch` logits.
        """
        from torch_geometric.data import HeteroData

        u_iso, inv_iso = torch.unique(pair_batch[:, 0], return_inverse=True)
        S_u = graph["isolate"].pos_conn[u_iso].clone()
        R_u = graph["isolate"].neg_conn[u_iso].clone()

        # Mask out target pairs in `pair_batch` so target connections and labels are hidden
        S_u[inv_iso, pair_batch[:, 1]] = 0.0
        R_u[inv_iso, pair_batch[:, 1]] = 0.0

        batch_graph = HeteroData()
        batch_graph["isolate"].x = graph["isolate"].x[u_iso]
        batch_graph["drug"].x = graph["drug"].x

        if self.set1_mode == "unsigned":
            tested_mask = (S_u + R_u) > 0
            iso_src, drug_dst = tested_mask.nonzero(as_tuple=True)
            batch_graph["isolate", "tested", "drug"].edge_index = torch.stack(
                (iso_src, drug_dst), dim=0
            )
            batch_graph["drug", "rev_tested", "isolate"].edge_index = torch.stack(
                (drug_dst, iso_src), dim=0
            )
        else:
            pos_src, pos_dst = (S_u > 0).nonzero(as_tuple=True)
            neg_src, neg_dst = (R_u > 0).nonzero(as_tuple=True)
            batch_graph["isolate", "pos_tested", "drug"].edge_index = torch.stack(
                (pos_src, pos_dst), dim=0
            )
            batch_graph["drug", "pos_rev_tested", "isolate"].edge_index = torch.stack(
                (pos_dst, pos_src), dim=0
            )
            batch_graph["isolate", "neg_tested", "drug"].edge_index = torch.stack(
                (neg_src, neg_dst), dim=0
            )
            batch_graph["drug", "neg_rev_tested", "isolate"].edge_index = torch.stack(
                (neg_dst, neg_src), dim=0
            )

        h0 = self._project_inputs(batch_graph.x_dict)

        # --- Layer 1: create dynamic SBGNN Set_2 peer relations -> message pass -> delete relations ---
        pos_ei_1, pos_ea_1, neg_ei_1, neg_ea_1 = self._build_sbgnn_peer_relations(S_u, R_u)
        batch_graph["isolate", "pos_peer", "isolate"].edge_index = pos_ei_1
        batch_graph["isolate", "pos_peer", "isolate"].edge_attr = pos_ea_1
        batch_graph["isolate", "neg_peer", "isolate"].edge_index = neg_ei_1
        batch_graph["isolate", "neg_peer", "isolate"].edge_attr = neg_ea_1

        h1 = self.layer1(
            h0,
            batch_graph.edge_index_dict,
            batch_graph.edge_attr_dict,
        )
        del batch_graph["isolate", "pos_peer", "isolate"]
        del batch_graph["isolate", "neg_peer", "isolate"]

        # --- Layer 2: create dynamic SBGNN Set_2 peer relations -> message pass -> delete relations ---
        pos_ei_2, pos_ea_2, neg_ei_2, neg_ea_2 = self._build_sbgnn_peer_relations(S_u, R_u)
        batch_graph["isolate", "pos_peer", "isolate"].edge_index = pos_ei_2
        batch_graph["isolate", "pos_peer", "isolate"].edge_attr = pos_ea_2
        batch_graph["isolate", "neg_peer", "isolate"].edge_index = neg_ei_2
        batch_graph["isolate", "neg_peer", "isolate"].edge_attr = neg_ea_2

        h2 = self.layer2(
            h1,
            batch_graph.edge_index_dict,
            batch_graph.edge_attr_dict,
        )
        del batch_graph["isolate", "pos_peer", "isolate"]
        del batch_graph["isolate", "neg_peer", "isolate"]

        local_pairs = torch.stack((inv_iso, pair_batch[:, 1]), dim=1)
        return self.decode(h2, local_pairs)

    def decode(self, h_dict, pair_index):
        isolate_idx = pair_index[:, 0]
        drug_idx = pair_index[:, 1]

        pair_features = torch.cat(
            [
                h_dict["isolate"][isolate_idx],
                h_dict["drug"][drug_idx],
            ],
            dim=-1,
        )
        return self.classifier(pair_features)