import torch
from torch_geometric.nn import HeteroConv
from torch_geometric.nn import SAGEConv, Linear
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
    
class IsolateDrugSHINE(torch.nn.Module):
    """Heterogeneous GraphSAGE encoder with an isolate-drug classifier."""

    def __init__(self, metadata, hidden_channels=128, num_classes=2):
        super().__init__()

        edge_types = metadata[1]

        self.conv1 = HeteroConv(
            {
                edge_type: SAGEConv((-1, -1), hidden_channels)
                for edge_type in edge_types
            },
            aggr="sum",
        )
        self.conv2 = HeteroConv(    
            {
                edge_type: SAGEConv(
                    (hidden_channels, hidden_channels), hidden_channels
                )
                for edge_type in edge_types
            },
            aggr="sum",
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(2 * hidden_channels, hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(hidden_channels, num_classes),
        )

    def encode(self, x_dict, edge_index_dict):
        h = self.conv1(x_dict, edge_index_dict)
        h = {node_type: x.relu() for node_type, x in h.items()}

        h = self.conv2(h, edge_index_dict)
        return {node_type: x.relu() for node_type, x in h.items()}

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