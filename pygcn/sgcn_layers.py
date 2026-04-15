import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter


class SpatialGraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, spatial_dim=3, bias=True, use_spatial=True):
        super(SpatialGraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.spatial_dim = spatial_dim
        self.use_spatial = use_spatial
        
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        
        if use_spatial:
            self.spatial_mlp = nn.Sequential(
                nn.Linear(spatial_dim, out_features),
                nn.ReLU(),
                nn.Linear(out_features, out_features)
            )
            self.alpha = Parameter(torch.FloatTensor(1))
        
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)
        if self.use_spatial:
            self.alpha.data.fill_(0.5)
    
    def forward(self, x, adj, coords=None):
        support = torch.mm(x, self.weight)
        output = torch.spmm(adj, support)
        
        if self.use_spatial and coords is not None:
            spatial_features = self.spatial_mlp(coords)
            spatial_agg = torch.spmm(adj, spatial_features)
            alpha = torch.sigmoid(self.alpha)
            output = alpha * output + (1 - alpha) * spatial_agg
        
        if self.bias is not None:
            return output + self.bias
        else:
            return output


class SpatialGraphConvolutionV2(nn.Module):
    def __init__(self, in_features, out_features, spatial_dim=3, num_kernels=8, bias=True):
        super(SpatialGraphConvolutionV2, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.spatial_dim = spatial_dim
        self.num_kernels = num_kernels
        
        self.weights = nn.ParameterList([
            Parameter(torch.FloatTensor(in_features, out_features))
            for _ in range(num_kernels)
        ])
        
        self.spatial_proj = nn.Sequential(
            nn.Linear(spatial_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_kernels),
            nn.Softmax(dim=-1)
        )
        
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        for weight in self.weights:
            stdv = 1. / math.sqrt(weight.size(1))
            weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            stdv = 1. / math.sqrt(self.out_features)
            self.bias.data.uniform_(-stdv, stdv)
    
    def forward(self, x, adj, coords, edge_index=None):
        if edge_index is not None and edge_index.size(1) > 0:
            row, col = edge_index
            spatial_diff = coords[row] - coords[col]
            spatial_weights = self.spatial_proj(spatial_diff)
            
            outputs = []
            for k in range(self.num_kernels):
                support = torch.mm(x, self.weights[k])
                output = torch.spmm(adj, support)
                outputs.append(output)
            
            outputs = torch.stack(outputs, dim=-1)
            output = outputs.mean(dim=-1)
        else:
            support = torch.mm(x, self.weights[0])
            output = torch.spmm(adj, support)
        
        if self.bias is not None:
            return output + self.bias
        else:
            return output


class SpatialAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features, spatial_dim=3, dropout=0.5, alpha=0.2):
        super(SpatialAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.spatial_dim = spatial_dim
        self.dropout = dropout
        
        self.W = Parameter(torch.FloatTensor(in_features, out_features))
        self.a = Parameter(torch.FloatTensor(2 * out_features + spatial_dim, 1))
        
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.reset_parameters()
    
    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-stdv, stdv)
        stdv = 1. / math.sqrt(self.a.size(0))
        self.a.data.uniform_(-stdv, stdv)
    
    def forward(self, x, adj, coords, edge_index=None):
        h = torch.mm(x, self.W)
        
        if edge_index is not None and edge_index.size(1) > 0:
            row, col = edge_index
            spatial_diff = torch.abs(coords[row] - coords[col])
            
            h_concat = torch.cat([h[row], h[col], spatial_diff], dim=-1)
            e = self.leakyrelu(torch.mm(h_concat, self.a)).squeeze(-1)
            
            attention = torch.zeros(x.size(0), x.size(0), device=x.device)
            attention[row, col] = e
            attention = attention.to_sparse()
            
            attention = torch.sparse.softmax(attention, dim=1)
            attention = F.dropout(attention, self.dropout, training=self.training)
            
            h_prime = torch.spmm(attention, h)
        else:
            h_prime = torch.spmm(adj, h)
        
        return h_prime


class SGCN(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout, spatial_dim=3, task_type='classification'):
        super(SGCN, self).__init__()
        
        self.task_type = task_type
        
        self.gc1 = SpatialGraphConvolution(nfeat, nhid, spatial_dim=spatial_dim, use_spatial=True)
        self.gc2 = SpatialGraphConvolution(nhid, nhid, spatial_dim=spatial_dim, use_spatial=True)
        
        self.dropout = dropout
        
        if task_type == 'classification':
            self.classifier = nn.Linear(nhid, nclass)
        else:
            self.regressor = nn.Linear(nhid, 1)
    
    def forward(self, x, adj, coords, edge_index=None, ptr=None):
        x = F.relu(self.gc1(x, adj, coords))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.gc2(x, adj, coords))
        
        if ptr is not None and len(ptr) > 1:
            graph_emb = []
            for i in range(len(ptr) - 1):
                start, end = ptr[i], ptr[i+1]
                graph_emb.append(x[start:end].mean(dim=0))
            x = torch.stack(graph_emb, dim=0)
        
        if self.task_type == 'classification':
            x = self.classifier(x)
            return F.log_softmax(x, dim=1)
        else:
            x = self.regressor(x)
            return x.squeeze(-1)


class SGCNV2(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout, spatial_dim=3, num_kernels=4, task_type='classification'):
        super(SGCNV2, self).__init__()
        
        self.task_type = task_type
        
        self.gc1 = SpatialGraphConvolutionV2(nfeat, nhid, spatial_dim=spatial_dim, num_kernels=num_kernels)
        self.gc2 = SpatialGraphConvolutionV2(nhid, nhid, spatial_dim=spatial_dim, num_kernels=num_kernels)
        
        self.dropout = dropout
        
        if task_type == 'classification':
            self.classifier = nn.Linear(nhid, nclass)
        else:
            self.regressor = nn.Linear(nhid, 1)
    
    def forward(self, x, adj, coords, edge_index=None, ptr=None):
        x = F.relu(self.gc1(x, adj, coords, edge_index))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.gc2(x, adj, coords, edge_index))
        
        if ptr is not None and len(ptr) > 1:
            graph_emb = []
            for i in range(len(ptr) - 1):
                start, end = ptr[i], ptr[i+1]
                graph_emb.append(x[start:end].mean(dim=0))
            x = torch.stack(graph_emb, dim=0)
        
        if self.task_type == 'classification':
            x = self.classifier(x)
            return F.log_softmax(x, dim=1)
        else:
            x = self.regressor(x)
            return x.squeeze(-1)


class SpatialGAT(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout, spatial_dim=3, nheads=2, task_type='classification'):
        super(SpatialGAT, self).__init__()
        
        self.task_type = task_type
        self.nheads = nheads
        
        self.attentions = nn.ModuleList([
            SpatialAttentionLayer(nfeat, nhid, spatial_dim=spatial_dim, dropout=dropout)
            for _ in range(nheads)
        ])
        
        self.out_att = SpatialAttentionLayer(nhid * nheads, nhid, spatial_dim=spatial_dim, dropout=dropout)
        
        self.dropout = dropout
        
        if task_type == 'classification':
            self.classifier = nn.Linear(nhid, nclass)
        else:
            self.regressor = nn.Linear(nhid, 1)
    
    def forward(self, x, adj, coords, edge_index=None, ptr=None):
        x = F.dropout(x, self.dropout, training=self.training)
        x = torch.cat([att(x, adj, coords, edge_index) for att in self.attentions], dim=1)
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.elu(self.out_att(x, adj, coords, edge_index))
        
        if ptr is not None and len(ptr) > 1:
            graph_emb = []
            for i in range(len(ptr) - 1):
                start, end = ptr[i], ptr[i+1]
                graph_emb.append(x[start:end].mean(dim=0))
            x = torch.stack(graph_emb, dim=0)
        
        if self.task_type == 'classification':
            x = self.classifier(x)
            return F.log_softmax(x, dim=1)
        else:
            x = self.regressor(x)
            return x.squeeze(-1)
