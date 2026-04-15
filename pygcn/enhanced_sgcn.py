import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter


class SpatialEmbedding(nn.Module):
    def __init__(self, spatial_dim=3, embed_dim=64):
        super(SpatialEmbedding, self).__init__()
        self.spatial_dim = spatial_dim
        self.embed_dim = embed_dim
        
        self.freqs = Parameter(torch.randn(embed_dim // 2, spatial_dim) * 0.1)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
    
    def forward(self, coords):
        proj = torch.matmul(coords, self.freqs.t())
        sin_emb = torch.sin(proj)
        cos_emb = torch.cos(proj)
        emb = torch.cat([sin_emb, cos_emb], dim=-1)
        return self.mlp(emb)


class SpatialGraphConvV2(nn.Module):
    def __init__(self, in_features, out_features, spatial_dim=3, bias=True):
        super(SpatialGraphConvV2, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.spatial_dim = spatial_dim
        
        self.weight_node = Parameter(torch.FloatTensor(in_features, out_features))
        self.weight_spatial = Parameter(torch.FloatTensor(spatial_dim + 1, out_features))
        
        self.alpha = Parameter(torch.FloatTensor(1))
        self.beta = Parameter(torch.FloatTensor(1))
        
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight_node.size(1))
        self.weight_node.data.uniform_(-stdv, stdv)
        self.weight_spatial.data.uniform_(-stdv, stdv)
        self.alpha.data.fill_(0.5)
        self.beta.data.fill_(0.5)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)
    
    def forward(self, x, adj, coords, edge_index=None):
        node_feat = torch.mm(x, self.weight_node)
        node_out = torch.spmm(adj, node_feat)
        
        if edge_index is not None and edge_index.size(1) > 0:
            row, col = edge_index
            spatial_diff = coords[row] - coords[col]
            spatial_dist = torch.norm(spatial_diff, dim=-1, keepdim=True)
            spatial_feat = torch.cat([spatial_diff, spatial_dist], dim=-1)
            
            spatial_transformed = torch.matmul(spatial_feat, self.weight_spatial)
            
            num_nodes = x.size(0)
            spatial_out = torch.zeros(num_nodes, self.out_features, device=x.device)
            for i in range(self.out_features):
                agg = torch.zeros(num_nodes, device=x.device)
                agg = agg.index_add(0, row, spatial_transformed[:, i])
                spatial_out[:, i] = agg
            
            alpha = torch.sigmoid(self.alpha)
            output = alpha * node_out + (1 - alpha) * spatial_out
        else:
            output = node_out
        
        if self.bias is not None:
            return output + self.bias
        return output


class SpatialAttentionConv(nn.Module):
    def __init__(self, in_features, out_features, spatial_dim=3, heads=4, concat=True):
        super(SpatialAttentionConv, self).__init__()
        self.in_features = in_features
        self.out_features = out_features // heads
        self.spatial_dim = spatial_dim
        self.heads = heads
        self.concat = concat
        
        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features)))
        self.a = nn.Parameter(torch.zeros(size=(heads, 2 * self.out_features + spatial_dim + 1, 1)))
        
        self.leakyrelu = nn.LeakyReLU(0.2)
        self.reset_parameters()
    
    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-stdv, stdv)
        stdv = 1. / math.sqrt(self.a.size(1))
        self.a.data.uniform_(-stdv, stdv)
    
    def forward(self, x, adj, coords, edge_index=None):
        h = torch.mm(x, self.W)
        
        if edge_index is None or edge_index.size(1) == 0:
            return torch.spmm(adj, h)
        
        row, col = edge_index
        
        spatial_diff = coords[row] - coords[col]
        spatial_dist = torch.norm(spatial_diff, dim=-1, keepdim=True)
        spatial_feat = torch.cat([spatial_diff, spatial_dist], dim=-1)
        
        all_outs = []
        for head in range(self.heads):
            h_row = h[row]
            h_col = h[col]
            
            concat_feat = torch.cat([h_row, h_col, spatial_feat], dim=-1)
            attn_scores = self.leakyrelu(torch.matmul(concat_feat, self.a[head]).squeeze(-1))
            
            num_nodes = x.size(0)
            attn_matrix = torch.zeros(num_nodes, num_nodes, device=x.device)
            attn_matrix[row, col] = attn_scores
            attn_matrix = attn_matrix.to_sparse()
            
            attn_matrix = torch.sparse.softmax(attn_matrix, dim=1)
            
            out = torch.spmm(attn_matrix, h)
            all_outs.append(out)
        
        if self.concat:
            return torch.cat(all_outs, dim=-1)
        else:
            return torch.mean(torch.stack(all_outs, dim=0), dim=0)


class EnhancedSGCN(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout, spatial_dim=3, task_type='classification', 
                 use_attention=False, num_layers=2):
        super(EnhancedSGCN, self).__init__()
        
        self.task_type = task_type
        self.use_attention = use_attention
        self.num_layers = num_layers
        
        self.spatial_embedding = SpatialEmbedding(spatial_dim, nhid)
        
        self.convs = nn.ModuleList()
        
        if use_attention:
            self.convs.append(SpatialAttentionConv(nfeat + nhid, nhid, spatial_dim, heads=4))
            for _ in range(num_layers - 1):
                self.convs.append(SpatialAttentionConv(nhid + nhid, nhid, spatial_dim, heads=4))
        else:
            self.convs.append(SpatialGraphConvV2(nfeat + nhid, nhid, spatial_dim))
            for _ in range(num_layers - 1):
                self.convs.append(SpatialGraphConvV2(nhid + nhid, nhid, spatial_dim))
        
        self.dropout = dropout
        
        self.pool_mlp = nn.Sequential(
            nn.Linear(nhid, nhid),
            nn.ReLU(),
            nn.Linear(nhid, nhid)
        )
        
        if task_type == 'classification':
            self.classifier = nn.Sequential(
                nn.Linear(nhid, nhid // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(nhid // 2, nclass)
            )
        else:
            self.regressor = nn.Sequential(
                nn.Linear(nhid, nhid // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(nhid // 2, 1)
            )
    
    def forward(self, x, adj, coords, edge_index=None, ptr=None):
        for i, conv in enumerate(self.convs):
            spatial_emb = self.spatial_embedding(coords)
            x_combined = torch.cat([x, spatial_emb], dim=-1)
            
            x = F.relu(conv(x_combined, adj, coords, edge_index))
            x = F.dropout(x, self.dropout, training=self.training)
        
        if ptr is not None and len(ptr) > 1:
            graph_emb = []
            for i in range(len(ptr) - 1):
                start, end = ptr[i], ptr[i+1]
                node_emb = x[start:end]
                
                pooled = node_emb.mean(dim=0)
                pooled = self.pool_mlp(pooled)
                graph_emb.append(pooled)
            x = torch.stack(graph_emb, dim=0)
        
        if self.task_type == 'classification':
            x = self.classifier(x)
            return F.log_softmax(x, dim=1)
        else:
            x = self.regressor(x)
            return x.squeeze(-1)


class MultiScaleSGCN(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout, spatial_dim=3, task_type='classification'):
        super(MultiScaleSGCN, self).__init__()
        
        self.task_type = task_type
        
        self.spatial_embedding = SpatialEmbedding(spatial_dim, nhid)
        
        self.conv1_scale1 = SpatialGraphConvV2(nfeat + nhid, nhid, spatial_dim)
        self.conv1_scale2 = SpatialGraphConvV2(nfeat + nhid, nhid, spatial_dim)
        self.conv1_scale3 = SpatialGraphConvV2(nfeat + nhid, nhid, spatial_dim)
        
        self.conv2_scale1 = SpatialGraphConvV2(nhid * 3 + nhid, nhid, spatial_dim)
        self.conv2_scale2 = SpatialGraphConvV2(nhid * 3 + nhid, nhid, spatial_dim)
        self.conv2_scale3 = SpatialGraphConvV2(nhid * 3 + nhid, nhid, spatial_dim)
        
        self.fusion = nn.Sequential(
            nn.Linear(nhid * 3, nhid * 2),
            nn.ReLU(),
            nn.Linear(nhid * 2, nhid)
        )
        
        self.dropout = dropout
        
        if task_type == 'classification':
            self.classifier = nn.Linear(nhid, nclass)
        else:
            self.regressor = nn.Linear(nhid, 1)
    
    def forward(self, x, adj, coords, edge_index=None, ptr=None):
        spatial_emb = self.spatial_embedding(coords)
        x_combined = torch.cat([x, spatial_emb], dim=-1)
        
        out1 = F.relu(self.conv1_scale1(x_combined, adj, coords, edge_index))
        out2 = F.relu(self.conv1_scale2(x_combined, adj, coords, edge_index))
        out3 = F.relu(self.conv1_scale3(x_combined, adj, coords, edge_index))
        
        out1 = F.dropout(out1, self.dropout, training=self.training)
        out2 = F.dropout(out2, self.dropout, training=self.training)
        out3 = F.dropout(out3, self.dropout, training=self.training)
        
        x_concat = torch.cat([out1, out2, out3], dim=-1)
        
        spatial_emb2 = self.spatial_embedding(coords)
        x_combined2 = torch.cat([x_concat, spatial_emb2], dim=-1)
        
        out1_2 = F.relu(self.conv2_scale1(x_combined2, adj, coords, edge_index))
        out2_2 = F.relu(self.conv2_scale2(x_combined2, adj, coords, edge_index))
        out3_2 = F.relu(self.conv2_scale3(x_combined2, adj, coords, edge_index))
        
        x_concat2 = torch.cat([out1_2, out2_2, out3_2], dim=-1)
        x = self.fusion(x_concat2)
        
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
