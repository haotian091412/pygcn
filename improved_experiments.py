import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.insert(0, '/Users/haotianma/Documents/gsb_project/solo/4/pygcn')

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import time
import copy

from pygcn.mol_data import load_molecule_dataset
from pygcn.enhanced_sgcn import SpatialEmbedding, SpatialGraphConvV2
from pygcn.utils import normalize, sparse_mx_to_torch_sparse_tensor
import scipy.sparse as sp


class AttentionPooling(nn.Module):
    def __init__(self, in_dim, hidden_dim=None):
        super(AttentionPooling, self).__init__()
        if hidden_dim is None:
            hidden_dim = in_dim
        
        self.attention = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x, ptr):
        graph_emb = []
        for i in range(len(ptr) - 1):
            start, end = ptr[i], ptr[i+1]
            node_emb = x[start:end]
            
            attn_weights = self.attention(node_emb)
            attn_weights = F.softmax(attn_weights, dim=0)
            
            pooled = (node_emb * attn_weights).sum(dim=0)
            graph_emb.append(pooled)
        
        return torch.stack(graph_emb, dim=0)


class Set2SetPooling(nn.Module):
    def __init__(self, in_dim, num_iters=3):
        super(Set2SetPooling, self).__init__()
        self.in_dim = in_dim
        self.out_dim = 2 * in_dim
        self.num_iters = num_iters
        
        self.lstm = nn.LSTMCell(2 * in_dim, in_dim)
    
    def forward(self, x, ptr):
        graph_emb = []
        for i in range(len(ptr) - 1):
            start, end = ptr[i], ptr[i+1]
            node_emb = x[start:end]
            
            q_star = torch.zeros(1, 2 * self.in_dim, device=x.device)
            h = torch.zeros(1, self.in_dim, device=x.device)
            c = torch.zeros(1, self.in_dim, device=x.device)
            
            for _ in range(self.num_iters):
                h, c = self.lstm(q_star, (h, c))
                
                q = h.expand(node_emb.size(0), -1)
                e = (node_emb * q).sum(dim=1, keepdim=True)
                a = F.softmax(e, dim=0)
                
                r = (a * node_emb).sum(dim=0, keepdim=True)
                q_star = torch.cat([h, r], dim=1)
            
            graph_emb.append(q_star.squeeze(0))
        
        return torch.stack(graph_emb, dim=0)


class SortPooling(nn.Module):
    def __init__(self, in_dim, k=10):
        super(SortPooling, self).__init__()
        self.in_dim = in_dim
        self.k = k
    
    def forward(self, x, ptr):
        graph_emb = []
        for i in range(len(ptr) - 1):
            start, end = ptr[i], ptr[i+1]
            node_emb = x[start:end]
            
            last_col = node_emb[:, -1]
            sorted_indices = torch.argsort(last_col, descending=True)
            sorted_emb = node_emb[sorted_indices]
            
            if sorted_emb.size(0) < self.k:
                padding = torch.zeros(self.k - sorted_emb.size(0), self.in_dim, device=x.device)
                sorted_emb = torch.cat([sorted_emb, padding], dim=0)
            else:
                sorted_emb = sorted_emb[:self.k]
            
            graph_emb.append(sorted_emb.view(-1))
        
        return torch.stack(graph_emb, dim=0)


class EnhancedSGCNWithPooling(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout, spatial_dim=3, task_type='classification',
                 pooling_type='mean', num_layers=2):
        super(EnhancedSGCNWithPooling, self).__init__()
        
        self.task_type = task_type
        self.pooling_type = pooling_type
        self.num_layers = num_layers
        
        self.spatial_embedding = SpatialEmbedding(spatial_dim, nhid)
        
        self.convs = nn.ModuleList()
        self.convs.append(SpatialGraphConvV2(nfeat + nhid, nhid, spatial_dim))
        for _ in range(num_layers - 1):
            self.convs.append(SpatialGraphConvV2(nhid + nhid, nhid, spatial_dim))
        
        self.dropout = dropout
        
        if pooling_type == 'attention':
            self.pooling = AttentionPooling(nhid, nhid)
            pool_out_dim = nhid
        elif pooling_type == 'set2set':
            self.pooling = Set2SetPooling(nhid, num_iters=3)
            pool_out_dim = 2 * nhid
        elif pooling_type == 'sort':
            self.pooling = SortPooling(nhid, k=10)
            pool_out_dim = 10 * nhid
        elif pooling_type == 'sum':
            self.pooling = None
            pool_out_dim = nhid
        elif pooling_type == 'max':
            self.pooling = None
            pool_out_dim = nhid
        else:
            self.pooling = None
            pool_out_dim = nhid
        
        self.pool_mlp = nn.Sequential(
            nn.Linear(pool_out_dim, nhid),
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
            if self.pooling_type == 'attention':
                x = self.pooling(x, ptr)
            elif self.pooling_type == 'set2set':
                x = self.pooling(x, ptr)
            elif self.pooling_type == 'sort':
                x = self.pooling(x, ptr)
            elif self.pooling_type == 'sum':
                graph_emb = []
                for i in range(len(ptr) - 1):
                    start, end = ptr[i], ptr[i+1]
                    graph_emb.append(x[start:end].sum(dim=0))
                x = torch.stack(graph_emb, dim=0)
            elif self.pooling_type == 'max':
                graph_emb = []
                for i in range(len(ptr) - 1):
                    start, end = ptr[i], ptr[i+1]
                    graph_emb.append(x[start:end].max(dim=0)[0])
                x = torch.stack(graph_emb, dim=0)
            else:
                graph_emb = []
                for i in range(len(ptr) - 1):
                    start, end = ptr[i], ptr[i+1]
                    graph_emb.append(x[start:end].mean(dim=0))
                x = torch.stack(graph_emb, dim=0)
            
            x = self.pool_mlp(x)
        
        if self.task_type == 'classification':
            x = self.classifier(x)
            return F.log_softmax(x, dim=1)
        else:
            x = self.regressor(x)
            return x.squeeze(-1)


def build_adj_from_edge_index(edge_index, num_nodes):
    if edge_index.size(1) == 0:
        adj = sp.eye(num_nodes, format='coo', dtype=np.float32)
    else:
        row = edge_index[0].cpu().numpy()
        col = edge_index[1].cpu().numpy()
        data = np.ones(row.shape[0], dtype=np.float32)
        adj = sp.coo_matrix((data, (row, col)), shape=(num_nodes, num_nodes))
    
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    adj = normalize(adj + sp.eye(adj.shape[0]))
    adj = sparse_mx_to_torch_sparse_tensor(adj)
    return adj


def run_experiment(dataset_name, pooling_type, hidden, dropout, lr, weight_decay, 
                   batch_size, epochs, use_3d, device, patience=20, l1_lambda=0.0):
    print(f"\n{'='*70}")
    print(f"Dataset: {dataset_name.upper()}, Pooling: {pooling_type}")
    print(f"Params: hidden={hidden}, dropout={dropout}, lr={lr}, wd={weight_decay}, l1={l1_lambda}")
    print(f"Early stopping patience: {patience}")
    print(f"{'='*70}")
    
    if dataset_name == 'bbbp':
        task_type = 'classification'
        nclass = 2
    else:
        task_type = 'regression'
        nclass = 1
    
    train_loader = load_molecule_dataset(dataset_name, 'train', batch_size=batch_size, shuffle=True, use_3d=use_3d, use_cache=True)
    val_loader = load_molecule_dataset(dataset_name, 'val', batch_size=batch_size, shuffle=False, use_3d=use_3d, use_cache=True)
    test_loader = load_molecule_dataset(dataset_name, 'test', batch_size=batch_size, shuffle=False, use_3d=use_3d, use_cache=True)
    
    sample_batch = None
    for batch in train_loader:
        if batch is not None:
            sample_batch = batch
            break
    
    if sample_batch is None:
        print("Error: Could not load any data")
        return None
    
    nfeat = sample_batch['x'].size(1)
    
    model = EnhancedSGCNWithPooling(
        nfeat=nfeat, nhid=hidden, nclass=nclass, dropout=dropout, 
        task_type=task_type, pooling_type=pooling_type
    )
    
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True)
    
    best_val_loss = float('inf')
    best_epoch = 0
    best_model_state = None
    epochs_without_improvement = 0
    
    print(f"\nTraining for max {epochs} epochs...")
    print(f"{'Epoch':<8} {'Train Loss':<12} {'Val Loss':<12} {'Val Metric':<12} {'LR':<10} {'Time':<10}")
    print("-" * 75)
    
    for epoch in range(epochs):
        t = time.time()
        
        model.train()
        total_loss = 0
        total_samples = 0
        
        for batch in train_loader:
            if batch is None:
                continue
            
            optimizer.zero_grad()
            
            x = batch['x'].to(device)
            coords = batch['coords'].to(device)
            edge_index = batch['edge_index'].to(device)
            labels = batch['labels'].to(device)
            ptr = batch['ptr'].to(device)
            
            num_nodes = x.size(0)
            adj = build_adj_from_edge_index(edge_index, num_nodes).to(device)
            
            output = model(x, adj, coords, edge_index, ptr)
            
            if task_type == 'classification':
                loss = F.nll_loss(output, labels)
            else:
                loss = F.mse_loss(output, labels)
            
            if l1_lambda > 0:
                l1_reg = 0
                for param in model.parameters():
                    l1_reg += torch.sum(torch.abs(param))
                loss = loss + l1_lambda * l1_reg
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
        
        train_loss = total_loss / total_samples if total_samples > 0 else 0
        
        model.eval()
        val_loss = 0
        val_samples = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                if batch is None:
                    continue
                
                x = batch['x'].to(device)
                coords = batch['coords'].to(device)
                edge_index = batch['edge_index'].to(device)
                labels = batch['labels'].to(device)
                ptr = batch['ptr'].to(device)
                
                num_nodes = x.size(0)
                adj = build_adj_from_edge_index(edge_index, num_nodes).to(device)
                
                output = model(x, adj, coords, edge_index, ptr)
                
                if task_type == 'classification':
                    loss = F.nll_loss(output, labels)
                    preds = output.max(1)[1]
                else:
                    loss = F.mse_loss(output, labels)
                    preds = output
                
                val_loss += loss.item() * labels.size(0)
                val_samples += labels.size(0)
                
                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        
        avg_val_loss = val_loss / val_samples if val_samples > 0 else float('inf')
        
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        
        if task_type == 'classification':
            val_metric = (all_preds == all_labels).mean()
            metric_name = 'Acc'
        else:
            val_metric = np.sqrt(((all_preds - all_labels) ** 2).mean())
            metric_name = 'RMSE'
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"{epoch+1:<8} {train_loss:<12.4f} {avg_val_loss:<12.4f} {val_metric:<12.4f} {current_lr:<10.6f} {time.time()-t:<10.2f}s")
        
        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
            break
    
    print(f"\nBest validation at epoch {best_epoch+1}")
    
    if best_model_state is None:
        return None
    
    model.load_state_dict(best_model_state)
    model.eval()
    
    test_loss = 0
    test_samples = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in test_loader:
            if batch is None:
                continue
            
            x = batch['x'].to(device)
            coords = batch['coords'].to(device)
            edge_index = batch['edge_index'].to(device)
            labels = batch['labels'].to(device)
            ptr = batch['ptr'].to(device)
            
            num_nodes = x.size(0)
            adj = build_adj_from_edge_index(edge_index, num_nodes).to(device)
            
            output = model(x, adj, coords, edge_index, ptr)
            
            if task_type == 'classification':
                loss = F.nll_loss(output, labels)
                preds = output.max(1)[1]
            else:
                loss = F.mse_loss(output, labels)
                preds = output
            
            test_loss += loss.item() * labels.size(0)
            test_samples += labels.size(0)
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    avg_test_loss = test_loss / test_samples if test_samples > 0 else float('inf')
    
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    
    if task_type == 'classification':
        test_acc = (all_preds == all_labels).mean()
        results = {
            'dataset': dataset_name,
            'pooling_type': pooling_type,
            'task_type': task_type,
            'test_loss': avg_test_loss,
            'test_acc': test_acc,
            'val_loss': best_val_loss,
            'best_epoch': best_epoch,
            'params': {
                'hidden': hidden, 'dropout': dropout, 'lr': lr, 
                'weight_decay': weight_decay, 'l1_lambda': l1_lambda,
                'batch_size': batch_size, 'patience': patience
            }
        }
        print(f"\nFinal Results:")
        print(f"  Test Accuracy: {test_acc:.4f}")
        print(f"  Test Loss:     {avg_test_loss:.4f}")
    else:
        test_rmse = np.sqrt(((all_preds - all_labels) ** 2).mean())
        test_mae = np.abs(all_preds - all_labels).mean()
        results = {
            'dataset': dataset_name,
            'pooling_type': pooling_type,
            'task_type': task_type,
            'test_loss': avg_test_loss,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'val_loss': best_val_loss,
            'best_epoch': best_epoch,
            'params': {
                'hidden': hidden, 'dropout': dropout, 'lr': lr, 
                'weight_decay': weight_decay, 'l1_lambda': l1_lambda,
                'batch_size': batch_size, 'patience': patience
            }
        }
        print(f"\nFinal Results:")
        print(f"  Test RMSE: {test_rmse:.4f}")
        print(f"  Test MAE:  {test_mae:.4f}")
        print(f"  Test Loss: {avg_test_loss:.4f}")
    
    return results


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    datasets = ['bbbp', 'esol', 'freesolv']
    pooling_types = ['mean', 'sum', 'max', 'attention']
    
    print(f"\n{'='*70}")
    print(f"Experiment with Regularization, Early Stopping, and Pooling")
    print(f"{'='*70}")
    print(f"Datasets: {datasets}")
    print(f"Pooling types: {pooling_types}")
    print(f"Using 3D coordinates (cached)")
    print(f"\nFeatures:")
    print(f"  - L2 regularization (weight decay)")
    print(f"  - L1 regularization (optional)")
    print(f"  - Dropout")
    print(f"  - Early stopping (patience=20)")
    print(f"  - Learning rate scheduling (ReduceLROnPlateau)")
    print(f"  - Multiple pooling types")
    
    all_results = {}
    
    for dataset in datasets:
        all_results[dataset] = {}
        
        for pooling_type in pooling_types:
            results = run_experiment(
                dataset_name=dataset,
                pooling_type=pooling_type,
                hidden=128,
                dropout=0.4,
                lr=0.001,
                weight_decay=5e-4,
                batch_size=32,
                epochs=300,
                use_3d=True,
                device=device,
                patience=25,
                l1_lambda=0.0
            )
            
            if results:
                all_results[dataset][pooling_type] = results
    
    print(f"\n{'='*70}")
    print("FINAL SUMMARY")
    print(f"{'='*70}")
    
    for dataset, pooling_results in all_results.items():
        print(f"\n{dataset.upper()}:")
        print(f"  {'-'*50}")
        
        for pooling_type, results in pooling_results.items():
            print(f"\n  Pooling: {pooling_type.upper()}")
            print(f"    Best epoch: {results['best_epoch']}")
            if results['task_type'] == 'classification':
                print(f"    Test Accuracy: {results['test_acc']:.4f}")
            else:
                print(f"    Test RMSE: {results['test_rmse']:.4f}")
                print(f"    Test MAE:  {results['test_mae']:.4f}")
    
    print(f"\n{'='*70}")
    print("Improvements Summary")
    print(f"{'='*70}")
    print("""
1. Regularization:
   - L2 regularization (weight_decay=5e-4)
   - Dropout (dropout=0.4)
   - Optional L1 regularization

2. Early Stopping:
   - Patience: 25 epochs
   - Monitor: validation loss
   - Save best model state

3. Learning Rate Scheduling:
   - ReduceLROnPlateau
   - Factor: 0.5
   - Patience: 10 epochs

4. Pooling Types:
   - Mean pooling: average node embeddings
   - Sum pooling: sum node embeddings
   - Max pooling: max node embeddings
   - Attention pooling: learnable attention weights
   - Set2Set: LSTM-based pooling (optional)
   - SortPooling: sort-based pooling (optional)
""")
    
    return all_results


if __name__ == '__main__':
    main()
