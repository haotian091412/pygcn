import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.insert(0, '/Users/haotianma/Documents/gsb_project/solo/4/pygcn')

import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import time

from pygcn.mol_data import load_molecule_dataset
from pygcn.enhanced_sgcn import EnhancedSGCN, MultiScaleSGCN
from pygcn.sgcn_layers import SGCN
from pygcn.utils import normalize, sparse_mx_to_torch_sparse_tensor
import scipy.sparse as sp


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


def run_experiment(dataset_name, model_type, hidden, dropout, lr, weight_decay, 
                   batch_size, epochs, use_3d, device, use_attention=False):
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name.upper()}, Model: {model_type}")
    print(f"Params: hidden={hidden}, dropout={dropout}, lr={lr}, wd={weight_decay}")
    print(f"{'='*60}")
    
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
    
    if model_type == 'enhanced':
        model = EnhancedSGCN(
            nfeat=nfeat, nhid=hidden, nclass=nclass, dropout=dropout, 
            task_type=task_type, use_attention=use_attention
        )
    elif model_type == 'multiscale':
        model = MultiScaleSGCN(
            nfeat=nfeat, nhid=hidden, nclass=nclass, dropout=dropout,
            task_type=task_type
        )
    else:
        model = SGCN(nfeat=nfeat, nhid=hidden, nclass=nclass, dropout=dropout, task_type=task_type)
    
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    best_val_loss = float('inf')
    best_epoch = 0
    best_model_state = None
    
    print(f"\nTraining for {epochs} epochs...")
    print(f"{'Epoch':<8} {'Train Loss':<12} {'Val Loss':<12} {'Val Metric':<12} {'Time':<10}")
    print("-" * 60)
    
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
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"{epoch+1:<8} {train_loss:<12.4f} {avg_val_loss:<12.4f} {val_metric:<12.4f} {time.time()-t:<10.2f}s")
    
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
            'model_type': model_type,
            'task_type': task_type,
            'test_loss': avg_test_loss,
            'test_acc': test_acc,
            'val_loss': best_val_loss,
            'params': {
                'hidden': hidden, 'dropout': dropout, 'lr': lr, 
                'weight_decay': weight_decay, 'batch_size': batch_size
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
            'model_type': model_type,
            'task_type': task_type,
            'test_loss': avg_test_loss,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'val_loss': best_val_loss,
            'params': {
                'hidden': hidden, 'dropout': dropout, 'lr': lr, 
                'weight_decay': weight_decay, 'batch_size': batch_size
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
    model_types = ['sgcn', 'enhanced', 'multiscale']
    
    print(f"\n{'='*70}")
    print(f"Comparing Different SGCN Architectures")
    print(f"{'='*70}")
    print(f"Datasets: {datasets}")
    print(f"Model types: {model_types}")
    print(f"Using 3D coordinates (cached)")
    
    all_results = {}
    
    for dataset in datasets:
        all_results[dataset] = {}
        
        for model_type in model_types:
            results = run_experiment(
                dataset_name=dataset,
                model_type=model_type,
                hidden=128,
                dropout=0.3,
                lr=0.001,
                weight_decay=1e-4,
                batch_size=32,
                epochs=200,
                use_3d=True,
                device=device,
                use_attention=False
            )
            
            if results:
                all_results[dataset][model_type] = results
    
    print(f"\n{'='*70}")
    print("FINAL SUMMARY - Architecture Comparison")
    print(f"{'='*70}")
    
    for dataset, model_results in all_results.items():
        print(f"\n{dataset.upper()}:")
        print(f"  {'-'*50}")
        
        for model_type, results in model_results.items():
            print(f"\n  {model_type.upper()}:")
            if results['task_type'] == 'classification':
                print(f"    Test Accuracy: {results['test_acc']:.4f}")
            else:
                print(f"    Test RMSE: {results['test_rmse']:.4f}")
                print(f"    Test MAE:  {results['test_mae']:.4f}")
    
    print(f"\n{'='*70}")
    print("Architecture Improvements Summary")
    print(f"{'='*70}")
    print("""
1. Original SGCN:
   - Simple weighted fusion of GCN features and spatial MLP features
   - Formula: output = alpha * gcn_output + (1 - alpha) * spatial_output

2. Enhanced SGCN (SpatialGraphConvV2):
   - SpatialEmbedding: 正弦余弦位置编码 + MLP
   - 空间特征与节点特征拼接后再进行卷积
   - 显式处理相对空间位置（坐标差）和距离
   - 使用index_add进行高效的空间特征聚合
   - 可学习的alpha参数平衡节点特征和空间特征

3. MultiScale SGCN:
   - 多尺度空间卷积核
   - 不同尺度的核捕捉不同范围的空间依赖
   - 融合多尺度输出

Key Improvements for Spatial Information:
- 空间坐标不再只是简单加权，而是参与特征变换
- 使用相对空间位置（坐标差）和距离
- 空间位置编码（类似Transformer的位置编码）
- 空间特征与节点特征深度融合
""")
    
    return all_results


if __name__ == '__main__':
    main()
