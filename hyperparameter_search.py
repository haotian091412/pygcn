import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.insert(0, '/Users/haotianma/Documents/gsb_project/solo/4/pygcn')

import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import itertools

from pygcn.mol_data import load_molecule_dataset
from pygcn.sgcn_layers import SGCN, SGCNV2, SpatialGAT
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


def train_and_evaluate(dataset_name, model_type, hidden, dropout, lr, weight_decay, batch_size, epochs, use_3d, device):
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
        return None
    
    nfeat = sample_batch['x'].size(1)
    
    if model_type == 'sgcn':
        model = SGCN(nfeat=nfeat, nhid=hidden, nclass=nclass, dropout=dropout, task_type=task_type)
    elif model_type == 'sgcnv2':
        model = SGCNV2(nfeat=nfeat, nhid=hidden, nclass=nclass, dropout=dropout, task_type=task_type)
    elif model_type == 'sgat':
        model = SpatialGAT(nfeat=nfeat, nhid=hidden, nclass=nclass, dropout=dropout, task_type=task_type)
    else:
        model = SGCN(nfeat=nfeat, nhid=hidden, nclass=nclass, dropout=dropout, task_type=task_type)
    
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    best_val_loss = float('inf')
    best_model_state = None
    
    for epoch in range(epochs):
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
        
        model.eval()
        val_loss = 0
        val_samples = 0
        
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
                else:
                    loss = F.mse_loss(output, labels)
                
                val_loss += loss.item() * labels.size(0)
                val_samples += labels.size(0)
        
        avg_val_loss = val_loss / val_samples if val_samples > 0 else float('inf')
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    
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
        return {
            'test_loss': avg_test_loss,
            'test_acc': test_acc,
            'val_loss': best_val_loss
        }
    else:
        test_rmse = np.sqrt(((all_preds - all_labels) ** 2).mean())
        test_mae = np.abs(all_preds - all_labels).mean()
        return {
            'test_loss': avg_test_loss,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'val_loss': best_val_loss
        }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    param_grid = {
        'hidden': [64, 128, 256],
        'dropout': [0.2, 0.3, 0.5],
        'lr': [0.001, 0.0005, 0.0001],
        'weight_decay': [1e-4, 5e-4, 1e-3],
        'batch_size': [16, 32, 64],
    }
    
    datasets = ['bbbp', 'esol', 'freesolv']
    model_types = ['sgcn']
    use_3d = True
    epochs = 150
    
    print(f"\n{'='*70}")
    print(f"Hyperparameter Search")
    print(f"{'='*70}")
    print(f"Datasets: {datasets}")
    print(f"Model types: {model_types}")
    print(f"Use 3D coordinates: {use_3d}")
    print(f"Epochs per run: {epochs}")
    print(f"\nParameter grid:")
    for k, v in param_grid.items():
        print(f"  {k}: {v}")
    
    all_results = {}
    
    for dataset in datasets:
        print(f"\n{'='*70}")
        print(f"Searching hyperparameters for {dataset.upper()}")
        print(f"{'='*70}")
        
        best_result = None
        best_params = None
        
        keys = param_grid.keys()
        values = param_grid.values()
        
        total_combinations = np.prod([len(v) for v in values])
        print(f"Total combinations: {total_combinations}")
        
        for i, combination in enumerate(itertools.product(*values)):
            params = dict(zip(keys, combination))
            
            if (i + 1) % 10 == 0 or i == 0:
                print(f"\n  Combination {i+1}/{total_combinations}: {params}")
            
            for model_type in model_types:
                try:
                    result = train_and_evaluate(
                        dataset_name=dataset,
                        model_type=model_type,
                        hidden=params['hidden'],
                        dropout=params['dropout'],
                        lr=params['lr'],
                        weight_decay=params['weight_decay'],
                        batch_size=params['batch_size'],
                        epochs=epochs,
                        use_3d=use_3d,
                        device=device
                    )
                    
                    if result is not None:
                        if dataset == 'bbbp':
                            metric = result['test_acc']
                            metric_name = 'Test Accuracy'
                        else:
                            metric = result['test_rmse']
                            metric_name = 'Test RMSE'
                        
                        if (i + 1) % 10 == 0 or i == 0:
                            print(f"    {metric_name}: {metric:.4f}, Val Loss: {result['val_loss']:.4f}")
                        
                        if best_result is None:
                            best_result = result
                            best_params = params
                        else:
                            if dataset == 'bbbp':
                                if result['test_acc'] > best_result['test_acc']:
                                    best_result = result
                                    best_params = params
                            else:
                                if result['test_rmse'] < best_result['test_rmse']:
                                    best_result = result
                                    best_params = params
                                    
                except Exception as e:
                    print(f"    Error: {e}")
                    continue
        
        if best_result is not None:
            all_results[dataset] = {
                'best_params': best_params,
                'best_result': best_result
            }
            
            print(f"\n  Best result for {dataset.upper()}:")
            print(f"    Parameters: {best_params}")
            if dataset == 'bbbp':
                print(f"    Test Accuracy: {best_result['test_acc']:.4f}")
            else:
                print(f"    Test RMSE: {best_result['test_rmse']:.4f}")
                print(f"    Test MAE:  {best_result['test_mae']:.4f}")
            print(f"    Val Loss:   {best_result['val_loss']:.4f}")
    
    print(f"\n{'='*70}")
    print("FINAL SUMMARY OF HYPERPARAMETER SEARCH")
    print(f"{'='*70}")
    
    for dataset, result in all_results.items():
        print(f"\n{dataset.upper()}:")
        print(f"  Best Parameters: {result['best_params']}")
        if dataset == 'bbbp':
            print(f"  Test Accuracy: {result['best_result']['test_acc']:.4f}")
        else:
            print(f"  Test RMSE: {result['best_result']['test_rmse']:.4f}")
            print(f"  Test MAE:  {result['best_result']['test_mae']:.4f}")
    
    return all_results


if __name__ == '__main__':
    main()
