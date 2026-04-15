from __future__ import division
from __future__ import print_function

import time
import argparse
import numpy as np

import torch
import torch.nn.functional as F
import torch.optim as optim
import scipy.sparse as sp

from pygcn.mol_data import load_molecule_dataset
from pygcn.sgcn_layers import SGCN, SGCNV2, SpatialGAT
from pygcn.utils import normalize, sparse_mx_to_torch_sparse_tensor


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


def train_epoch(model, optimizer, dataloader, device, task_type):
    model.train()
    total_loss = 0
    total_samples = 0
    
    for batch in dataloader:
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
    
    return total_loss / total_samples if total_samples > 0 else 0


def evaluate(model, dataloader, device, task_type):
    model.eval()
    total_loss = 0
    total_samples = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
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
            
            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    avg_loss = total_loss / total_samples if total_samples > 0 else 0
    
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    
    if task_type == 'classification':
        accuracy = (all_preds == all_labels).mean()
        return avg_loss, accuracy
    else:
        rmse = np.sqrt(((all_preds - all_labels) ** 2).mean())
        mae = np.abs(all_preds - all_labels).mean()
        return avg_loss, rmse, mae


def run_experiment(dataset_name, args, device):
    print(f"\n{'='*60}")
    print(f"Running experiment on {dataset_name.upper()} dataset")
    print(f"{'='*60}")
    
    if dataset_name == 'bbbp':
        task_type = 'classification'
        nclass = 2
    else:
        task_type = 'regression'
        nclass = 1
    
    train_loader = load_molecule_dataset(dataset_name, 'train', batch_size=args.batch_size, shuffle=True, use_3d=args.use_3d)
    val_loader = load_molecule_dataset(dataset_name, 'val', batch_size=args.batch_size, shuffle=False, use_3d=args.use_3d)
    test_loader = load_molecule_dataset(dataset_name, 'test', batch_size=args.batch_size, shuffle=False, use_3d=args.use_3d)
    
    sample_batch = None
    for batch in train_loader:
        if batch is not None:
            sample_batch = batch
            break
    
    if sample_batch is None:
        print("Error: Could not load any data")
        return None
    
    nfeat = sample_batch['x'].size(1)
    
    if args.model == 'sgcn':
        model = SGCN(nfeat=nfeat, nhid=args.hidden, nclass=nclass, dropout=args.dropout, task_type=task_type)
    elif args.model == 'sgcnv2':
        model = SGCNV2(nfeat=nfeat, nhid=args.hidden, nclass=nclass, dropout=args.dropout, task_type=task_type)
    elif args.model == 'sgat':
        model = SpatialGAT(nfeat=nfeat, nhid=args.hidden, nclass=nclass, dropout=args.dropout, task_type=task_type)
    else:
        model = SGCN(nfeat=nfeat, nhid=args.hidden, nclass=nclass, dropout=args.dropout, task_type=task_type)
    
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    best_val_loss = float('inf')
    best_epoch = 0
    
    print(f"\nTraining {args.model.upper()} for {args.epochs} epochs...")
    print(f"{'Epoch':<8} {'Train Loss':<12} {'Val Loss':<12} {'Val Metric':<12} {'Time':<10}")
    print("-" * 60)
    
    for epoch in range(args.epochs):
        t = time.time()
        
        train_loss = train_epoch(model, optimizer, train_loader, device, task_type)
        
        if task_type == 'classification':
            val_loss, val_acc = evaluate(model, val_loader, device, task_type)
            val_metric = val_acc
            metric_name = 'Acc'
        else:
            val_loss, val_rmse, val_mae = evaluate(model, val_loader, device, task_type)
            val_metric = val_rmse
            metric_name = 'RMSE'
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), f'best_model_{dataset_name}.pt')
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"{epoch+1:<8} {train_loss:<12.4f} {val_loss:<12.4f} {val_metric:<12.4f} {time.time()-t:<10.2f}s")
    
    print(f"\nBest validation at epoch {best_epoch+1}")
    
    model.load_state_dict(torch.load(f'best_model_{dataset_name}.pt'))
    
    if task_type == 'classification':
        train_loss, train_acc = evaluate(model, train_loader, device, task_type)
        val_loss, val_acc = evaluate(model, val_loader, device, task_type)
        test_loss, test_acc = evaluate(model, test_loader, device, task_type)
        
        results = {
            'dataset': dataset_name,
            'task_type': task_type,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'test_loss': test_loss,
            'test_acc': test_acc
        }
        
        print(f"\nFinal Results for {dataset_name.upper()}:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}, Val Acc:   {val_acc:.4f}")
        print(f"  Test Loss:  {test_loss:.4f}, Test Acc:  {test_acc:.4f}")
    else:
        train_loss, train_rmse, train_mae = evaluate(model, train_loader, device, task_type)
        val_loss, val_rmse, val_mae = evaluate(model, val_loader, device, task_type)
        test_loss, test_rmse, test_mae = evaluate(model, test_loader, device, task_type)
        
        results = {
            'dataset': dataset_name,
            'task_type': task_type,
            'train_loss': train_loss,
            'train_rmse': train_rmse,
            'train_mae': train_mae,
            'val_loss': val_loss,
            'val_rmse': val_rmse,
            'val_mae': val_mae,
            'test_loss': test_loss,
            'test_rmse': test_rmse,
            'test_mae': test_mae
        }
        
        print(f"\nFinal Results for {dataset_name.upper()}:")
        print(f"  Train Loss: {train_loss:.4f}, Train RMSE: {train_rmse:.4f}, Train MAE: {train_mae:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}, Val RMSE:   {val_rmse:.4f}, Val MAE:   {val_mae:.4f}")
        print(f"  Test Loss:  {test_loss:.4f}, Test RMSE:  {test_rmse:.4f}, Test MAE:  {test_mae:.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-cuda', action='store_true', default=False, help='Disables CUDA training.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    parser.add_argument('--epochs', type=int, default=200, help='Number of epochs to train.')
    parser.add_argument('--lr', type=float, default=0.001, help='Initial learning rate.')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay (L2 loss on parameters).')
    parser.add_argument('--hidden', type=int, default=64, help='Number of hidden units.')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout rate (1 - keep probability).')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size.')
    parser.add_argument('--model', type=str, default='sgcn', choices=['sgcn', 'sgcnv2', 'sgat'], help='Model type.')
    parser.add_argument('--use_3d', action='store_true', default=False, help='Use 3D coordinates instead of 2D.')
    parser.add_argument('--datasets', type=str, default='all', choices=['all', 'bbbp', 'esol', 'freesolv'], help='Datasets to run.')
    
    args = parser.parse_args()
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed(args.seed)
    
    device = torch.device('cuda' if args.cuda else 'cpu')
    print(f"Using device: {device}")
    print(f"Model: {args.model}")
    print(f"Using {'3D' if args.use_3d else '2D'} coordinates")
    
    if args.datasets == 'all':
        datasets = ['bbbp', 'esol', 'freesolv']
    else:
        datasets = [args.datasets]
    
    all_results = {}
    for dataset in datasets:
        results = run_experiment(dataset, args, device)
        if results:
            all_results[dataset] = results
    
    print(f"\n{'='*60}")
    print("SUMMARY OF ALL RESULTS")
    print(f"{'='*60}")
    
    for dataset, results in all_results.items():
        print(f"\n{dataset.upper()}:")
        if results['task_type'] == 'classification':
            print(f"  Test Accuracy: {results['test_acc']:.4f}")
            print(f"  Test Loss:     {results['test_loss']:.4f}")
        else:
            print(f"  Test RMSE: {results['test_rmse']:.4f}")
            print(f"  Test MAE:  {results['test_mae']:.4f}")
            print(f"  Test Loss: {results['test_loss']:.4f}")
    
    return all_results


if __name__ == '__main__':
    main()
