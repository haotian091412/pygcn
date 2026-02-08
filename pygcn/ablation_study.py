from __future__ import division
from __future__ import print_function

import time
import argparse
import numpy as np
import copy
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from pygcn.utils import encode_onehot, accuracy, sparse_mx_to_torch_sparse_tensor
from pygcn.models import GCN

import scipy.sparse as sp


def load_data_with_options(path="./data/cora/", dataset="cora", add_self_loop=True, normalization='symmetric'):
    """
    Load citation network dataset with options for self-loop and normalization
    
    Args:
        path: data path
        dataset: dataset name
        add_self_loop: whether to add self-loop
        normalization: 'symmetric' (D^-0.5 A D^-0.5), 'left' (D^-1 A), or None
    """
    print(f'Loading {dataset} dataset... (self_loop={add_self_loop}, normalization={normalization})')

    idx_features_labels = np.genfromtxt("{}{}.content".format(path, dataset),
                                        dtype=np.dtype(str))
    features = sp.csr_matrix(idx_features_labels[:, 1:-1], dtype=np.float32)
    labels = encode_onehot(idx_features_labels[:, -1])

    # build graph
    idx = np.array(idx_features_labels[:, 0], dtype=np.int32)
    idx_map = {j: i for i, j in enumerate(idx)}
    edges_unordered = np.genfromtxt("{}{}.cites".format(path, dataset),
                                    dtype=np.int32)
    edges = np.array(list(map(idx_map.get, edges_unordered.flatten())),
                     dtype=np.int32).reshape(edges_unordered.shape)
    adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])),
                        shape=(labels.shape[0], labels.shape[0]),
                        dtype=np.float32)

    # build symmetric adjacency matrix
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)

    # Normalize features (row-normalize)
    features = normalize_left(features)

    # Add self-loop if specified
    if add_self_loop:
        adj = adj + sp.eye(adj.shape[0])

    # Apply normalization
    if normalization == 'symmetric':
        # D^-0.5 A D^-0.5 (symmetric normalization)
        adj = normalize_symmetric(adj)
    elif normalization == 'left':
        # D^-1 A (left normalization / random walk)
        adj = normalize_left(adj)
    elif normalization is None:
        pass  # No normalization
    else:
        raise ValueError(f"Unknown normalization: {normalization}")

    idx_train = range(140)
    idx_val = range(200, 500)
    idx_test = range(500, 1500)

    features = torch.FloatTensor(np.array(features.todense()))
    labels = torch.LongTensor(np.where(labels)[1])
    adj = sparse_mx_to_torch_sparse_tensor(adj)

    idx_train = torch.LongTensor(idx_train)
    idx_val = torch.LongTensor(idx_val)
    idx_test = torch.LongTensor(idx_test)

    return adj, features, labels, idx_train, idx_val, idx_test


def normalize_symmetric(mx):
    """Symmetric normalization: D^-0.5 A D^-0.5"""
    rowsum = np.array(mx.sum(1))
    r_inv_sqrt = np.power(rowsum, -0.5).flatten()
    r_inv_sqrt[np.isinf(r_inv_sqrt)] = 0.
    r_mat_inv_sqrt = sp.diags(r_inv_sqrt)
    return r_mat_inv_sqrt.dot(mx).dot(r_mat_inv_sqrt)


def normalize_left(mx):
    """Left normalization: D^-1 A"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def train_epoch(model, optimizer, features, adj, labels, idx_train, idx_val):
    """Train for one epoch"""
    model.train()
    optimizer.zero_grad()
    output = model(features, adj)
    loss_train = F.nll_loss(output[idx_train], labels[idx_train])
    acc_train = accuracy(output[idx_train], labels[idx_train])
    loss_train.backward()
    optimizer.step()

    # Validation
    model.eval()
    with torch.no_grad():
        output = model(features, adj)
        loss_val = F.nll_loss(output[idx_val], labels[idx_val])
        acc_val = accuracy(output[idx_val], labels[idx_val])

    return loss_train.item(), acc_train.item(), loss_val.item(), acc_val.item()


def test_model(model, features, adj, labels, idx_test):
    """Test the model"""
    model.eval()
    with torch.no_grad():
        output = model(features, adj)
        loss_test = F.nll_loss(output[idx_test], labels[idx_test])
        acc_test = accuracy(output[idx_test], labels[idx_test])
    return loss_test.item(), acc_test.item()


def run_experiment(config, seed=42):
    """
    Run a single experiment with given configuration
    
    Args:
        config: dict with keys - add_self_loop, normalization, epochs, lr, weight_decay, hidden, dropout
    Returns:
        dict with training history and final test results
    """
    # Set random seeds for reproducibility
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # Load data with specific configuration
    adj, features, labels, idx_train, idx_val, idx_test = load_data_with_options(
        add_self_loop=config['add_self_loop'],
        normalization=config['normalization']
    )

    # Move to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GCN(nfeat=features.shape[1],
                nhid=config['hidden'],
                nclass=labels.max().item() + 1,
                dropout=config['dropout']).to(device)
    
    adj = adj.to(device)
    features = features.to(device)
    labels = labels.to(device)
    idx_train = idx_train.to(device)
    idx_val = idx_val.to(device)
    idx_test = idx_test.to(device)

    optimizer = optim.Adam(model.parameters(),
                           lr=config['lr'],
                           weight_decay=config['weight_decay'])

    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }

    # Early stopping setup
    best_val_acc = 0
    best_model_state = None
    patience = 50
    patience_counter = 0

    # Training loop with tqdm
    pbar = tqdm(range(config['epochs']), desc=f"Training ({config['name']})")
    for epoch in pbar:
        loss_train, acc_train, loss_val, acc_val = train_epoch(
            model, optimizer, features, adj, labels, idx_train, idx_val
        )

        # Record history
        history['train_loss'].append(loss_train)
        history['train_acc'].append(acc_train)
        history['val_loss'].append(loss_val)
        history['val_acc'].append(acc_val)

        # Early stopping check
        if acc_val > best_val_acc:
            best_val_acc = acc_val
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        # Update progress bar
        pbar.set_postfix({
            'train_loss': f'{loss_train:.4f}',
            'train_acc': f'{acc_train:.4f}',
            'val_acc': f'{acc_val:.4f}',
            'best_val': f'{best_val_acc:.4f}'
        })

        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch + 1}")
            break

    # Load best model and test
    model.load_state_dict(best_model_state)
    loss_test, acc_test = test_model(model, features, adj, labels, idx_test)

    return {
        'history': history,
        'test_loss': loss_test,
        'test_acc': acc_test,
        'best_val_acc': best_val_acc,
        'final_epoch': len(history['train_loss'])
    }


def print_results_table(results):
    """Print results in a formatted table"""
    print("\n" + "="*80)
    print("消融实验结果汇总 (Ablation Study Results)")
    print("="*80)
    print(f"{'实验配置':<30} {'验证集准确率':<15} {'测试集准确率':<15} {'训练轮数':<10}")
    print("-"*80)
    
    for name, result in results.items():
        print(f"{name:<30} {result['best_val_acc']:<15.4f} {result['test_acc']:<15.4f} {result['final_epoch']:<10}")
    
    print("="*80)


def main():
    # Standard training configuration
    base_config = {
        'epochs': 200,
        'lr': 0.01,
        'weight_decay': 5e-4,
        'hidden': 16,
        'dropout': 0.5
    }

    # Define all experiments
    # 消融实验设计：
    # 1. Self-loop 消融：对比有/无 self-loop（都使用对称归一化）
    # 2. 归一化方式消融：对比对称归一化 vs 左归一化（都使用 self-loop）
    experiments = [
        {
            'name': 'Baseline (symmetric + self-loop)',
            'add_self_loop': True,
            'normalization': 'symmetric',
            **base_config
        },
        {
            'name': 'No self-loop (symmetric)',
            'add_self_loop': False,
            'normalization': 'symmetric',
            **base_config
        },
        {
            'name': 'Left normalization + self-loop',
            'add_self_loop': True,
            'normalization': 'left',
            **base_config
        },
    ]

    # Run all experiments
    results = {}
    for config in experiments:
        print(f"\n{'='*60}")
        print(f"开始实验: {config['name']}")
        print(f"{'='*60}")
        
        result = run_experiment(config)
        results[config['name']] = result
        
        print(f"\n实验完成: {config['name']}")
        print(f"  最佳验证集准确率: {result['best_val_acc']:.4f}")
        print(f"  测试集准确率: {result['test_acc']:.4f}")
        print(f"  实际训练轮数: {result['final_epoch']}")

    # Print summary table
    print_results_table(results)

    # Detailed analysis
    print("\n" + "="*80)
    print("详细分析 (Detailed Analysis)")
    print("="*80)

    baseline = results['Baseline (symmetric + self-loop)']
    no_self_loop = results['No self-loop (symmetric)']
    left_norm = results['Left normalization + self-loop']

    print("\n1. Self-loop 消融分析:")
    print(f"   - 有 self-loop (baseline):     测试准确率 = {baseline['test_acc']:.4f}")
    print(f"   - 无 self-loop:                测试准确率 = {no_self_loop['test_acc']:.4f}")
    print(f"   - 差异:                        {baseline['test_acc'] - no_self_loop['test_acc']:+.4f}")
    
    if baseline['test_acc'] > no_self_loop['test_acc']:
        print("   → 结论: 添加 self-loop 提升了模型性能")
    else:
        print("   → 结论: 移除 self-loop 反而提升了模型性能")

    print("\n2. 归一化方式消融分析:")
    print(f"   - 对称归一化 (D^-0.5 A D^-0.5): 测试准确率 = {baseline['test_acc']:.4f}")
    print(f"   - 左归一化 (D^-1 A):           测试准确率 = {left_norm['test_acc']:.4f}")
    print(f"   - 差异:                        {baseline['test_acc'] - left_norm['test_acc']:+.4f}")
    
    if baseline['test_acc'] > left_norm['test_acc']:
        print("   → 结论: 对称归一化效果更好")
    else:
        print("   → 结论: 左归一化效果更好")

    print("\n3. 训练曲线对比:")
    print(f"   - Baseline 最终训练准确率:     {baseline['history']['train_acc'][-1]:.4f}")
    print(f"   - Baseline 最终验证准确率:     {baseline['history']['val_acc'][-1]:.4f}")
    print(f"   - No self-loop 最终训练准确率: {no_self_loop['history']['train_acc'][-1]:.4f}")
    print(f"   - No self-loop 最终验证准确率: {no_self_loop['history']['val_acc'][-1]:.4f}")
    print(f"   - Left norm 最终训练准确率:    {left_norm['history']['train_acc'][-1]:.4f}")
    print(f"   - Left norm 最终验证准确率:    {left_norm['history']['val_acc'][-1]:.4f}")

    # Save results for plotting
    import pickle
    with open('ablation_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("\n结果已保存到 ablation_results.pkl")

    return results


if __name__ == '__main__':
    results = main()
