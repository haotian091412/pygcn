from __future__ import division
from __future__ import print_function

import time
import argparse
import numpy as np
import json
import os

import torch
import torch.nn.functional as F
import torch.optim as optim

from pygcn.utils import load_data, accuracy
from pygcn.models import GCN

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import rcParams

rcParams['font.family'] = 'serif'
rcParams['font.size'] = 12
rcParams['axes.linewidth'] = 1.2

parser = argparse.ArgumentParser()
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='Disables CUDA training.')
parser.add_argument('--seed', type=int, default=42, help='Random seed.')
parser.add_argument('--epochs', type=int, default=200,
                    help='Number of epochs to train.')
parser.add_argument('--lr', type=float, default=0.01,
                    help='Initial learning rate.')
parser.add_argument('--weight_decay', type=float, default=5e-4,
                    help='Weight decay (L2 loss on parameters).')
parser.add_argument('--hidden', type=int, default=16,
                    help='Number of hidden units.')
parser.add_argument('--dropout', type=float, default=0.5,
                    help='Dropout rate (1 - keep probability).')

args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()

OPTIMIZERS = {
    'Adam': lambda params: optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay),
    'SGD': lambda params: optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay),
    'RMSprop': lambda params: optim.RMSprop(params, lr=args.lr, weight_decay=args.weight_decay),
    'Adagrad': lambda params: optim.Adagrad(params, lr=args.lr, weight_decay=args.weight_decay),
    'AdamW': lambda params: optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
}

def setup_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.cuda:
        torch.cuda.manual_seed(seed)

def train_epoch(model, optimizer, features, adj, labels, idx_train, idx_val):
    t = time.time()
    model.train()
    optimizer.zero_grad()
    output = model(features, adj)
    loss_train = F.nll_loss(output[idx_train], labels[idx_train])
    acc_train = accuracy(output[idx_train], labels[idx_train])
    loss_train.backward()
    optimizer.step()

    model.eval()
    output = model(features, adj)
    loss_val = F.nll_loss(output[idx_val], labels[idx_val])
    acc_val = accuracy(output[idx_val], labels[idx_val])
    
    epoch_time = time.time() - t
    return loss_train.item(), acc_train.item(), loss_val.item(), acc_val.item(), epoch_time

def test_model(model, features, adj, labels, idx_test):
    model.eval()
    output = model(features, adj)
    loss_test = F.nll_loss(output[idx_test], labels[idx_test])
    acc_test = accuracy(output[idx_test], labels[idx_test])
    return loss_test.item(), acc_test.item()

def run_experiment(optimizer_name, optimizer_fn, adj, features, labels, idx_train, idx_val, idx_test):
    print(f"\n{'='*60}")
    print(f"Training with {optimizer_name}")
    print(f"{'='*60}")
    
    setup_seed(args.seed)
    
    model = GCN(nfeat=features.shape[1],
                nhid=args.hidden,
                nclass=labels.max().item() + 1,
                dropout=args.dropout)
    optimizer = optimizer_fn(model.parameters())
    
    if args.cuda:
        model.cuda()
    
    history = {
        'loss_train': [],
        'acc_train': [],
        'loss_val': [],
        'acc_val': [],
        'epoch_time': []
    }
    
    t_total = time.time()
    for epoch in range(args.epochs):
        lt, at, lv, av, et = train_epoch(model, optimizer, features, adj, labels, idx_train, idx_val)
        history['loss_train'].append(lt)
        history['acc_train'].append(at)
        history['loss_val'].append(lv)
        history['acc_val'].append(av)
        history['epoch_time'].append(et)
        
        if (epoch + 1) % 20 == 0:
            print(f'{optimizer_name} - Epoch: {epoch+1:04d}, loss_train: {lt:.4f}, acc_train: {at:.4f}, '
                  f'loss_val: {lv:.4f}, acc_val: {av:.4f}')
    
    total_time = time.time() - t_total
    test_loss, test_acc = test_model(model, features, adj, labels, idx_test)
    
    print(f"\n{optimizer_name} Results:")
    print(f"  Total Training Time: {total_time:.4f}s")
    print(f"  Average Epoch Time: {np.mean(history['epoch_time']):.4f}s")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")
    
    results = {
        'optimizer': optimizer_name,
        'history': history,
        'total_time': total_time,
        'avg_epoch_time': np.mean(history['epoch_time']),
        'test_loss': test_loss,
        'test_acc': test_acc,
        'final_train_loss': history['loss_train'][-1],
        'final_val_loss': history['loss_val'][-1],
        'best_val_acc': max(history['acc_val']),
        'best_val_epoch': np.argmax(history['acc_val']) + 1
    }
    
    return results

def create_visualizations(all_results, save_dir='experiment_results'):
    os.makedirs(save_dir, exist_ok=True)
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    color_map = {opt: colors[i] for i, opt in enumerate(OPTIMIZERS.keys())}
    
    fig = plt.figure(figsize=(20, 16))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    ax1 = fig.add_subplot(gs[0, 0])
    for opt_name, results in all_results.items():
        ax1.plot(results['history']['loss_train'], label=opt_name, color=color_map[opt_name], linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Training Loss', fontsize=12, fontweight='bold')
    ax1.set_title('(a) Training Loss Curves', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    ax2 = fig.add_subplot(gs[0, 1])
    for opt_name, results in all_results.items():
        ax2.plot(results['history']['loss_val'], label=opt_name, color=color_map[opt_name], linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Validation Loss', fontsize=12, fontweight='bold')
    ax2.set_title('(b) Validation Loss Curves', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    ax3 = fig.add_subplot(gs[0, 2])
    for opt_name, results in all_results.items():
        ax3.plot(results['history']['acc_train'], label=opt_name, color=color_map[opt_name], linewidth=2)
    ax3.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Training Accuracy', fontsize=12, fontweight='bold')
    ax3.set_title('(c) Training Accuracy Curves', fontsize=14, fontweight='bold')
    ax3.legend(loc='lower right', fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    ax4 = fig.add_subplot(gs[1, 0])
    for opt_name, results in all_results.items():
        ax4.plot(results['history']['acc_val'], label=opt_name, color=color_map[opt_name], linewidth=2)
    ax4.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Validation Accuracy', fontsize=12, fontweight='bold')
    ax4.set_title('(d) Validation Accuracy Curves', fontsize=14, fontweight='bold')
    ax4.legend(loc='lower right', fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    ax5 = fig.add_subplot(gs[1, 1])
    opt_names = list(all_results.keys())
    test_accs = [all_results[opt]['test_acc'] for opt in opt_names]
    bars = ax5.bar(opt_names, test_accs, color=[color_map[opt] for opt in opt_names], edgecolor='black', linewidth=1.5)
    ax5.set_ylabel('Test Accuracy', fontsize=12, fontweight='bold')
    ax5.set_title('(e) Final Test Accuracy Comparison', fontsize=14, fontweight='bold')
    ax5.tick_params(axis='x', rotation=45)
    for bar, acc in zip(bars, test_accs):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
                f'{acc:.4f}', ha='center', va='bottom', fontsize=10)
    ax5.set_ylim([min(test_accs) - 0.05, max(test_accs) + 0.02])
    
    ax6 = fig.add_subplot(gs[1, 2])
    total_times = [all_results[opt]['total_time'] for opt in opt_names]
    bars = ax6.bar(opt_names, total_times, color=[color_map[opt] for opt in opt_names], edgecolor='black', linewidth=1.5)
    ax6.set_ylabel('Total Training Time (s)', fontsize=12, fontweight='bold')
    ax6.set_title('(f) Total Training Time Comparison', fontsize=14, fontweight='bold')
    ax6.tick_params(axis='x', rotation=45)
    for bar, t in zip(bars, total_times):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                f'{t:.2f}s', ha='center', va='bottom', fontsize=10)
    
    ax7 = fig.add_subplot(gs[2, 0])
    x = [all_results[opt]['total_time'] for opt in opt_names]
    y = [all_results[opt]['test_acc'] for opt in opt_names]
    sc = ax7.scatter(x, y, s=200, c=[color_map[opt] for opt in opt_names], 
                     edgecolor='black', linewidth=2, zorder=5)
    for i, opt in enumerate(opt_names):
        ax7.annotate(opt, (x[i], y[i]), xytext=(5, 5), textcoords='offset points', 
                    fontsize=9, fontweight='bold')
    ax7.set_xlabel('Total Training Time (s)', fontsize=12, fontweight='bold')
    ax7.set_ylabel('Test Accuracy', fontsize=12, fontweight='bold')
    ax7.set_title('(g) Time vs Accuracy Trade-off', fontsize=14, fontweight='bold')
    ax7.grid(True, alpha=0.3)
    
    ax8 = fig.add_subplot(gs[2, 1])
    convergence = []
    for opt in opt_names:
        losses = all_results[opt]['history']['loss_train']
        conv_epoch = next((i+1 for i, l in enumerate(losses) if l < losses[-1] * 1.05), len(losses))
        convergence.append(conv_epoch)
    bars = ax8.bar(opt_names, convergence, color=[color_map[opt] for opt in opt_names], edgecolor='black', linewidth=1.5)
    ax8.set_ylabel('Convergence Epoch', fontsize=12, fontweight='bold')
    ax8.set_title('(h) Convergence Speed (Early Stop)', fontsize=14, fontweight='bold')
    ax8.tick_params(axis='x', rotation=45)
    for bar, c in zip(bars, convergence):
        ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{c}', ha='center', va='bottom', fontsize=10)
    
    ax9 = fig.add_subplot(gs[2, 2])
    metrics = ['Final Train', 'Val Acc', 'Test Acc']
    x_pos = np.arange(len(metrics))
    width = 0.15
    for i, opt in enumerate(opt_names):
        vals = [all_results[opt]['final_train_loss'], 
                all_results[opt]['best_val_acc'],
                all_results[opt]['test_acc']]
        vals_norm = [vals[0]/max([all_results[o]['final_train_loss'] for o in opt_names]),
                     vals[1], vals[2]]
        ax9.bar(x_pos + i*width, vals_norm, width, label=opt, color=color_map[opt], alpha=0.8)
    ax9.set_xticks(x_pos + width*2)
    ax9.set_xticklabels(metrics, rotation=0)
    ax9.set_ylabel('Normalized Value', fontsize=12, fontweight='bold')
    ax9.set_title('(i) Multi-metric Comparison (Normalized)', fontsize=14, fontweight='bold')
    ax9.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/all_models_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\nSaved comprehensive visualization to {save_dir}/all_models_comparison.png")
    
    return all_results

def rank_optimizers(all_results):
    print("\n" + "="*80)
    print("OPTIMIZER RANKING AND ANALYSIS")
    print("="*80)
    
    opt_names = list(all_results.keys())
    scores = {}
    
    print("\nRaw Metrics:")
    print(f"{'Optimizer':<12} {'Test Acc':<10} {'Train Time':<12} {'Best Val Acc':<14} {'Val@Best':<10}")
    print("-"*60)
    for opt in opt_names:
        r = all_results[opt]
        print(f"{opt:<12} {r['test_acc']:<10.4f} {r['total_time']:<12.4f} {r['best_val_acc']:<14.4f} {r['best_val_epoch']:<10}")
    
    test_accs = [all_results[opt]['test_acc'] for opt in opt_names]
    times = [all_results[opt]['total_time'] for opt in opt_names]
    best_accs = [all_results[opt]['best_val_acc'] for opt in opt_names]
    
    for opt in opt_names:
        acc_score = (all_results[opt]['test_acc'] - min(test_accs)) / (max(test_accs) - min(test_accs) + 1e-8)
        time_score = 1 - (all_results[opt]['total_time'] - min(times)) / (max(times) - min(times) + 1e-8)
        val_score = (all_results[opt]['best_val_acc'] - min(best_accs)) / (max(best_accs) - min(best_accs) + 1e-8)
        
        total_score = 0.5 * acc_score + 0.3 * time_score + 0.2 * val_score
        scores[opt] = {
            'acc_score': acc_score,
            'time_score': time_score,
            'val_score': val_score,
            'total_score': total_score
        }
    
    ranked = sorted(scores.items(), key=lambda x: x[1]['total_score'], reverse=True)
    
    print("\n\nNormalized Scores (higher is better):")
    print(f"{'Rank':<6} {'Optimizer':<12} {'Accuracy':<10} {'Speed':<10} {'Val Peak':<10} {'Overall':<10}")
    print("-"*60)
    for i, (opt, s) in enumerate(ranked):
        print(f"{i+1:<6} {opt:<12} {s['acc_score']:<10.3f} {s['time_score']:<10.3f} {s['val_score']:<10.3f} {s['total_score']:<10.3f}")
    
    print(f"\n\n{'='*80}")
    print(f"RECOMMENDATION: {ranked[0][0]} is the BEST optimizer!")
    print(f"{'='*80}")
    print(f"\nReasons:")
    print(f"  1. Test Accuracy: {all_results[ranked[0][0]]['test_acc']:.4f} " +
          f"({('+' if all_results[ranked[0][0]]['test_acc'] > np.mean(test_accs) else '-')})")
    print(f"  2. Training Time: {all_results[ranked[0][0]]['total_time']:.4f}s " +
          f"({('+' if all_results[ranked[0][0]]['total_time'] < np.mean(times) else '-')})")
    print(f"  3. Best Validation Accuracy: {all_results[ranked[0][0]]['best_val_acc']:.4f} " +
          f"(achieved at epoch {all_results[ranked[0][0]]['best_val_epoch']})")
    
    return ranked

if __name__ == '__main__':
    save_dir = 'experiment_results'
    os.makedirs(save_dir, exist_ok=True)
    
    adj, features, labels, idx_train, idx_val, idx_test = load_data(path="data/cora/")
    
    if args.cuda:
        features = features.cuda()
        adj = adj.cuda()
        labels = labels.cuda()
        idx_train = idx_train.cuda()
        idx_val = idx_val.cuda()
        idx_test = idx_test.cuda()
    
    all_results = {}
    for opt_name, opt_fn in OPTIMIZERS.items():
        results = run_experiment(opt_name, opt_fn, adj, features, labels, idx_train, idx_val, idx_test)
        all_results[opt_name] = results
    
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return super(NumpyEncoder, self).default(obj)

    with open(f'{save_dir}/all_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, cls=NumpyEncoder)
    
    create_visualizations(all_results, save_dir)
    
    rankings = rank_optimizers(all_results)
    
    print("\n\nExperiment completed successfully!")
    print("Check 'experiment_results/' directory for visualizations.")
