from __future__ import division
from __future__ import print_function

import time
import argparse
import numpy as np
import json
import os
import sys

import torch
import torch.nn.functional as F
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pygcn.utils import load_data, accuracy
from pygcn.models import GCN

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams['font.family'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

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
parser.add_argument('--output_dir', type=str, default='./optimizer_results',
                    help='Directory to save results.')

args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()

os.makedirs(args.output_dir, exist_ok=True)

OPTIMIZERS = {
    'Adam': lambda params, lr, wd: optim.Adam(params, lr=lr, weight_decay=wd),
    'SGD': lambda params, lr, wd: optim.SGD(params, lr=lr, weight_decay=wd, momentum=0.9),
    'RMSprop': lambda params, lr, wd: optim.RMSprop(params, lr=lr, weight_decay=wd),
    'Adagrad': lambda params, lr, wd: optim.Adagrad(params, lr=lr, lr_decay=0, weight_decay=wd),
    'AdamW': lambda params, lr, wd: optim.AdamW(params, lr=lr, weight_decay=wd),
}

OPTIMIZER_COLORS = {
    'Adam': '#1f77b4',
    'SGD': '#ff7f0e', 
    'RMSprop': '#2ca02c',
    'Adagrad': '#d62728',
    'AdamW': '#9467bd',
}

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.cuda:
        torch.cuda.manual_seed(seed)

def get_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, '..', 'data', 'cora', '')
    adj, features, labels, idx_train, idx_val, idx_test = load_data(path=data_path)
    if args.cuda:
        features = features.cuda()
        adj = adj.cuda()
        labels = labels.cuda()
        idx_train = idx_train.cuda()
        idx_val = idx_val.cuda()
        idx_test = idx_test.cuda()
    return adj, features, labels, idx_train, idx_val, idx_test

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

def run_experiment(optimizer_name, adj, features, labels, idx_train, idx_val, idx_test, nclass):
    print(f"\n{'='*60}")
    print(f"Training with {optimizer_name} optimizer")
    print('='*60)
    
    set_seed(args.seed)
    
    model = GCN(nfeat=features.shape[1],
                nhid=args.hidden,
                nclass=nclass,
                dropout=args.dropout)
    
    if args.cuda:
        model.cuda()
    
    optimizer = OPTIMIZERS[optimizer_name](
        model.parameters(), 
        lr=args.lr, 
        wd=args.weight_decay
    )
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'epoch_time': []
    }
    
    total_time = time.time()
    
    for epoch in range(args.epochs):
        loss_train, acc_train, loss_val, acc_val, epoch_time = train_epoch(
            model, optimizer, features, adj, labels, idx_train, idx_val
        )
        
        history['train_loss'].append(loss_train)
        history['train_acc'].append(acc_train)
        history['val_loss'].append(loss_val)
        history['val_acc'].append(acc_val)
        history['epoch_time'].append(epoch_time)
        
        if (epoch + 1) % 20 == 0:
            print(f'Epoch: {epoch+1:04d} | '
                  f'Loss: {loss_train:.4f} | '
                  f'Acc: {acc_train:.4f} | '
                  f'Val Loss: {loss_val:.4f} | '
                  f'Val Acc: {acc_val:.4f}')
    
    total_time = time.time() - total_time
    test_loss, test_acc = test_model(model, features, adj, labels, idx_test)
    
    print(f"\n{optimizer_name} Results:")
    print(f"  Total training time: {total_time:.2f}s")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")
    
    return {
        'history': history,
        'total_time': total_time,
        'test_loss': test_loss,
        'test_acc': test_acc,
        'final_train_loss': history['train_loss'][-1],
        'final_val_loss': history['val_loss'][-1],
        'best_val_acc': max(history['val_acc']),
        'best_val_epoch': history['val_acc'].index(max(history['val_acc'])) + 1
    }

def visualize_results(all_results):
    fig = plt.figure(figsize=(20, 16))
    gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])
    ax7 = fig.add_subplot(gs[2, :2])
    ax8 = fig.add_subplot(gs[2, 2])
    
    epochs = range(1, args.epochs + 1)
    
    for opt_name, results in all_results.items():
        color = OPTIMIZER_COLORS[opt_name]
        history = results['history']
        
        ax1.plot(epochs, history['train_loss'], color=color, label=opt_name, linewidth=2)
        ax2.plot(epochs, history['val_loss'], color=color, label=opt_name, linewidth=2)
        ax3.plot(epochs, history['train_acc'], color=color, label=opt_name, linewidth=2)
        ax4.plot(epochs, history['val_acc'], color=color, label=opt_name, linewidth=2)
        ax5.plot(epochs, history['epoch_time'], color=color, label=opt_name, linewidth=2, alpha=0.7)
        
        ax6.plot(epochs, history['val_loss'], color=color, label=opt_name, linewidth=2)
        ax6.fill_between(epochs, 0, history['val_loss'], color=color, alpha=0.1)
    
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Training Loss', fontsize=12)
    ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.set_xlim(1, args.epochs)
    
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Loss', fontsize=12)
    ax2.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.set_xlim(1, args.epochs)
    
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Training Accuracy', fontsize=12)
    ax3.set_title('Training Accuracy Comparison', fontsize=14, fontweight='bold')
    ax3.legend(loc='lower right')
    ax3.set_xlim(1, args.epochs)
    
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Validation Accuracy', fontsize=12)
    ax4.set_title('Validation Accuracy Comparison', fontsize=14, fontweight='bold')
    ax4.legend(loc='lower right')
    ax4.set_xlim(1, args.epochs)
    
    ax5.set_xlabel('Epoch', fontsize=12)
    ax5.set_ylabel('Time (s)', fontsize=12)
    ax5.set_title('Epoch Training Time', fontsize=14, fontweight='bold')
    ax5.legend(loc='upper right')
    
    ax6.set_xlabel('Epoch', fontsize=12)
    ax6.set_ylabel('Validation Loss', fontsize=12)
    ax6.set_title('Validation Loss (Area Fill)', fontsize=14, fontweight='bold')
    ax6.legend(loc='upper right')
    
    metrics = ['Test Acc', 'Best Val Acc', 'Test Loss', 'Final Val Loss']
    x = np.arange(len(metrics))
    width = 0.15
    multiplier = 0
    
    for opt_name, results in all_results.items():
        color = OPTIMIZER_COLORS[opt_name]
        values = [
            results['test_acc'],
            results['best_val_acc'],
            results['test_loss'],
            results['final_val_loss']
        ]
        offset = width * multiplier
        rects = ax7.bar(x + offset, values, width, label=opt_name, color=color, alpha=0.8)
        multiplier += 1
    
    ax7.set_xlabel('Metrics', fontsize=12)
    ax7.set_ylabel('Value', fontsize=12)
    ax7.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
    ax7.set_xticks(x + width * 2)
    ax7.set_xticklabels(metrics)
    ax7.legend(loc='upper right')
    ax7.set_ylim(0, 1.1)
    
    opt_names = list(all_results.keys())
    total_times = [all_results[opt]['total_time'] for opt in opt_names]
    colors = [OPTIMIZER_COLORS[opt] for opt in opt_names]
    
    bars = ax8.barh(opt_names, total_times, color=colors, alpha=0.8)
    ax8.set_xlabel('Time (seconds)', fontsize=12)
    ax8.set_title('Total Training Time', fontsize=14, fontweight='bold')
    
    for bar, time_val in zip(bars, total_times):
        ax8.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{time_val:.2f}s', va='center', fontsize=10)
    
    fig.suptitle('GCN Optimizer Comparison Experiment Results', fontsize=18, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    save_path = os.path.join(args.output_dir, 'optimizer_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\nVisualization saved to: {save_path}")
    
    return fig

def create_detailed_comparison(all_results):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    epochs = range(1, args.epochs + 1)
    
    for opt_name, results in all_results.items():
        color = OPTIMIZER_COLORS[opt_name]
        history = results['history']
        
        axes[0, 0].semilogy(epochs, history['train_loss'], color=color, 
                           label=opt_name, linewidth=2)
        axes[0, 1].semilogy(epochs, history['val_loss'], color=color, 
                           label=opt_name, linewidth=2)
    
    for opt_name, results in all_results.items():
        color = OPTIMIZER_COLORS[opt_name]
        history = results['history']
        
        window = 10
        val_loss_smooth = np.convolve(history['val_loss'], 
                                      np.ones(window)/window, mode='valid')
        axes[1, 0].plot(range(window, args.epochs + 1), val_loss_smooth, 
                       color=color, label=opt_name, linewidth=2)
    
    convergence_data = {}
    for opt_name, results in all_results.items():
        history = results['history']
        min_loss = min(history['val_loss'])
        convergence_epoch = history['val_loss'].index(min_loss) + 1
        convergence_data[opt_name] = (convergence_epoch, min_loss)
    
    opt_names = list(convergence_data.keys())
    conv_epochs = [convergence_data[opt][0] for opt in opt_names]
    colors = [OPTIMIZER_COLORS[opt] for opt in opt_names]
    
    bars = axes[1, 1].bar(opt_names, conv_epochs, color=colors, alpha=0.8)
    axes[1, 1].set_ylabel('Epoch', fontsize=12)
    axes[1, 1].set_title('Convergence Speed (Epoch to Best Val Loss)', 
                         fontsize=14, fontweight='bold')
    
    for bar, epoch in zip(bars, conv_epochs):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{epoch}', ha='center', fontsize=10)
    
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Training Loss (log scale)', fontsize=12)
    axes[0, 0].set_title('Training Loss (Log Scale)', fontsize=14, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Validation Loss (log scale)', fontsize=12)
    axes[0, 1].set_title('Validation Loss (Log Scale)', fontsize=14, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Validation Loss (Smoothed)', fontsize=12)
    axes[1, 0].set_title(f'Validation Loss (Moving Average, window={window})', 
                         fontsize=14, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    fig.suptitle('Detailed Optimizer Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(args.output_dir, 'detailed_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Detailed comparison saved to: {save_path}")
    
    return fig

def print_summary_table(all_results):
    print("\n" + "="*80)
    print("OPTIMIZER COMPARISON SUMMARY")
    print("="*80)
    print(f"{'Optimizer':<12} {'Test Acc':>10} {'Val Acc':>10} {'Test Loss':>10} "
          f"{'Time(s)':>10} {'Best Epoch':>12}")
    print("-"*80)
    
    sorted_results = sorted(all_results.items(), 
                           key=lambda x: x[1]['test_acc'], reverse=True)
    
    for opt_name, results in sorted_results:
        print(f"{opt_name:<12} {results['test_acc']:>10.4f} "
              f"{results['best_val_acc']:>10.4f} {results['test_loss']:>10.4f} "
              f"{results['total_time']:>10.2f} {results['best_val_epoch']:>12}")
    
    print("="*80)
    
    best_optimizer = sorted_results[0][0]
    best_results = sorted_results[0][1]
    
    print(f"\n🏆 BEST OPTIMIZER: {best_optimizer}")
    print(f"   - Test Accuracy: {best_results['test_acc']:.4f}")
    print(f"   - Test Loss: {best_results['test_loss']:.4f}")
    print(f"   - Training Time: {best_results['total_time']:.2f}s")
    print(f"   - Best Validation Epoch: {best_results['best_val_epoch']}")
    
    return best_optimizer

def save_results_json(all_results):
    json_results = {}
    for opt_name, results in all_results.items():
        json_results[opt_name] = {
            'test_accuracy': results['test_acc'],
            'test_loss': results['test_loss'],
            'best_val_accuracy': results['best_val_acc'],
            'best_val_epoch': results['best_val_epoch'],
            'total_training_time': results['total_time'],
            'final_train_loss': results['final_train_loss'],
            'final_val_loss': results['final_val_loss'],
            'avg_epoch_time': np.mean(results['history']['epoch_time'])
        }
    
    save_path = os.path.join(args.output_dir, 'results.json')
    with open(save_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"\nResults saved to: {save_path}")

def main():
    print("="*60)
    print("GCN Optimizer Comparison Experiment")
    print("="*60)
    print(f"Epochs: {args.epochs}")
    print(f"Learning Rate: {args.lr}")
    print(f"Weight Decay: {args.weight_decay}")
    print(f"Hidden Units: {args.hidden}")
    print(f"Dropout: {args.dropout}")
    print(f"CUDA: {args.cuda}")
    print(f"Optimizers to test: {list(OPTIMIZERS.keys())}")
    
    set_seed(args.seed)
    adj, features, labels, idx_train, idx_val, idx_test = get_data()
    nclass = labels.max().item() + 1
    
    print(f"\nDataset: Cora")
    print(f"Number of nodes: {features.shape[0]}")
    print(f"Number of features: {features.shape[1]}")
    print(f"Number of classes: {nclass}")
    
    all_results = {}
    
    for optimizer_name in OPTIMIZERS.keys():
        results = run_experiment(
            optimizer_name, adj, features, labels,
            idx_train, idx_val, idx_test, nclass
        )
        all_results[optimizer_name] = results
    
    visualize_results(all_results)
    create_detailed_comparison(all_results)
    best_optimizer = print_summary_table(all_results)
    save_results_json(all_results)
    
    print("\n" + "="*60)
    print("Experiment completed successfully!")
    print("="*60)

if __name__ == '__main__':
    main()
