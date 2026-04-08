import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['figure.figsize'] = (16, 12)

# Colors for different optimizers
COLORS = {
    'adam': '#1f77b4',
    'sgd': '#ff7f0e',
    'rmsprop': '#2ca02c',
    'adagrad': '#d62728',
    'adadelta': '#9467bd'
}

MARKERS = {
    'adam': 'o',
    'sgd': 's',
    'rmsprop': '^',
    'adagrad': 'v',
    'adadelta': 'D'
}


def load_results(results_dir='./results'):
    """Load all results from the results directory."""
    results = {}
    if not os.path.exists(results_dir):
        return results
    
    for filename in os.listdir(results_dir):
        if filename.endswith('_results.json'):
            filepath = os.path.join(results_dir, filename)
            with open(filepath, 'r') as f:
                data = json.load(f)
                optimizer = data['optimizer']
                results[optimizer] = data
    
    return results


def plot_training_curves(results, save_path='./results/training_curves.png'):
    """Plot training and validation loss/accuracy curves."""
    if not results:
        print("No results to plot.")
        return
    
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig)
    
    # Plot 1: Training Loss
    ax1 = fig.add_subplot(gs[0, 0])
    for optimizer, data in results.items():
        epochs = range(1, len(data['loss_train']) + 1)
        ax1.plot(epochs, data['loss_train'], 
                 color=COLORS.get(optimizer, '#1f77b4'),
                 marker=MARKERS.get(optimizer, 'o'),
                 markevery=10,
                 linewidth=2,
                 label=optimizer.upper())
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training Loss')
    ax1.set_title('Training Loss vs. Epoch')
    ax1.legend()
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Validation Loss
    ax2 = fig.add_subplot(gs[0, 1])
    for optimizer, data in results.items():
        epochs = range(1, len(data['loss_val']) + 1)
        ax2.plot(epochs, data['loss_val'], 
                 color=COLORS.get(optimizer, '#1f77b4'),
                 marker=MARKERS.get(optimizer, 'o'),
                 markevery=10,
                 linewidth=2,
                 label=optimizer.upper())
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Validation Loss')
    ax2.set_title('Validation Loss vs. Epoch')
    ax2.legend()
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Training Accuracy
    ax3 = fig.add_subplot(gs[1, 0])
    for optimizer, data in results.items():
        epochs = range(1, len(data['acc_train']) + 1)
        ax3.plot(epochs, data['acc_train'], 
                 color=COLORS.get(optimizer, '#1f77b4'),
                 marker=MARKERS.get(optimizer, 'o'),
                 markevery=10,
                 linewidth=2,
                 label=optimizer.upper())
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Training Accuracy')
    ax3.set_title('Training Accuracy vs. Epoch')
    ax3.legend()
    ax3.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Validation Accuracy
    ax4 = fig.add_subplot(gs[1, 1])
    for optimizer, data in results.items():
        epochs = range(1, len(data['acc_val']) + 1)
        ax4.plot(epochs, data['acc_val'], 
                 color=COLORS.get(optimizer, '#1f77b4'),
                 marker=MARKERS.get(optimizer, 'o'),
                 markevery=10,
                 linewidth=2,
                 label=optimizer.upper())
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Validation Accuracy')
    ax4.set_title('Validation Accuracy vs. Epoch')
    ax4.legend()
    ax4.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training curves saved to {save_path}")
    plt.close()


def plot_comparison_metrics(results, save_path='./results/comparison_metrics.png'):
    """Plot comparison of key metrics across optimizers."""
    if not results:
        print("No results to plot.")
        return
    
    optimizers = list(results.keys())
    n_optimizers = len(optimizers)
    
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig)
    
    # Extract metrics
    test_accs = [results[opt]['test_acc'] for opt in optimizers]
    test_losses = [results[opt]['test_loss'] for opt in optimizers]
    total_times = [results[opt]['total_time'] for opt in optimizers]
    avg_epoch_times = [np.mean(results[opt]['epoch_time']) for opt in optimizers]
    
    colors = [COLORS.get(opt, '#1f77b4') for opt in optimizers]
    
    # Plot 1: Test Accuracy
    ax1 = fig.add_subplot(gs[0, 0])
    bars1 = ax1.bar(optimizers, test_accs, color=colors, alpha=0.7)
    ax1.set_xlabel('Optimizer')
    ax1.set_ylabel('Test Accuracy')
    ax1.set_title('Test Accuracy Comparison')
    ax1.set_ylim([min(test_accs) * 0.9, max(test_accs) * 1.05])
    for bar, acc in zip(bars1, test_accs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{acc:.4f}', ha='center', va='bottom', fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Test Loss
    ax2 = fig.add_subplot(gs[0, 1])
    bars2 = ax2.bar(optimizers, test_losses, color=colors, alpha=0.7)
    ax2.set_xlabel('Optimizer')
    ax2.set_ylabel('Test Loss')
    ax2.set_title('Test Loss Comparison')
    ax2.set_ylim([0, max(test_losses) * 1.1])
    for bar, loss in zip(bars2, test_losses):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{loss:.4f}', ha='center', va='bottom', fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Total Training Time
    ax3 = fig.add_subplot(gs[1, 0])
    bars3 = ax3.bar(optimizers, total_times, color=colors, alpha=0.7)
    ax3.set_xlabel('Optimizer')
    ax3.set_ylabel('Total Time (seconds)')
    ax3.set_title('Total Training Time Comparison')
    ax3.set_ylim([0, max(total_times) * 1.1])
    for bar, time_val in zip(bars3, total_times):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{time_val:.2f}s', ha='center', va='bottom', fontsize=11)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Average Epoch Time
    ax4 = fig.add_subplot(gs[1, 1])
    bars4 = ax4.bar(optimizers, avg_epoch_times, color=colors, alpha=0.7)
    ax4.set_xlabel('Optimizer')
    ax4.set_ylabel('Average Epoch Time (seconds)')
    ax4.set_title('Average Epoch Time Comparison')
    ax4.set_ylim([0, max(avg_epoch_times) * 1.1])
    for bar, time_val in zip(bars4, avg_epoch_times):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{time_val:.4f}s', ha='center', va='bottom', fontsize=11)
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Comparison metrics saved to {save_path}")
    plt.close()


def plot_convergence_analysis(results, save_path='./results/convergence_analysis.png'):
    """Plot convergence analysis - how quickly each optimizer converges."""
    if not results:
        print("No results to plot.")
        return
    
    fig = plt.figure(figsize=(16, 8))
    gs = gridspec.GridSpec(1, 2, figure=fig)
    
    # Find convergence point (when validation loss stops improving significantly)
    def find_convergence_epoch(losses, patience=20, threshold=0.001):
        """Find epoch where model converges."""
        min_loss = float('inf')
        epochs_without_improvement = 0
        
        for i, loss in enumerate(losses):
            if loss < min_loss - threshold:
                min_loss = loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            
            if epochs_without_improvement >= patience:
                return i + 1  # Return epoch number (1-indexed)
        
        return len(losses)  # If never converges within patience
    
    # Plot 1: Convergence Speed
    ax1 = fig.add_subplot(gs[0, 0])
    optimizers = list(results.keys())
    convergence_epochs = []
    colors = [COLORS.get(opt, '#1f77b4') for opt in optimizers]
    
    for optimizer in optimizers:
        data = results[optimizer]
        conv_epoch = find_convergence_epoch(data['loss_val'])
        convergence_epochs.append(conv_epoch)
    
    bars = ax1.bar(optimizers, convergence_epochs, color=colors, alpha=0.7)
    ax1.set_xlabel('Optimizer')
    ax1.set_ylabel('Convergence Epoch')
    ax1.set_title('Convergence Speed (Earlier is Better)')
    ax1.set_ylim([0, max(convergence_epochs) * 1.1])
    for bar, epoch in zip(bars, convergence_epochs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'Epoch {epoch}', ha='center', va='bottom', fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Loss at Convergence
    ax2 = fig.add_subplot(gs[0, 1])
    loss_at_convergence = []
    
    for optimizer, conv_epoch in zip(optimizers, convergence_epochs):
        data = results[optimizer]
        # Get the minimum validation loss up to convergence
        min_loss = min(data['loss_val'][:conv_epoch])
        loss_at_convergence.append(min_loss)
    
    bars2 = ax2.bar(optimizers, loss_at_convergence, color=colors, alpha=0.7)
    ax2.set_xlabel('Optimizer')
    ax2.set_ylabel('Validation Loss at Convergence')
    ax2.set_title('Loss Quality at Convergence (Lower is Better)')
    ax2.set_ylim([0, max(loss_at_convergence) * 1.1])
    for bar, loss in zip(bars2, loss_at_convergence):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{loss:.4f}', ha='center', va='bottom', fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Convergence analysis saved to {save_path}")
    plt.close()


def generate_summary_report(results, save_path='./results/summary_report.md'):
    """Generate a summary report of the optimizer comparison."""
    if not results:
        print("No results to generate report.")
        return
    
    optimizers = list(results.keys())
    
    # Calculate metrics
    metrics = {}
    for opt in optimizers:
        data = results[opt]
        metrics[opt] = {
            'test_acc': data['test_acc'],
            'test_loss': data['test_loss'],
            'total_time': data['total_time'],
            'avg_epoch_time': np.mean(data['epoch_time']),
            'final_train_loss': data['loss_train'][-1],
            'final_val_loss': data['loss_val'][-1],
            'final_train_acc': data['acc_train'][-1],
            'final_val_acc': data['acc_val'][-1]
        }
    
    # Find best optimizer based on different criteria
    best_acc = max(metrics.items(), key=lambda x: x[1]['test_acc'])
    best_loss = min(metrics.items(), key=lambda x: x[1]['test_loss'])
    fastest = min(metrics.items(), key=lambda x: x[1]['total_time'])
    
    # Generate report
    report = f"""# Optimizer Comparison Report

## Overview
This report compares the performance of different optimizers for training a Graph Convolutional Network (GCN) on the Cora dataset.

## Training Configuration
- **Epochs**: {results[optimizers[0]]['epochs']}
- **Learning Rate**: {results[optimizers[0]]['lr']}
- **Weight Decay**: {results[optimizers[0]]['weight_decay']}
- **Hidden Units**: {results[optimizers[0]]['hidden']}
- **Dropout**: {results[optimizers[0]]['dropout']}

## Performance Summary

| Optimizer | Test Accuracy | Test Loss | Total Time (s) | Avg Epoch Time (s) |
|-----------|---------------|-----------|----------------|---------------------|
"""
    
    for opt in optimizers:
        m = metrics[opt]
        report += f"| {opt.upper():<10} | {m['test_acc']:.4f} | {m['test_loss']:.4f} | {m['total_time']:.2f} | {m['avg_epoch_time']:.4f} |\n"
    
    report += f"""
## Detailed Results

### Final Training Metrics
"""
    
    for opt in optimizers:
        m = metrics[opt]
        report += f"""
#### {opt.upper()}
- **Final Training Loss**: {m['final_train_loss']:.4f}
- **Final Training Accuracy**: {m['final_train_acc']:.4f}
- **Final Validation Loss**: {m['final_val_loss']:.4f}
- **Final Validation Accuracy**: {m['final_val_acc']:.4f}
- **Test Accuracy**: {m['test_acc']:.4f}
- **Test Loss**: {m['test_loss']:.4f}
- **Total Training Time**: {m['total_time']:.2f} seconds
"""
    
    report += f"""
## Best Optimizer Analysis

### By Test Accuracy
- **Winner**: {best_acc[0].upper()}
- **Test Accuracy**: {best_acc[1]['test_acc']:.4f}

### By Test Loss
- **Winner**: {best_loss[0].upper()}
- **Test Loss**: {best_loss[1]['test_loss']:.4f}

### By Training Speed
- **Winner**: {fastest[0].upper()}
- **Total Time**: {fastest[1]['total_time']:.2f} seconds

## Recommendation

Based on the comprehensive analysis considering both model performance (accuracy, loss) and training efficiency (time):

"""
    
    # Simple scoring: normalize metrics and combine
    # Higher accuracy is better, lower loss and time are better
    all_accs = [m['test_acc'] for m in metrics.values()]
    all_losses = [m['test_loss'] for m in metrics.values()]
    all_times = [m['total_time'] for m in metrics.values()]
    
    # Normalize metrics
    def normalize(values, higher_better=True):
        min_val = min(values)
        max_val = max(values)
        if max_val == min_val:
            return [0.5] * len(values)
        if higher_better:
            return [(v - min_val) / (max_val - min_val) for v in values]
        else:
            return [(max_val - v) / (max_val - min_val) for v in values]
    
    norm_accs = normalize(all_accs, higher_better=True)
    norm_losses = normalize(all_losses, higher_better=False)
    norm_times = normalize(all_times, higher_better=False)
    
    # Calculate combined score (equal weights)
    scores = {}
    for i, opt in enumerate(optimizers):
        scores[opt] = (norm_accs[i] + norm_losses[i] + norm_times[i]) / 3
    
    best_overall = max(scores.items(), key=lambda x: x[1])
    
    report += f"""
### Overall Best Optimizer: {best_overall[0].upper()}

**Combined Score**: {best_overall[1]:.4f}

**Reasons for Selection**:
1. **Model Performance**: {best_overall[0].upper()} achieves {metrics[best_overall[0]]['test_acc']:.4f} test accuracy and {metrics[best_overall[0]]['test_loss']:.4f} test loss.
2. **Training Efficiency**: The total training time is {metrics[best_overall[0]]['total_time']:.2f} seconds.
3. **Balance**: {best_overall[0].upper()} provides the best balance between model performance and training efficiency.

## Visualizations
The following visualizations are available in the results directory:
1. `training_curves.png` - Training and validation loss/accuracy curves
2. `comparison_metrics.png` - Bar chart comparison of key metrics
3. `convergence_analysis.png` - Convergence speed and quality analysis
"""
    
    with open(save_path, 'w') as f:
        f.write(report)
    
    print(f"Summary report saved to {save_path}")
    
    # Print key findings to console
    print("\n" + "="*60)
    print("OPTIMIZER COMPARISON RESULTS")
    print("="*60)
    print(f"\nBest by Test Accuracy: {best_acc[0].upper()} ({best_acc[1]['test_acc']:.4f})")
    print(f"Best by Test Loss: {best_loss[0].upper()} ({best_loss[1]['test_loss']:.4f})")
    print(f"Fastest: {fastest[0].upper()} ({fastest[1]['total_time']:.2f}s)")
    print(f"\nOverall Best Optimizer: {best_overall[0].upper()}")
    print("="*60)


def main():
    """Main function to run visualization and analysis."""
    results = load_results()
    
    if not results:
        print("No results found. Please run training first.")
        return
    
    print(f"Found results for {len(results)} optimizers: {list(results.keys())}")
    
    # Generate all visualizations
    plot_training_curves(results)
    plot_comparison_metrics(results)
    plot_convergence_analysis(results)
    generate_summary_report(results)
    
    print("\nAll visualizations and reports have been generated.")


if __name__ == '__main__':
    main()
