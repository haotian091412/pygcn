import pickle
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

def plot_training_curves(results, save_path='ablation_curves.png'):
    """Plot training curves for all experiments"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('GCN Ablation Study - Training Curves', fontsize=16, fontweight='bold')
    
    # Color scheme
    colors = {
        'Baseline (symmetric + self-loop)': '#2E86AB',
        'No self-loop (symmetric)': '#A23B72',
        'Left normalization + self-loop': '#F18F01',
        'Left normalization (no self-loop)': '#C73E1D'
    }
    
    # Plot 1: Training Loss
    ax = axes[0, 0]
    for name, result in results.items():
        epochs = range(1, len(result['history']['train_loss']) + 1)
        ax.plot(epochs, result['history']['train_loss'], 
                label=name, color=colors[name], linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training Loss')
    ax.set_title('Training Loss over Epochs')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Validation Loss
    ax = axes[0, 1]
    for name, result in results.items():
        epochs = range(1, len(result['history']['val_loss']) + 1)
        ax.plot(epochs, result['history']['val_loss'], 
                label=name, color=colors[name], linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation Loss')
    ax.set_title('Validation Loss over Epochs')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Training Accuracy
    ax = axes[1, 0]
    for name, result in results.items():
        epochs = range(1, len(result['history']['train_acc']) + 1)
        ax.plot(epochs, result['history']['train_acc'], 
                label=name, color=colors[name], linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training Accuracy')
    ax.set_title('Training Accuracy over Epochs')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Validation Accuracy
    ax = axes[1, 1]
    for name, result in results.items():
        epochs = range(1, len(result['history']['val_acc']) + 1)
        ax.plot(epochs, result['history']['val_acc'], 
                label=name, color=colors[name], linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation Accuracy')
    ax.set_title('Validation Accuracy over Epochs')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training curves saved to {save_path}")
    plt.show()


def plot_comparison_bar(results, save_path='ablation_comparison.png'):
    """Plot bar chart comparing test accuracies"""
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    names = list(results.keys())
    test_accs = [results[name]['test_acc'] for name in names]
    val_accs = [results[name]['best_val_acc'] for name in names]
    
    x = np.arange(len(names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, val_accs, width, label='Validation Accuracy', 
                   color='#2E86AB', alpha=0.8)
    bars2 = ax.bar(x + width/2, test_accs, width, label='Test Accuracy', 
                   color='#F18F01', alpha=0.8)
    
    ax.set_ylabel('Accuracy')
    ax.set_title('GCN Ablation Study - Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Comparison chart saved to {save_path}")
    plt.show()


def print_summary_table(results):
    """Print a formatted summary table"""
    print("\n" + "="*100)
    print("GCN 消融实验结果汇总表 (Ablation Study Summary)")
    print("="*100)
    print(f"{'配置':<35} {'验证准确率':<12} {'测试准确率':<12} {'训练轮数':<10} {'过拟合程度*':<12}")
    print("-"*100)
    
    for name, result in results.items():
        train_acc = result['history']['train_acc'][-1]
        val_acc = result['best_val_acc']
        test_acc = result['test_acc']
        overfit = train_acc - val_acc
        
        print(f"{name:<35} {val_acc:<12.4f} {test_acc:<12.4f} {result['final_epoch']:<10} {overfit:<12.4f}")
    
    print("-"*100)
    print("* 过拟合程度 = 最终训练准确率 - 最佳验证准确率 (值越大表示过拟合越严重)")
    print("="*100)


def main():
    # Load results
    result_path = 'ablation_results.pkl'
    if not os.path.exists(result_path):
        print(f"Error: {result_path} not found. Please run ablation_study.py first.")
        return
    
    with open(result_path, 'rb') as f:
        results = pickle.load(f)
    
    # Print summary table
    print_summary_table(results)
    
    # Plot training curves
    plot_training_curves(results)
    
    # Plot comparison bar chart
    plot_comparison_bar(results)
    
    print("\n可视化完成！")


if __name__ == '__main__':
    main()
