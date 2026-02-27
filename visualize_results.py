import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体支持
rcParams['font.sans-serif'] = ['DejaVu Sans']
rcParams['axes.unicode_minus'] = False

def load_results(filepath='results/optimizer_comparison_results.json'):
    """加载实验结果"""
    with open(filepath, 'r') as f:
        return json.load(f)

def plot_loss_comparison(results, save_dir='results/figures'):
    """绘制训练loss对比图"""
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    optimizers = list(results.keys())
    
    # 1. 训练Loss变化
    ax1 = axes[0, 0]
    for i, opt_name in enumerate(optimizers):
        epochs = results[opt_name]['epochs']
        loss_train = results[opt_name]['loss_train']
        ax1.plot(epochs, loss_train, label=opt_name, color=colors[i], linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Training Loss', fontsize=12)
    ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # 2. 验证Loss变化
    ax2 = axes[0, 1]
    for i, opt_name in enumerate(optimizers):
        epochs = results[opt_name]['epochs']
        loss_val = results[opt_name]['loss_val']
        ax2.plot(epochs, loss_val, label=opt_name, color=colors[i], linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Loss', fontsize=12)
    ax2.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # 3. 训练准确率变化
    ax3 = axes[1, 0]
    for i, opt_name in enumerate(optimizers):
        epochs = results[opt_name]['epochs']
        acc_train = results[opt_name]['acc_train']
        ax3.plot(epochs, acc_train, label=opt_name, color=colors[i], linewidth=2)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Training Accuracy', fontsize=12)
    ax3.set_title('Training Accuracy Comparison', fontsize=14, fontweight='bold')
    ax3.legend(loc='lower right')
    ax3.grid(True, alpha=0.3)
    
    # 4. 验证准确率变化
    ax4 = axes[1, 1]
    for i, opt_name in enumerate(optimizers):
        epochs = results[opt_name]['epochs']
        acc_val = results[opt_name]['acc_val']
        ax4.plot(epochs, acc_val, label=opt_name, color=colors[i], linewidth=2)
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Validation Accuracy', fontsize=12)
    ax4.set_title('Validation Accuracy Comparison', fontsize=14, fontweight='bold')
    ax4.legend(loc='lower right')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {os.path.join(save_dir, 'training_curves_comparison.png')}")
    plt.close()

def plot_convergence_analysis(results, save_dir='results/figures'):
    """绘制收敛性分析图"""
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    optimizers = list(results.keys())
    
    # 1. 前50个epoch的收敛速度对比
    ax1 = axes[0]
    for i, opt_name in enumerate(optimizers):
        epochs = results[opt_name]['epochs'][:50]
        loss_train = results[opt_name]['loss_train'][:50]
        ax1.plot(epochs, loss_train, label=opt_name, color=colors[i], linewidth=2, marker='o', markersize=3)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Training Loss', fontsize=12)
    ax1.set_title('Convergence Speed (First 50 Epochs)', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # 2. Loss下降曲线（对数尺度）
    ax2 = axes[1]
    for i, opt_name in enumerate(optimizers):
        epochs = results[opt_name]['epochs']
        loss_train = np.array(results[opt_name]['loss_train'])
        # 添加小值避免log(0)
        loss_train = np.maximum(loss_train, 1e-10)
        ax2.semilogy(epochs, loss_train, label=opt_name, color=colors[i], linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Training Loss (log scale)', fontsize=12)
    ax2.set_title('Training Loss (Log Scale)', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'convergence_analysis.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {os.path.join(save_dir, 'convergence_analysis.png')}")
    plt.close()

def plot_performance_comparison(results, save_dir='results/figures'):
    """绘制性能对比柱状图"""
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    optimizers = list(results.keys())
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    # 提取数据
    test_acc = [results[opt]['acc_test'] for opt in optimizers]
    test_loss = [results[opt]['loss_test'] for opt in optimizers]
    total_time = [results[opt]['total_time'] for opt in optimizers]
    avg_epoch_time = [results[opt]['avg_epoch_time'] for opt in optimizers]
    
    # 1. 测试准确率对比
    ax1 = axes[0, 0]
    bars1 = ax1.bar(optimizers, test_acc, color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Test Accuracy', fontsize=12)
    ax1.set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylim([min(test_acc) * 0.95, max(test_acc) * 1.02])
    for bar, acc in zip(bars1, test_acc):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 2. 测试Loss对比
    ax2 = axes[0, 1]
    bars2 = ax2.bar(optimizers, test_loss, color=colors, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Test Loss', fontsize=12)
    ax2.set_title('Test Loss Comparison', fontsize=14, fontweight='bold')
    for bar, loss in zip(bars2, test_loss):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{loss:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. 总训练时间对比
    ax3 = axes[1, 0]
    bars3 = ax3.bar(optimizers, total_time, color=colors, edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('Total Training Time (s)', fontsize=12)
    ax3.set_title('Total Training Time Comparison', fontsize=14, fontweight='bold')
    for bar, time_val in zip(bars3, total_time):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{time_val:.2f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. 平均每epoch时间对比
    ax4 = axes[1, 1]
    bars4 = ax4.bar(optimizers, avg_epoch_time, color=colors, edgecolor='black', linewidth=1.5)
    ax4.set_ylabel('Average Epoch Time (s)', fontsize=12)
    ax4.set_title('Average Epoch Time Comparison', fontsize=14, fontweight='bold')
    for bar, time_val in zip(bars4, avg_epoch_time):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{time_val:.4f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'performance_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {os.path.join(save_dir, 'performance_comparison.png')}")
    plt.close()

def plot_heatmap_comparison(results, save_dir='results/figures'):
    """绘制热力图对比"""
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    optimizers = list(results.keys())
    
    # 1. 每20个epoch的训练loss热力图
    ax1 = axes[0]
    epochs_sampled = list(range(19, 200, 20))  # 20, 40, 60, ..., 200
    loss_matrix = []
    
    for opt_name in optimizers:
        loss_sampled = [results[opt_name]['loss_train'][e] for e in epochs_sampled]
        loss_matrix.append(loss_sampled)
    
    loss_matrix = np.array(loss_matrix)
    
    im1 = ax1.imshow(loss_matrix, cmap='YlOrRd', aspect='auto')
    ax1.set_xticks(range(len(epochs_sampled)))
    ax1.set_xticklabels(epochs_sampled)
    ax1.set_yticks(range(len(optimizers)))
    ax1.set_yticklabels(optimizers)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Optimizer', fontsize=12)
    ax1.set_title('Training Loss Heatmap', fontsize=14, fontweight='bold')
    plt.colorbar(im1, ax=ax1, label='Loss')
    
    # 添加数值标注
    for i in range(len(optimizers)):
        for j in range(len(epochs_sampled)):
            text = ax1.text(j, i, f'{loss_matrix[i, j]:.3f}',
                           ha="center", va="center", color="black", fontsize=8)
    
    # 2. 每20个epoch的准确率热力图
    ax2 = axes[1]
    acc_matrix = []
    
    for opt_name in optimizers:
        acc_sampled = [results[opt_name]['acc_train'][e] for e in epochs_sampled]
        acc_matrix.append(acc_sampled)
    
    acc_matrix = np.array(acc_matrix)
    
    im2 = ax2.imshow(acc_matrix, cmap='YlGn', aspect='auto')
    ax2.set_xticks(range(len(epochs_sampled)))
    ax2.set_xticklabels(epochs_sampled)
    ax2.set_yticks(range(len(optimizers)))
    ax2.set_yticklabels(optimizers)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Optimizer', fontsize=12)
    ax2.set_title('Training Accuracy Heatmap', fontsize=14, fontweight='bold')
    plt.colorbar(im2, ax=ax2, label='Accuracy')
    
    # 添加数值标注
    for i in range(len(optimizers)):
        for j in range(len(epochs_sampled)):
            text = ax2.text(j, i, f'{acc_matrix[i, j]:.3f}',
                           ha="center", va="center", color="black", fontsize=8)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'heatmap_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {os.path.join(save_dir, 'heatmap_comparison.png')}")
    plt.close()

def plot_boxplot_comparison(results, save_dir='results/figures'):
    """绘制箱线图对比各优化器的稳定性"""
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    optimizers = list(results.keys())
    
    # 1. 训练Loss的箱线图（后100个epoch）
    ax1 = axes[0]
    loss_data = [results[opt]['loss_train'][100:] for opt in optimizers]
    bp1 = ax1.boxplot(loss_data, labels=optimizers, patch_artist=True)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax1.set_ylabel('Training Loss (Last 100 Epochs)', fontsize=12)
    ax1.set_title('Loss Distribution (Stability Analysis)', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 2. 训练准确率的箱线图（后100个epoch）
    ax2 = axes[1]
    acc_data = [results[opt]['acc_train'][100:] for opt in optimizers]
    bp2 = ax2.boxplot(acc_data, labels=optimizers, patch_artist=True)
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax2.set_ylabel('Training Accuracy (Last 100 Epochs)', fontsize=12)
    ax2.set_title('Accuracy Distribution (Stability Analysis)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'boxplot_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {os.path.join(save_dir, 'boxplot_comparison.png')}")
    plt.close()

def generate_summary_report(results, save_dir='results'):
    """生成总结报告"""
    optimizers = list(results.keys())
    
    # 计算各项指标
    summary = []
    for opt_name in optimizers:
        result = results[opt_name]
        summary.append({
            'optimizer': opt_name,
            'test_acc': result['acc_test'],
            'test_loss': result['loss_test'],
            'total_time': result['total_time'],
            'avg_epoch_time': result['avg_epoch_time'],
            'final_train_loss': result['loss_train'][-1],
            'final_val_loss': result['loss_val'][-1],
            'final_train_acc': result['acc_train'][-1],
            'final_val_acc': result['acc_val'][-1],
            'loss_std': np.std(result['loss_train'][100:]),  # 后100个epoch的标准差
            'acc_std': np.std(result['acc_train'][100:])
        })
    
    # 按测试准确率排序
    summary_sorted = sorted(summary, key=lambda x: x['test_acc'], reverse=True)
    
    # 打印报告
    report = []
    report.append("\n" + "="*100)
    report.append("GCN优化器对比实验总结报告")
    report.append("="*100)
    report.append("\n【测试准确率排名】")
    for i, item in enumerate(summary_sorted, 1):
        report.append(f"  {i}. {item['optimizer']:<10} - Test Acc: {item['test_acc']:.4f}, Test Loss: {item['test_loss']:.4f}")
    
    report.append("\n【训练时间排名】（从快到慢）")
    summary_by_time = sorted(summary, key=lambda x: x['total_time'])
    for i, item in enumerate(summary_by_time, 1):
        report.append(f"  {i}. {item['optimizer']:<10} - Total: {item['total_time']:.2f}s, Avg/Epoch: {item['avg_epoch_time']:.4f}s")
    
    report.append("\n【收敛稳定性排名】（后100epoch loss标准差从小到大）")
    summary_by_stability = sorted(summary, key=lambda x: x['loss_std'])
    for i, item in enumerate(summary_by_stability, 1):
        report.append(f"  {i}. {item['optimizer']:<10} - Loss Std: {item['loss_std']:.6f}, Acc Std: {item['acc_std']:.6f}")
    
    # 综合评分
    report.append("\n【综合评分】")
    report.append("  评分标准: 测试准确率(40%) + 训练速度(30%) + 稳定性(30%)")
    report.append("-" * 100)
    
    # 归一化评分
    max_acc = max(s['test_acc'] for s in summary)
    min_acc = min(s['test_acc'] for s in summary)
    max_time = max(s['total_time'] for s in summary)
    min_time = min(s['total_time'] for s in summary)
    max_std = max(s['loss_std'] for s in summary)
    min_std = min(s['loss_std'] for s in summary)
    
    scored_optimizers = []
    for item in summary:
        # 准确率得分 (越高越好)
        acc_score = (item['test_acc'] - min_acc) / (max_acc - min_acc + 1e-10) * 40
        # 时间得分 (越快越好，反转)
        time_score = (max_time - item['total_time']) / (max_time - min_time + 1e-10) * 30
        # 稳定性得分 (越稳定越好，反转)
        stability_score = (max_std - item['loss_std']) / (max_std - min_std + 1e-10) * 30
        
        total_score = acc_score + time_score + stability_score
        scored_optimizers.append({
            'optimizer': item['optimizer'],
            'score': total_score,
            'acc_score': acc_score,
            'time_score': time_score,
            'stability_score': stability_score
        })
    
    scored_optimizers.sort(key=lambda x: x['score'], reverse=True)
    
    for i, item in enumerate(scored_optimizers, 1):
        report.append(f"  {i}. {item['optimizer']:<10} - Total: {item['score']:.2f} "
                     f"(Acc: {item['acc_score']:.2f}, Time: {item['time_score']:.2f}, Stability: {item['stability_score']:.2f})")
    
    report.append("\n" + "="*100)
    report.append(f"【最佳优化器】: {scored_optimizers[0]['optimizer']} (综合得分: {scored_optimizers[0]['score']:.2f})")
    report.append("="*100)
    
    report_text = '\n'.join(report)
    print(report_text)
    
    # 保存报告
    with open(os.path.join(save_dir, 'summary_report.txt'), 'w') as f:
        f.write(report_text)
    print(f"\n报告已保存到: {os.path.join(save_dir, 'summary_report.txt')}")
    
    return scored_optimizers[0]['optimizer']

def main():
    print("Loading results...")
    results = load_results()
    
    print("\nGenerating visualizations...")
    plot_loss_comparison(results)
    plot_convergence_analysis(results)
    plot_performance_comparison(results)
    plot_heatmap_comparison(results)
    plot_boxplot_comparison(results)
    
    print("\nGenerating summary report...")
    best_optimizer = generate_summary_report(results)
    
    print(f"\n所有可视化结果已保存到 results/figures/ 目录")
    
    return best_optimizer

if __name__ == '__main__':
    best = main()
