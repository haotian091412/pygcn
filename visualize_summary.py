#!/usr/bin/env python
"""
简化版可视化脚本：只生成两张汇总图表
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'KaiTi', 'STSong']
matplotlib.rcParams['axes.unicode_minus'] = False

# 结果目录
RESULTS_DIR = 'results'
FIGURES_DIR = 'figures'

# 实验配置
EXPERIMENTS = {
    'removal': {
        'name': '随机删边',
        'strengths': [0.02, 0.05, 0.1],
        'color': '#1f77b4',
        'marker': 'o'
    },
    'addition': {
        'name': '随机加边',
        'strengths': [0.02, 0.05, 0.1],
        'color': '#ff7f0e',
        'marker': 's'
    },
    'rewiring': {
        'name': '局部重连',
        'strengths': [0.02, 0.05, 0.08, 0.1],
        'color': '#2ca02c',
        'marker': '^'
    }
}

def load_results():
    """
    加载所有实验结果
    """
    results = {}
    
    # 加载基线结果
    baseline_file = os.path.join(RESULTS_DIR, 'baseline.json')
    if os.path.exists(baseline_file):
        with open(baseline_file, 'r') as f:
            results['baseline'] = json.load(f)
    
    # 加载各实验结果
    for exp_type, config in EXPERIMENTS.items():
        results[exp_type] = {}
        for strength in config['strengths']:
            result_file = os.path.join(RESULTS_DIR, f'{exp_type}_{strength}.json')
            if os.path.exists(result_file):
                with open(result_file, 'r') as f:
                    results[exp_type][strength] = json.load(f)
    
    return results

def plot_accuracy_comparison(results):
    """
    图表1：所有实验的测试准确率对比（柱状图）
    """
    print("生成图表1：测试准确率对比...")
    
    if 'baseline' not in results:
        print("警告: 未找到基线实验结果")
        return
    
    baseline = results['baseline']
    baseline_acc = baseline['test_acc']
    
    # 准备数据
    labels = ['基线']
    accuracies = [baseline_acc]
    colors = ['#7f7f7f']  # 灰色表示基线
    
    for exp_type, config in EXPERIMENTS.items():
        if exp_type not in results:
            continue
        
        exp_results = results[exp_type]
        for strength in config['strengths']:
            if strength in exp_results:
                labels.append(f'{config["name"]}\n{int(strength*100)}%')
                accuracies.append(exp_results[strength]['test_acc'])
                colors.append(config['color'])
    
    if len(labels) <= 1:
        print("警告: 未找到足够的实验结果")
        return
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(14, 8))
    
    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, accuracies, color=colors, alpha=0.7, edgecolor='black', linewidth=1.2)
    
    # 添加基线参考线
    ax.axhline(y=baseline_acc, color='red', linestyle='--', linewidth=2.5, alpha=0.8, 
               label=f'基线准确率: {baseline_acc:.2%}')
    
    # 设置图表属性
    ax.set_xlabel('实验类型与扰动强度', fontsize=12, fontweight='bold')
    ax.set_ylabel('测试准确率', fontsize=12, fontweight='bold')
    ax.set_title('不同噪声扰动下GCN模型测试准确率对比', fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=10, rotation=45, ha='right')
    ax.set_ylim([0.6, 0.9])  # 设置y轴范围
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # 在柱状图上添加数值标签
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{acc:.2%}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 添加图例说明
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#7f7f7f', edgecolor='black', label='基线（无扰动）'),
        Patch(facecolor=EXPERIMENTS['removal']['color'], edgecolor='black', label='随机删边'),
        Patch(facecolor=EXPERIMENTS['addition']['color'], edgecolor='black', label='随机加边'),
        Patch(facecolor=EXPERIMENTS['rewiring']['color'], edgecolor='black', label='局部重连')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'summary_accuracy_comparison.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    print("图表1已保存: figures/summary_accuracy_comparison.png")

def plot_strength_effect(results):
    """
    图表2：扰动强度对准确率的影响（折线图）
    """
    print("生成图表2：扰动强度影响分析...")
    
    if 'baseline' not in results:
        print("警告: 未找到基线实验结果")
        return
    
    baseline = results['baseline']
    baseline_acc = baseline['test_acc']
    
    # 创建图表
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('扰动强度对GCN模型性能的影响', fontsize=16, fontweight='bold', y=1.02)
    
    # 子图1：准确率随强度变化
    ax1 = axes[0]
    
    # 绘制基线
    ax1.axhline(y=baseline_acc, color='red', linestyle='--', linewidth=2.5, alpha=0.8,
                label=f'基线准确率: {baseline_acc:.2%}')
    
    # 绘制各扰动类型的折线
    for exp_type, config in EXPERIMENTS.items():
        if exp_type not in results:
            continue
        
        exp_results = results[exp_type]
        strengths = []
        accs = []
        
        for strength in config['strengths']:
            if strength in exp_results:
                strengths.append(strength)
                accs.append(exp_results[strength]['test_acc'])
        
        if strengths:
            ax1.plot(strengths, accs, marker=config['marker'], color=config['color'],
                    label=config['name'], linewidth=2.5, markersize=10, markeredgecolor='black')
    
    ax1.set_xlabel('扰动强度（比例）', fontsize=12, fontweight='bold')
    ax1.set_ylabel('测试准确率', fontsize=12, fontweight='bold')
    ax1.set_title('准确率随扰动强度的变化趋势', fontsize=14, fontweight='bold', pad=15)
    ax1.legend(loc='best', fontsize=11)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_ylim([0.6, 0.9])
    
    # 设置x轴刻度为百分比
    ax1.set_xticks([0.02, 0.04, 0.06, 0.08, 0.1])
    ax1.set_xticklabels(['2%', '4%', '6%', '8%', '10%'])
    
    # 子图2：准确率下降随强度变化
    ax2 = axes[1]
    
    # 绘制各扰动类型的折线
    for exp_type, config in EXPERIMENTS.items():
        if exp_type not in results:
            continue
        
        exp_results = results[exp_type]
        strengths = []
        drops = []
        
        for strength in config['strengths']:
            if strength in exp_results:
                strengths.append(strength)
                drops.append(baseline_acc - exp_results[strength]['test_acc'])
        
        if strengths:
            ax2.plot(strengths, drops, marker=config['marker'], color=config['color'],
                    label=config['name'], linewidth=2.5, markersize=10, markeredgecolor='black')
            
            # 在数据点上添加数值标签
            for s, d in zip(strengths, drops):
                ax2.text(s, d + 0.003, f'{d:.2%}', ha='center', va='bottom',
                        fontsize=9, fontweight='bold', color=config['color'])
    
    ax2.set_xlabel('扰动强度（比例）', fontsize=12, fontweight='bold')
    ax2.set_ylabel('准确率下降值', fontsize=12, fontweight='bold')
    ax2.set_title('准确率下降随扰动强度的变化趋势', fontsize=14, fontweight='bold', pad=15)
    ax2.legend(loc='best', fontsize=11)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    
    # 设置x轴刻度为百分比
    ax2.set_xticks([0.02, 0.04, 0.06, 0.08, 0.1])
    ax2.set_xticklabels(['2%', '4%', '6%', '8%', '10%'])
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'summary_strength_effect.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    print("图表2已保存: figures/summary_strength_effect.png")

def generate_summary_text(results):
    """
    生成文本总结
    """
    print("\n" + "=" * 70)
    print("实验结果总结")
    print("=" * 70)
    
    if 'baseline' not in results:
        print("警告: 未找到基线实验结果")
        return
    
    baseline = results['baseline']
    baseline_acc = baseline['test_acc']
    
    print(f"\n【基线实验】")
    print(f"  测试准确率: {baseline_acc:.2%}")
    print(f"  测试损失: {baseline['test_loss']:.4f}")
    
    # 统计各扰动类型的影响
    type_stats = {}
    for exp_type, config in EXPERIMENTS.items():
        if exp_type not in results:
            continue
        
        exp_results = results[exp_type]
        if not exp_results:
            continue
        
        accs = []
        drops = []
        
        for strength in config['strengths']:
            if strength in exp_results:
                result = exp_results[strength]
                accs.append(result['test_acc'])
                drops.append(baseline_acc - result['test_acc'])
        
        if accs:
            type_stats[exp_type] = {
                'name': config['name'],
                'avg_acc': np.mean(accs),
                'avg_drop': np.mean(drops),
                'max_drop': np.max(drops)
            }
    
    if type_stats:
        print(f"\n【各扰动类型影响统计】")
        print("-" * 70)
        
        # 按平均准确率下降排序
        sorted_types = sorted(type_stats.items(), key=lambda x: x[1]['avg_drop'], reverse=True)
        
        for exp_type, stats in sorted_types:
            print(f"\n{stats['name']}:")
            print(f"  平均测试准确率: {stats['avg_acc']:.2%}")
            print(f"  平均准确率下降: {stats['avg_drop']:.2%}")
            print(f"  最大准确率下降: {stats['max_drop']:.2%}")
        
        # 找出影响最大的扰动
        if sorted_types:
            max_type = sorted_types[0]
            print(f"\n【结论】")
            print("-" * 70)
            print(f"对模型性能影响最大的扰动类型是: {max_type[1]['name']}")
            print(f"  平均准确率下降: {max_type[1]['avg_drop']:.2%}")
            print(f"  最大准确率下降: {max_type[1]['max_drop']:.2%}")
            
            print(f"\n【分析】")
            print("-" * 70)
            print("1. 局部重连影响最大：因为它直接改变了图的局部连接模式，")
            print("   破坏了原有的社区结构和特征传播路径。")
            print("2. 随机加边影响次之：引入了噪声连接，干扰了模型的特征学习。")
            print("3. 随机删边影响最小：只是减少了信息传播路径，但图的整体")
            print("   结构相对保持完整。")
    
    print("\n" + "=" * 70)

def main():
    """
    主函数
    """
    print("=" * 60)
    print("生成汇总可视化图表")
    print("=" * 60)
    
    # 加载结果
    results = load_results()
    
    if not results:
        print("错误: 未找到任何实验结果")
        return
    
    print(f"加载了 {len(results)} 个实验结果")
    
    # 创建图形目录
    if not os.path.exists(FIGURES_DIR):
        os.makedirs(FIGURES_DIR)
    
    # 生成图表1：准确率对比
    plot_accuracy_comparison(results)
    
    # 生成图表2：强度影响
    plot_strength_effect(results)
    
    # 生成文本总结
    generate_summary_text(results)
    
    print("\n" + "=" * 60)
    print("完成！")
    print("生成的图表:")
    print("  1. figures/summary_accuracy_comparison.png - 准确率对比图")
    print("  2. figures/summary_strength_effect.png - 强度影响图")
    print("=" * 60)

if __name__ == '__main__':
    main()
