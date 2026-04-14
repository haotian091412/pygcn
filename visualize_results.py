#!/usr/bin/env python
"""
实验结果可视化脚本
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
        'color': '#1f77b4'
    },
    'addition': {
        'name': '随机加边',
        'strengths': [0.02, 0.05, 0.1],
        'color': '#ff7f0e'
    },
    'rewiring': {
        'name': '局部重连',
        'strengths': [0.02, 0.05, 0.08, 0.1],
        'color': '#2ca02c'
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

def plot_training_curves(results):
    """
    绘制训练曲线
    """
    print("绘制训练曲线...")
    
    # 创建图形目录
    if not os.path.exists(FIGURES_DIR):
        os.makedirs(FIGURES_DIR)
    
    # 1. 基线训练曲线
    if 'baseline' in results:
        baseline = results['baseline']
        epochs = range(1, len(baseline['train_losses']) + 1)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 损失曲线
        ax1 = axes[0]
        ax1.plot(epochs, baseline['train_losses'], 'b-', label='训练损失', linewidth=2)
        ax1.plot(epochs, baseline['val_losses'], 'r--', label='验证损失', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('损失')
        ax1.set_title('基线实验 - 损失曲线')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 准确率曲线
        ax2 = axes[1]
        ax2.plot(epochs, baseline['train_accs'], 'b-', label='训练准确率', linewidth=2)
        ax2.plot(epochs, baseline['val_accs'], 'r--', label='验证准确率', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('准确率')
        ax2.set_title('基线实验 - 准确率曲线')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, 'baseline_training_curves.png'), dpi=150, bbox_inches='tight')
        plt.close()
    
    # 2. 各扰动类型的训练曲线对比
    for exp_type, config in EXPERIMENTS.items():
        if exp_type not in results:
            continue
        
        exp_results = results[exp_type]
        if not exp_results:
            continue
        
        # 获取第一个实验的epoch数
        first_strength = list(exp_results.keys())[0]
        epochs = range(1, len(exp_results[first_strength]['train_losses']) + 1)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'{config["name"]}实验 - 训练曲线对比', fontsize=14, fontweight='bold')
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(config['strengths'])))
        
        for idx, strength in enumerate(config['strengths']):
            if strength not in exp_results:
                continue
            
            result = exp_results[strength]
            color = colors[idx]
            label = f'强度 {strength}'
            
            # 训练损失
            axes[0, 0].plot(epochs, result['train_losses'], color=color, label=label, linewidth=1.5, alpha=0.8)
            
            # 验证损失
            axes[0, 1].plot(epochs, result['val_losses'], color=color, label=label, linewidth=1.5, alpha=0.8)
            
            # 训练准确率
            axes[1, 0].plot(epochs, result['train_accs'], color=color, label=label, linewidth=1.5, alpha=0.8)
            
            # 验证准确率
            axes[1, 1].plot(epochs, result['val_accs'], color=color, label=label, linewidth=1.5, alpha=0.8)
        
        # 设置子图属性
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('训练损失')
        axes[0, 0].set_title('训练损失对比')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('验证损失')
        axes[0, 1].set_title('验证损失对比')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('训练准确率')
        axes[1, 0].set_title('训练准确率对比')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('验证准确率')
        axes[1, 1].set_title('验证准确率对比')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, f'{exp_type}_training_curves.png'), dpi=150, bbox_inches='tight')
        plt.close()

def plot_test_comparison(results):
    """
    绘制测试结果对比图
    """
    print("绘制测试结果对比图...")
    
    if 'baseline' not in results:
        print("警告: 未找到基线实验结果")
        return
    
    baseline = results['baseline']
    baseline_acc = baseline['test_acc']
    baseline_loss = baseline['test_loss']
    
    # 准备数据
    all_data = {
        'types': [],
        'strengths': [],
        'test_accs': [],
        'test_losses': [],
        'acc_drops': []
    }
    
    for exp_type, config in EXPERIMENTS.items():
        if exp_type not in results:
            continue
        
        exp_results = results[exp_type]
        for strength in config['strengths']:
            if strength not in exp_results:
                continue
            
            result = exp_results[strength]
            all_data['types'].append(exp_type)
            all_data['strengths'].append(strength)
            all_data['test_accs'].append(result['test_acc'])
            all_data['test_losses'].append(result['test_loss'])
            all_data['acc_drops'].append(baseline_acc - result['test_acc'])
    
    if not all_data['types']:
        print("警告: 未找到任何实验结果")
        return
    
    # 1. 测试准确率对比柱状图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('不同噪声扰动下GCN模型鲁棒性分析', fontsize=16, fontweight='bold')
    
    # 子图1: 各扰动类型的测试准确率
    ax1 = axes[0, 0]
    x_pos = np.arange(len(all_data['types']))
    colors = [EXPERIMENTS[t]['color'] for t in all_data['types']]
    
    bars = ax1.bar(x_pos, all_data['test_accs'], color=colors, alpha=0.7, edgecolor='black')
    ax1.axhline(y=baseline_acc, color='red', linestyle='--', linewidth=2, label=f'基线准确率: {baseline_acc:.4f}')
    
    ax1.set_xlabel('实验类型与强度')
    ax1.set_ylabel('测试准确率')
    ax1.set_title('不同扰动下的测试准确率')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f'{EXPERIMENTS[t]["name"]}\n{s}' for t, s in zip(all_data['types'], all_data['strengths'])], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 在柱状图上添加数值标签
    for bar, acc in zip(bars, all_data['test_accs']):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.4f}',
                ha='center', va='bottom', fontsize=9)
    
    # 子图2: 准确率下降对比
    ax2 = axes[0, 1]
    bars2 = ax2.bar(x_pos, all_data['acc_drops'], color=colors, alpha=0.7, edgecolor='black')
    
    ax2.set_xlabel('实验类型与强度')
    ax2.set_ylabel('准确率下降值')
    ax2.set_title('不同扰动下的准确率下降（相对于基线）')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f'{EXPERIMENTS[t]["name"]}\n{s}' for t, s in zip(all_data['types'], all_data['strengths'])], rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 在柱状图上添加数值标签
    for bar, drop in zip(bars2, all_data['acc_drops']):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{drop:.4f}',
                ha='center', va='bottom', fontsize=9)
    
    # 子图3: 测试损失对比
    ax3 = axes[1, 0]
    bars3 = ax3.bar(x_pos, all_data['test_losses'], color=colors, alpha=0.7, edgecolor='black')
    ax3.axhline(y=baseline_loss, color='red', linestyle='--', linewidth=2, label=f'基线损失: {baseline_loss:.4f}')
    
    ax3.set_xlabel('实验类型与强度')
    ax3.set_ylabel('测试损失')
    ax3.set_title('不同扰动下的测试损失')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f'{EXPERIMENTS[t]["name"]}\n{s}' for t, s in zip(all_data['types'], all_data['strengths'])], rotation=45, ha='right')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 在柱状图上添加数值标签
    for bar, loss in zip(bars3, all_data['test_losses']):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{loss:.4f}',
                ha='center', va='bottom', fontsize=9)
    
    # 子图4: 综合对比雷达图
    ax4 = axes[1, 1]
    
    # 计算各扰动类型的平均影响
    type_avg_drops = {}
    for exp_type in EXPERIMENTS.keys():
        type_drops = [d for t, d in zip(all_data['types'], all_data['acc_drops']) if t == exp_type]
        if type_drops:
            type_avg_drops[exp_type] = np.mean(type_drops)
    
    if type_avg_drops:
        categories = [EXPERIMENTS[t]['name'] for t in type_avg_drops.keys()]
        values = list(type_avg_drops.values())
        
        # 雷达图
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]
        
        ax4.fill(angles, values, color='purple', alpha=0.25)
        ax4.plot(angles, values, color='purple', linewidth=2)
        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(categories)
        ax4.set_ylabel('平均准确率下降')
        ax4.set_title('各扰动类型平均影响对比（雷达图）')
        ax4.grid(True, alpha=0.3)
        
        # 添加数值标签
        for angle, value, category in zip(angles[:-1], values[:-1], categories):
            ax4.text(angle, value, f'{value:.4f}', 
                    ha='center', va='center', fontsize=10,
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'test_results_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()

def plot_strength_effect(results):
    """
    绘制扰动强度对结果的影响
    """
    print("绘制扰动强度影响图...")
    
    if 'baseline' not in results:
        return
    
    baseline_acc = results['baseline']['test_acc']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('扰动强度对模型性能的影响', fontsize=14, fontweight='bold')
    
    # 子图1: 准确率随强度变化
    ax1 = axes[0]
    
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
            ax1.plot(strengths, accs, 'o-', color=config['color'], 
                    label=config['name'], linewidth=2, markersize=8)
    
    # 添加基线
    ax1.axhline(y=baseline_acc, color='red', linestyle='--', linewidth=2, 
                label=f'基线准确率: {baseline_acc:.4f}')
    
    ax1.set_xlabel('扰动强度')
    ax1.set_ylabel('测试准确率')
    ax1.set_title('准确率随扰动强度的变化')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 子图2: 准确率下降随强度变化
    ax2 = axes[1]
    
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
            ax2.plot(strengths, drops, 'o-', color=config['color'], 
                    label=config['name'], linewidth=2, markersize=8)
    
    ax2.set_xlabel('扰动强度')
    ax2.set_ylabel('准确率下降值')
    ax2.set_title('准确率下降随扰动强度的变化')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'strength_effect.png'), dpi=150, bbox_inches='tight')
    plt.close()

def generate_summary_report(results):
    """
    生成总结报告
    """
    print("生成总结报告...")
    
    report = []
    report.append("=" * 70)
    report.append("GCN模型噪声扰动鲁棒性实验报告")
    report.append("=" * 70)
    
    if 'baseline' in results:
        baseline = results['baseline']
        report.append("\n【基线实验结果】")
        report.append(f"  测试准确率: {baseline['test_acc']:.4f}")
        report.append(f"  测试损失: {baseline['test_loss']:.4f}")
        report.append(f"  训练轮数: {baseline['epochs']}")
    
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
        losses = []
        
        for strength in config['strengths']:
            if strength in exp_results:
                result = exp_results[strength]
                accs.append(result['test_acc'])
                if 'baseline' in results:
                    drops.append(results['baseline']['test_acc'] - result['test_acc'])
                losses.append(result['test_loss'])
        
        if accs:
            type_stats[exp_type] = {
                'name': config['name'],
                'avg_acc': np.mean(accs),
                'min_acc': np.min(accs),
                'max_acc': np.max(accs),
                'avg_drop': np.mean(drops) if drops else 0,
                'max_drop': np.max(drops) if drops else 0,
                'strengths': config['strengths']
            }
    
    if type_stats:
        report.append("\n【各扰动类型影响统计】")
        report.append("-" * 70)
        
        # 按平均准确率下降排序
        sorted_types = sorted(type_stats.items(), key=lambda x: x[1]['avg_drop'], reverse=True)
        
        for exp_type, stats in sorted_types:
            report.append(f"\n{stats['name']}:")
            report.append(f"  强度设置: {stats['strengths']}")
            report.append(f"  平均测试准确率: {stats['avg_acc']:.4f}")
            report.append(f"  准确率范围: [{stats['min_acc']:.4f}, {stats['max_acc']:.4f}]")
            report.append(f"  平均准确率下降: {stats['avg_drop']:.4f}")
            report.append(f"  最大准确率下降: {stats['max_drop']:.4f}")
        
        # 找出影响最大的扰动
        if sorted_types:
            max_type = sorted_types[0]
            report.append("\n【结论】")
            report.append("-" * 70)
            report.append(f"对模型性能影响最大的扰动类型是: {max_type[1]['name']}")
            report.append(f"  平均准确率下降: {max_type[1]['avg_drop']:.4f}")
            report.append(f"  最大准确率下降: {max_type[1]['max_drop']:.4f}")
            
            # 分析原因
            report.append("\n【分析】")
            report.append("-" * 70)
            report.append("1. 随机删边: 减少了图中的信息传播路径，可能导致模型无法有效聚合邻居信息。")
            report.append("2. 随机加边: 引入了噪声连接，可能干扰模型的特征学习过程。")
            report.append("3. 局部重连: 改变了图的局部结构，可能破坏了原有的社区结构和特征传播模式。")
            report.append("\n总体而言，图结构的扰动会显著影响GCN的性能，因为GCN依赖于")
            report.append("图结构进行特征聚合和信息传播。不同类型的扰动对模型的影响程度")
            report.append("取决于扰动如何改变图的关键结构特性（如度分布、社区结构等）。")
    
    report.append("\n" + "=" * 70)
    report.append("实验报告结束")
    report.append("=" * 70)
    
    # 保存报告
    report_text = "\n".join(report)
    with open(os.path.join(FIGURES_DIR, 'experiment_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(report_text)
    return report_text

def main():
    """
    主函数
    """
    print("=" * 60)
    print("开始可视化实验结果")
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
    
    # 绘制训练曲线
    plot_training_curves(results)
    
    # 绘制测试结果对比
    plot_test_comparison(results)
    
    # 绘制扰动强度影响
    plot_strength_effect(results)
    
    # 生成总结报告
    generate_summary_report(results)
    
    print("\n" + "=" * 60)
    print("可视化完成！")
    print(f"图形已保存到 {FIGURES_DIR}/ 目录")
    print("=" * 60)

if __name__ == '__main__':
    main()
