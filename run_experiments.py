#!/usr/bin/env python
"""
主实验脚本：运行所有噪声扰动实验
"""

import os
import subprocess
import json
import numpy as np

# 实验配置
EXPERIMENTS = {
    'removal': {
        'name': '随机删边实验',
        'strengths': [0.02, 0.05, 0.1],  # 三种强度：2%, 5%, 10%
        'description': '随机删除图中的边，强度表示删除边的比例'
    },
    'addition': {
        'name': '随机加边实验',
        'strengths': [0.02, 0.05, 0.1],  # 三种强度：2%, 5%, 10%
        'description': '随机添加图中的边，强度表示添加边的比例（相对于现有边数）'
    },
    'rewiring': {
        'name': '局部重连实验',
        'strengths': [0.02, 0.05, 0.08, 0.1],  # 四种强度：2%, 5%, 8%, 10%
        'description': '局部重连图中的边，强度表示重连边的比例'
    }
}

# 结果目录
RESULTS_DIR = 'results'

def run_experiment(perturbation_type, strength, output_file):
    """
    运行单个实验
    """
    cmd = [
        'python', '-m', 'pygcn.experiment',
        '--perturbation_type', perturbation_type,
        '--perturbation_strength', str(strength),
        '--output_file', output_file,
        '--no-cuda'  # 使用CPU运行，确保兼容性
    ]
    
    print(f"运行命令: {' '.join(cmd)}")
    print(f"实验类型: {perturbation_type}, 强度: {strength}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"实验失败!")
        print(f"错误输出: {result.stderr}")
        return False
    
    print(f"标准输出: {result.stdout}")
    return True

def run_baseline():
    """
    运行基线实验（无扰动）
    """
    output_file = os.path.join(RESULTS_DIR, 'baseline.json')
    cmd = [
        'python', '-m', 'pygcn.experiment',
        '--perturbation_type', 'none',
        '--perturbation_strength', '0.0',
        '--output_file', output_file,
        '--no-cuda'
    ]
    
    print(f"运行基线实验...")
    print(f"命令: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"基线实验失败!")
        print(f"错误输出: {result.stderr}")
        return False
    
    print(f"标准输出: {result.stdout}")
    return True

def main():
    """
    主函数
    """
    # 创建结果目录
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
        print(f"创建结果目录: {RESULTS_DIR}")
    
    print("=" * 60)
    print("开始运行GCN噪声扰动鲁棒性实验")
    print("=" * 60)
    
    # 首先运行基线实验
    print("\n" + "=" * 60)
    print("1. 运行基线实验（无扰动）")
    print("=" * 60)
    
    if not run_baseline():
        print("基线实验失败，停止后续实验")
        return
    
    print("\n基线实验完成！请检查结果是否正确。")
    print("如果正确，请回复'继续'以进行下一个实验。")
    
    # 等待用户确认
    user_input = input("\n请确认基线实验结果是否正确（输入'继续'以进行下一个实验）: ")
    if user_input.lower() != '继续':
        print("实验停止。")
        return
    
    # 运行随机删边实验
    print("\n" + "=" * 60)
    print("2. 运行随机删边实验")
    print("=" * 60)
    
    removal_config = EXPERIMENTS['removal']
    print(f"实验名称: {removal_config['name']}")
    print(f"实验描述: {removal_config['description']}")
    print(f"强度设置: {removal_config['strengths']}")
    
    for strength in removal_config['strengths']:
        output_file = os.path.join(RESULTS_DIR, f'removal_{strength}.json')
        print(f"\n--- 运行删边实验，强度: {strength} ---")
        
        if not run_experiment('removal', strength, output_file):
            print(f"删边实验（强度 {strength}）失败")
            return
        
        print(f"删边实验（强度 {strength}）完成！")
        print(f"结果保存到: {output_file}")
        
        # 等待用户确认
        user_input = input(f"\n请确认删边实验（强度 {strength}）结果是否正确（输入'继续'以进行下一个实验）: ")
        if user_input.lower() != '继续':
            print("实验停止。")
            return
    
    print("\n随机删边实验全部完成！")
    
    # 运行随机加边实验
    print("\n" + "=" * 60)
    print("3. 运行随机加边实验")
    print("=" * 60)
    
    addition_config = EXPERIMENTS['addition']
    print(f"实验名称: {addition_config['name']}")
    print(f"实验描述: {addition_config['description']}")
    print(f"强度设置: {addition_config['strengths']}")
    
    for strength in addition_config['strengths']:
        output_file = os.path.join(RESULTS_DIR, f'addition_{strength}.json')
        print(f"\n--- 运行加边实验，强度: {strength} ---")
        
        if not run_experiment('addition', strength, output_file):
            print(f"加边实验（强度 {strength}）失败")
            return
        
        print(f"加边实验（强度 {strength}）完成！")
        print(f"结果保存到: {output_file}")
        
        # 等待用户确认
        user_input = input(f"\n请确认加边实验（强度 {strength}）结果是否正确（输入'继续'以进行下一个实验）: ")
        if user_input.lower() != '继续':
            print("实验停止。")
            return
    
    print("\n随机加边实验全部完成！")
    
    # 运行局部重连实验
    print("\n" + "=" * 60)
    print("4. 运行局部重连实验")
    print("=" * 60)
    
    rewiring_config = EXPERIMENTS['rewiring']
    print(f"实验名称: {rewiring_config['name']}")
    print(f"实验描述: {rewiring_config['description']}")
    print(f"强度设置: {rewiring_config['strengths']}")
    
    for strength in rewiring_config['strengths']:
        output_file = os.path.join(RESULTS_DIR, f'rewiring_{strength}.json')
        print(f"\n--- 运行重连实验，强度: {strength} ---")
        
        if not run_experiment('rewiring', strength, output_file):
            print(f"重连实验（强度 {strength}）失败")
            return
        
        print(f"重连实验（强度 {strength}）完成！")
        print(f"结果保存到: {output_file}")
        
        # 等待用户确认
        user_input = input(f"\n请确认重连实验（强度 {strength}）结果是否正确（输入'继续'以进行下一个实验）: ")
        if user_input.lower() != '继续':
            print("实验停止。")
            return
    
    print("\n" + "=" * 60)
    print("所有实验完成！")
    print("=" * 60)
    
    # 汇总结果
    print("\n实验结果汇总:")
    print("-" * 60)
    
    # 读取基线结果
    baseline_file = os.path.join(RESULTS_DIR, 'baseline.json')
    with open(baseline_file, 'r') as f:
        baseline = json.load(f)
    
    print(f"\n基线实验（无扰动）:")
    print(f"  测试准确率: {baseline['test_acc']:.4f}")
    print(f"  测试损失: {baseline['test_loss']:.4f}")
    
    # 读取所有实验结果
    for exp_type, config in EXPERIMENTS.items():
        print(f"\n{config['name']}:")
        for strength in config['strengths']:
            result_file = os.path.join(RESULTS_DIR, f'{exp_type}_{strength}.json')
            if os.path.exists(result_file):
                with open(result_file, 'r') as f:
                    result = json.load(f)
                
                acc_drop = baseline['test_acc'] - result['test_acc']
                print(f"  强度 {strength}:")
                print(f"    测试准确率: {result['test_acc']:.4f} (下降: {acc_drop:.4f})")
                print(f"    测试损失: {result['test_loss']:.4f}")
    
    print("\n" + "-" * 60)
    print("实验结果已保存到 results/ 目录")
    print("接下来可以运行可视化脚本进行数据分析")

if __name__ == '__main__':
    main()
