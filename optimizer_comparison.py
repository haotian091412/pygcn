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

import sys
# 添加项目路径
sys.path.insert(0, '/Users/haotianma/Documents/gsb_project/0225/kimi/pygcn')

# 切换到正确的工作目录
os.chdir('/Users/haotianma/Documents/gsb_project/0225/kimi/pygcn')

from pygcn.utils import load_data, accuracy
from pygcn.models import GCN

# 设置随机种子确保可重复性
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 训练设置
parser = argparse.ArgumentParser()
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='Disables CUDA training.')
parser.add_argument('--fastmode', action='store_true', default=False,
                    help='Validate during training pass.')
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

def train_epoch(model, optimizer, features, adj, labels, idx_train, idx_val):
    """训练一个epoch"""
    t = time.time()
    model.train()
    optimizer.zero_grad()
    output = model(features, adj)
    loss_train = F.nll_loss(output[idx_train], labels[idx_train])
    acc_train = accuracy(output[idx_train], labels[idx_train])
    loss_train.backward()
    optimizer.step()

    # 验证
    model.eval()
    output = model(features, adj)
    loss_val = F.nll_loss(output[idx_val], labels[idx_val])
    acc_val = accuracy(output[idx_val], labels[idx_val])
    
    epoch_time = time.time() - t
    
    return {
        'loss_train': loss_train.item(),
        'acc_train': acc_train.item(),
        'loss_val': loss_val.item(),
        'acc_val': acc_val.item(),
        'time': epoch_time
    }

def test_model(model, features, adj, labels, idx_test):
    """测试模型"""
    model.eval()
    output = model(features, adj)
    loss_test = F.nll_loss(output[idx_test], labels[idx_test])
    acc_test = accuracy(output[idx_test], labels[idx_test])
    return {
        'loss_test': loss_test.item(),
        'acc_test': acc_test.item()
    }

def create_optimizer(optimizer_name, model_parameters, lr, weight_decay):
    """根据名称创建优化器"""
    if optimizer_name == 'Adam':
        return optim.Adam(model_parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'SGD':
        return optim.SGD(model_parameters, lr=lr, weight_decay=weight_decay, momentum=0.9)
    elif optimizer_name == 'RMSprop':
        return optim.RMSprop(model_parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'Adagrad':
        return optim.Adagrad(model_parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'AdamW':
        return optim.AdamW(model_parameters, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

def run_experiment(optimizer_name, features, adj, labels, idx_train, idx_val, idx_test, args):
    """运行单个优化器的实验"""
    print(f"\n{'='*50}")
    print(f"Running experiment with optimizer: {optimizer_name}")
    print(f"{'='*50}")
    
    # 重新设置随机种子以确保公平比较
    set_seed(args.seed)
    
    # 创建模型
    model = GCN(nfeat=features.shape[1],
                nhid=args.hidden,
                nclass=labels.max().item() + 1,
                dropout=args.dropout)
    
    # 创建优化器
    optimizer = create_optimizer(optimizer_name, model.parameters(), args.lr, args.weight_decay)
    
    if args.cuda:
        model.cuda()
        features = features.cuda()
        adj = adj.cuda()
        labels = labels.cuda()
        idx_train = idx_train.cuda()
        idx_val = idx_val.cuda()
        idx_test = idx_test.cuda()
    
    # 记录训练过程
    history = {
        'optimizer': optimizer_name,
        'loss_train': [],
        'acc_train': [],
        'loss_val': [],
        'acc_val': [],
        'epoch_time': [],
        'epochs': []
    }
    
    # 训练模型
    total_time = 0
    for epoch in range(args.epochs):
        result = train_epoch(model, optimizer, features, adj, labels, idx_train, idx_val)
        
        history['loss_train'].append(result['loss_train'])
        history['acc_train'].append(result['acc_train'])
        history['loss_val'].append(result['loss_val'])
        history['acc_val'].append(result['acc_val'])
        history['epoch_time'].append(result['time'])
        history['epochs'].append(epoch + 1)
        total_time += result['time']
        
        if (epoch + 1) % 20 == 0:
            print(f'Epoch: {epoch+1:04d}, '
                  f'loss_train: {result["loss_train"]:.4f}, '
                  f'acc_train: {result["acc_train"]:.4f}, '
                  f'loss_val: {result["loss_val"]:.4f}, '
                  f'acc_val: {result["acc_val"]:.4f}, '
                  f'time: {result["time"]:.4f}s')
    
    # 测试模型
    test_result = test_model(model, features, adj, labels, idx_test)
    
    history['loss_test'] = test_result['loss_test']
    history['acc_test'] = test_result['acc_test']
    history['total_time'] = total_time
    history['avg_epoch_time'] = total_time / args.epochs
    
    print(f"\nTest set results:")
    print(f"  loss= {test_result['loss_test']:.4f}")
    print(f"  accuracy= {test_result['acc_test']:.4f}")
    print(f"  total training time= {total_time:.4f}s")
    print(f"  avg epoch time= {total_time/args.epochs:.4f}s")
    
    return history

def main():
    # 加载数据 - 使用正确的路径
    adj, features, labels, idx_train, idx_val, idx_test = load_data(path="data/cora/")
    
    # 要测试的优化器列表
    optimizers = ['Adam', 'SGD', 'RMSprop', 'Adagrad', 'AdamW']
    
    # 存储所有结果
    all_results = {}
    
    # 运行所有优化器的实验
    for opt_name in optimizers:
        history = run_experiment(opt_name, features, adj, labels, idx_train, idx_val, idx_test, args)
        all_results[opt_name] = history
    
    # 保存结果到JSON文件
    results_dir = 'results'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    with open(os.path.join(results_dir, 'optimizer_comparison_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*50}")
    print("所有实验完成！结果已保存到 results/optimizer_comparison_results.json")
    print(f"{'='*50}")
    
    # 打印对比总结
    print("\n优化器对比总结:")
    print("-" * 80)
    print(f"{'Optimizer':<12} {'Test Acc':<12} {'Test Loss':<12} {'Total Time(s)':<15} {'Avg Epoch(s)':<15}")
    print("-" * 80)
    for opt_name in optimizers:
        result = all_results[opt_name]
        print(f"{opt_name:<12} {result['acc_test']:<12.4f} {result['loss_test']:<12.4f} "
              f"{result['total_time']:<15.4f} {result['avg_epoch_time']:<15.4f}")
    print("-" * 80)

if __name__ == '__main__':
    main()
