import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.insert(0, '/Users/haotianma/Documents/gsb_project/solo/4/pygcn')

from pygcn.train_sgcn import run_experiment
import argparse
import torch
import numpy as np

class Args:
    def __init__(self):
        self.no_cuda = False
        self.seed = 42
        self.epochs = 200
        self.lr = 0.001
        self.weight_decay = 1e-4
        self.hidden = 128
        self.dropout = 0.3
        self.batch_size = 32
        self.model = 'sgcn'
        self.use_3d = False

args = Args()
args.cuda = not args.no_cuda and torch.cuda.is_available()

np.random.seed(args.seed)
torch.manual_seed(args.seed)
if args.cuda:
    torch.cuda.manual_seed(args.seed)

device = torch.device('cuda' if args.cuda else 'cpu')
print(f"Using device: {device}")
print(f"Model: {args.model}")
print(f"Epochs: {args.epochs}")
print(f"Hidden units: {args.hidden}")
print(f"Dropout: {args.dropout}")
print(f"Using {'3D' if args.use_3d else '2D'} coordinates")

all_results = {}
datasets = ['bbbp', 'esol', 'freesolv']

for dataset in datasets:
    results = run_experiment(dataset, args, device)
    if results:
        all_results[dataset] = results

print(f"\n{'='*70}")
print("FINAL SUMMARY OF ALL RESULTS (SGCN with Spatial Coordinates)")
print(f"{'='*70}")

for dataset, results in all_results.items():
    print(f"\n{dataset.upper()} Dataset:")
    print(f"  {'-'*50}")
    if results['task_type'] == 'classification':
        print(f"  Task Type: Classification")
        print(f"  Train Accuracy: {results['train_acc']:.4f}")
        print(f"  Val Accuracy:   {results['val_acc']:.4f}")
        print(f"  Test Accuracy:  {results['test_acc']:.4f}")
        print(f"  Test Loss:      {results['test_loss']:.4f}")
    else:
        print(f"  Task Type: Regression")
        print(f"  Train RMSE: {results['train_rmse']:.4f}")
        print(f"  Val RMSE:   {results['val_rmse']:.4f}")
        print(f"  Test RMSE:  {results['test_rmse']:.4f}")
        print(f"  Test MAE:   {results['test_mae']:.4f}")
        print(f"  Test Loss:  {results['test_loss']:.4f}")

print(f"\n{'='*70}")
print("SGCN vs GCN: Key Difference")
print(f"{'='*70}")
print("""
SGCN (Spatial Graph Convolutional Networks) 与 GCN 的主要区别：

1. **空间坐标输入**: SGCN额外接收节点的空间坐标作为输入
   - GCN: 只使用节点特征和邻接矩阵
   - SGCN: 使用节点特征 + 邻接矩阵 + 空间坐标

2. **空间感知的图卷积**:
   - 在标准GCN卷积的基础上，SGCN通过MLP处理空间坐标
   - 使用可学习的参数alpha来平衡标准GCN特征和空间特征
   - 公式: output = alpha * gcn_output + (1 - alpha) * spatial_output

3. **实现细节**:
   - SpatialGraphConvolution层包含:
     * 标准GCN权重矩阵
     * 空间坐标MLP (spatial_dim -> hidden -> hidden)
     * 可学习的平衡参数alpha
   - 空间特征也通过邻接矩阵进行聚合，然后与GCN特征融合

4. **分子数据集的空间坐标**:
   - 使用RDKit从SMILES生成2D或3D坐标
   - 2D坐标: 使用Compute2DCoords()
   - 3D坐标: 使用ETKDG构象生成 + MMFF优化
""")
print(f"\n{'='*70}")
print("Experiment completed!")
print(f"{'='*70}")
