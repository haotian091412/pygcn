import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.insert(0, '/Users/haotianma/Documents/gsb_project/solo/4/pygcn')

from pygcn.train_sgcn import run_experiment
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
        self.use_3d = True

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
print(f"Using 3D coordinates (cached)")
print("\n" + "="*70)
print("NOTE: Using precomputed 3D coordinates from cache")
print("This should be much faster than generating coordinates on the fly")
print("="*70 + "\n")

all_results = {}
datasets = ['bbbp', 'esol', 'freesolv']

for dataset in datasets:
    results = run_experiment(dataset, args, device)
    if results:
        all_results[dataset] = results

print(f"\n{'='*70}")
print("FINAL SUMMARY OF ALL RESULTS (SGCN with 3D Coordinates - Cached)")
print(f"{'='*70}")

for dataset, results in all_results.items():
    print(f"\n{dataset.upper()} Dataset (3D Coordinates):")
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
print("2D vs 3D Coordinates Comparison Summary")
print(f"{'='*70}")
print("""
Previous 2D Coordinates Results:
  BBBP:  Test Accuracy = 0.6127
  ESOL:  Test RMSE = 0.3920, Test MAE = 0.3101
  FreeSolv: Test RMSE = 0.4422, Test MAE = 0.3530

Current 3D Coordinates Results:
  (See above)

Key Differences:
1. 2D坐标: 使用RDKit的Compute2DCoords()生成分子布局
   - 快速生成
   - 主要用于可视化
   - 包含相对空间位置信息

2. 3D坐标: 使用ETKDG构象生成 + MMFF力场优化
   - 更接近真实分子构象
   - 包含真实的键长、键角、二面角信息
   - 计算时间较长（已预计算并缓存）

3. RDKit警告处理:
   - 已设置RDLogger级别为ERROR，抑制警告输出
   - 包括"not removing hydrogen atom without neighbors"等警告
""")
print(f"\n{'='*70}")
print("Experiment completed!")
print(f"{'='*70}")
