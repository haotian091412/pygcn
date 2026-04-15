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
print(f"Using {'3D' if args.use_3d else '2D'} coordinates")
print("\n" + "="*70)
print("NOTE: 3D坐标使用RDKit的ETKDG构象生成 + MMFF优化")
print("这可能比2D坐标需要更长的处理时间...")
print("="*70 + "\n")

all_results = {}
datasets = ['bbbp', 'esol', 'freesolv']

for dataset in datasets:
    results = run_experiment(dataset, args, device)
    if results:
        all_results[dataset] = results

print(f"\n{'='*70}")
print("FINAL SUMMARY OF ALL RESULTS (SGCN with 3D Spatial Coordinates)")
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
print("2D vs 3D Coordinates Comparison")
print(f"{'='*70}")
print("""
2D坐标 vs 3D坐标的区别：

1. **2D坐标** (Compute2DCoords):
   - 快速生成分子的2D布局
   - 主要用于可视化
   - 不反映真实的3D构象
   - 计算速度快

2. **3D坐标** (ETKDG + MMFF):
   - 使用距离几何方法生成初始构象
   - 使用MMFF力场进行能量优化
   - 更接近真实的分子构象
   - 计算时间较长
   - 可能包含多个构象（这里使用最低能量构象）

3. **对SGCN的影响**:
   - 3D坐标提供更丰富的空间信息
   - 原子间的真实距离和角度
   - 可能更好地捕捉分子的空间相互作用
   - 但也可能引入构象多样性的问题
""")
print(f"\n{'='*70}")
print("Experiment completed!")
print(f"{'='*70}")
