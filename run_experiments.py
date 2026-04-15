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
        self.epochs = 100
        self.lr = 0.001
        self.weight_decay = 5e-4
        self.hidden = 64
        self.dropout = 0.5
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
print(f"Using {'3D' if args.use_3d else '2D'} coordinates")

all_results = {}
datasets = ['bbbp', 'esol', 'freesolv']

for dataset in datasets:
    results = run_experiment(dataset, args, device)
    if results:
        all_results[dataset] = results

print(f"\n{'='*60}")
print("FINAL SUMMARY OF ALL RESULTS")
print(f"{'='*60}")

for dataset, results in all_results.items():
    print(f"\n{dataset.upper()}:")
    if results['task_type'] == 'classification':
        print(f"  Train Accuracy: {results['train_acc']:.4f}")
        print(f"  Val Accuracy:   {results['val_acc']:.4f}")
        print(f"  Test Accuracy:  {results['test_acc']:.4f}")
        print(f"  Test Loss:      {results['test_loss']:.4f}")
    else:
        print(f"  Train RMSE: {results['train_rmse']:.4f}")
        print(f"  Val RMSE:   {results['val_rmse']:.4f}")
        print(f"  Test RMSE:  {results['test_rmse']:.4f}")
        print(f"  Test MAE:   {results['test_mae']:.4f}")
        print(f"  Test Loss:  {results['test_loss']:.4f}")

print(f"\n{'='*60}")
print("Experiment completed!")
print(f"{'='*60}")
