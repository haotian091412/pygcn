from __future__ import division
from __future__ import print_function

import time
import argparse
import numpy as np
import json
import os
import scipy.sparse as sp

import torch
import torch.nn.functional as F
import torch.optim as optim

# 获取当前文件所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 项目根目录
project_root = os.path.dirname(current_dir)
# 数据目录
data_dir = os.path.join(project_root, 'data', 'cora')

from pygcn.utils import load_data, accuracy, normalize, sparse_mx_to_torch_sparse_tensor
from pygcn.models import GCN
from pygcn.perturbations import (
    random_edge_removal, 
    random_edge_addition, 
    local_rewiring,
    normalize_adj
)

# Training settings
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
parser.add_argument('--perturbation_type', type=str, default='none',
                    choices=['none', 'removal', 'addition', 'rewiring'],
                    help='Type of perturbation to apply.')
parser.add_argument('--perturbation_strength', type=float, default=0.0,
                    help='Strength of perturbation (ratio).')
parser.add_argument('--output_file', type=str, default='results.json',
                    help='Output file to save results.')

args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()

np.random.seed(args.seed)
torch.manual_seed(args.seed)
if args.cuda:
    torch.cuda.manual_seed(args.seed)

# Load data with correct path
adj, features, labels, idx_train, idx_val, idx_test = load_data(path=os.path.join(data_dir, ''))

# Apply perturbation if specified
if args.perturbation_type != 'none':
    print(f"Applying {args.perturbation_type} perturbation with strength {args.perturbation_strength}")
    
    # Convert adj to scipy sparse matrix for perturbation
    adj_dense = adj.to_dense().cpu().numpy()
    
    if args.perturbation_type == 'removal':
        perturbed_adj = random_edge_removal(adj_dense, args.perturbation_strength, args.seed)
    elif args.perturbation_type == 'addition':
        perturbed_adj = random_edge_addition(adj_dense, args.perturbation_strength, args.seed)
    elif args.perturbation_type == 'rewiring':
        perturbed_adj = local_rewiring(adj_dense, args.perturbation_strength, args.seed)
    
    # Add self-loops and convert to sparse matrix
    perturbed_adj = perturbed_adj + sp.eye(perturbed_adj.shape[0])
    perturbed_adj = sp.csr_matrix(perturbed_adj)
    
    # Normalize the perturbed adjacency matrix
    perturbed_adj = normalize(perturbed_adj)
    
    # Convert back to torch sparse tensor
    adj = sparse_mx_to_torch_sparse_tensor(perturbed_adj)

# Model and optimizer
model = GCN(nfeat=features.shape[1],
            nhid=args.hidden,
            nclass=labels.max().item() + 1,
            dropout=args.dropout)
optimizer = optim.Adam(model.parameters(),
                       lr=args.lr, weight_decay=args.weight_decay)

if args.cuda:
    model.cuda()
    features = features.cuda()
    adj = adj.cuda()
    labels = labels.cuda()
    idx_train = idx_train.cuda()
    idx_val = idx_val.cuda()
    idx_test = idx_test.cuda()


def train(epoch):
    t = time.time()
    model.train()
    optimizer.zero_grad()
    output = model(features, adj)
    loss_train = F.nll_loss(output[idx_train], labels[idx_train])
    acc_train = accuracy(output[idx_train], labels[idx_train])
    loss_train.backward()
    optimizer.step()

    if not args.fastmode:
        # Evaluate validation set performance separately,
        # deactivates dropout during validation run.
        model.eval()
        output = model(features, adj)

    loss_val = F.nll_loss(output[idx_val], labels[idx_val])
    acc_val = accuracy(output[idx_val], labels[idx_val])
    print('Epoch: {:04d}'.format(epoch+1),
          'loss_train: {:.4f}'.format(loss_train.item()),
          'acc_train: {:.4f}'.format(acc_train.item()),
          'loss_val: {:.4f}'.format(loss_val.item()),
          'acc_val: {:.4f}'.format(acc_val.item()),
          'time: {:.4f}s'.format(time.time() - t))
    
    return loss_train.item(), acc_train.item(), loss_val.item(), acc_val.item()


def test():
    model.eval()
    output = model(features, adj)
    loss_test = F.nll_loss(output[idx_test], labels[idx_test])
    acc_test = accuracy(output[idx_test], labels[idx_test])
    print("Test set results:",
          "loss= {:.4f}".format(loss_test.item()),
          "accuracy= {:.4f}".format(acc_test.item()))
    
    return loss_test.item(), acc_test.item()


# Train model
t_total = time.time()
train_losses = []
train_accs = []
val_losses = []
val_accs = []

for epoch in range(args.epochs):
    loss_train, acc_train, loss_val, acc_val = train(epoch)
    train_losses.append(loss_train)
    train_accs.append(acc_train)
    val_losses.append(loss_val)
    val_accs.append(acc_val)

print("Optimization Finished!")
print("Total time elapsed: {:.4f}s".format(time.time() - t_total))

# Testing
loss_test, acc_test = test()

# Save results
results = {
    'perturbation_type': args.perturbation_type,
    'perturbation_strength': args.perturbation_strength,
    'train_losses': train_losses,
    'train_accs': train_accs,
    'val_losses': val_losses,
    'val_accs': val_accs,
    'test_loss': loss_test,
    'test_acc': acc_test,
    'epochs': args.epochs,
    'seed': args.seed
}

# Create output directory if it doesn't exist
output_dir = os.path.dirname(args.output_file)
if output_dir and not os.path.exists(output_dir):
    os.makedirs(output_dir)

with open(args.output_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"Results saved to {args.output_file}")
