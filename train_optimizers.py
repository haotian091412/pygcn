from __future__ import division
from __future__ import print_function

import time
import argparse
import numpy as np
import json
import os
import sys

# Add the parent directory to the path so we can import pygcn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import torch.optim as optim

from pygcn.utils import load_data, accuracy
from pygcn.models import GCN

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
parser.add_argument('--optimizer', type=str, default='adam',
                    choices=['adam', 'sgd', 'rmsprop', 'adagrad', 'adadelta'],
                    help='Optimizer to use.')
parser.add_argument('--output_dir', type=str, default='./results',
                    help='Directory to save results.')

args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()

np.random.seed(args.seed)
torch.manual_seed(args.seed)
if args.cuda:
    torch.cuda.manual_seed(args.seed)

# Create output directory
os.makedirs(args.output_dir, exist_ok=True)

# Load data
adj, features, labels, idx_train, idx_val, idx_test = load_data()

# Model and optimizer
model = GCN(nfeat=features.shape[1],
            nhid=args.hidden,
            nclass=labels.max().item() + 1,
            dropout=args.dropout)

# Select optimizer
if args.optimizer == 'adam':
    optimizer = optim.Adam(model.parameters(),
                           lr=args.lr, weight_decay=args.weight_decay)
elif args.optimizer == 'sgd':
    optimizer = optim.SGD(model.parameters(),
                         lr=args.lr, weight_decay=args.weight_decay,
                         momentum=0.9)
elif args.optimizer == 'rmsprop':
    optimizer = optim.RMSprop(model.parameters(),
                             lr=args.lr, weight_decay=args.weight_decay)
elif args.optimizer == 'adagrad':
    optimizer = optim.Adagrad(model.parameters(),
                             lr=args.lr, weight_decay=args.weight_decay)
elif args.optimizer == 'adadelta':
    optimizer = optim.Adadelta(model.parameters(),
                              lr=args.lr, weight_decay=args.weight_decay)

if args.cuda:
    model.cuda()
    features = features.cuda()
    adj = adj.cuda()
    labels = labels.cuda()
    idx_train = idx_train.cuda()
    idx_val = idx_val.cuda()
    idx_test = idx_test.cuda()

# Training history
history = {
    'optimizer': args.optimizer,
    'epochs': args.epochs,
    'lr': args.lr,
    'weight_decay': args.weight_decay,
    'hidden': args.hidden,
    'dropout': args.dropout,
    'loss_train': [],
    'acc_train': [],
    'loss_val': [],
    'acc_val': [],
    'epoch_time': [],
    'total_time': 0,
    'test_loss': 0,
    'test_acc': 0
}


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
    
    epoch_time = time.time() - t
    
    # Record history
    history['loss_train'].append(loss_train.item())
    history['acc_train'].append(acc_train.item())
    history['loss_val'].append(loss_val.item())
    history['acc_val'].append(acc_val.item())
    history['epoch_time'].append(epoch_time)
    
    print('Epoch: {:04d}'.format(epoch+1),
          'loss_train: {:.4f}'.format(loss_train.item()),
          'acc_train: {:.4f}'.format(acc_train.item()),
          'loss_val: {:.4f}'.format(loss_val.item()),
          'acc_val: {:.4f}'.format(acc_val.item()),
          'time: {:.4f}s'.format(epoch_time))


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
for epoch in range(args.epochs):
    train(epoch)
total_time = time.time() - t_total
history['total_time'] = total_time
print("Optimization Finished!")
print("Total time elapsed: {:.4f}s".format(total_time))

# Testing
test_loss, test_acc = test()
history['test_loss'] = test_loss
history['test_acc'] = test_acc

# Save results
output_file = os.path.join(args.output_dir, f'{args.optimizer}_results.json')
with open(output_file, 'w') as f:
    json.dump(history, f, indent=2)
print(f"Results saved to {output_file}")
