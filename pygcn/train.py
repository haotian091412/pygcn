from __future__ import division
from __future__ import print_function

import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
import os

import tensorflow as tf
from tensorflow.keras import optimizers, losses

from pygcn.utils import load_data, accuracy
from pygcn.models import GCN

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
parser.add_argument('--dataset', type=str, default='cora',
                    help='Dataset to use: cora, citeseer, pubmed, karate')

args = parser.parse_args()
args.cuda = not args.no_cuda and tf.config.list_physical_devices('GPU')

np.random.seed(args.seed)
tf.random.set_seed(args.seed)

if args.cuda:
    print("Using GPU for training")
else:
    print("Using CPU for training")

adj, features, labels, idx_train, idx_val, idx_test = load_data(args.dataset)

idx_train_np = idx_train.numpy()
idx_val_np = idx_val.numpy()
idx_test_np = idx_test.numpy()

model = GCN(nfeat=features.shape[1],
            nhid=args.hidden,
            nclass=labels.numpy().max() + 1,
            dropout=args.dropout)

optimizer = optimizers.Adam(learning_rate=args.lr)
loss_fn = losses.SparseCategoricalCrossentropy(from_logits=False)

train_loss_history = []
train_acc_history = []
val_loss_history = []
val_acc_history = []


def train_step(features, adj, labels, idx_train_np):
    with tf.GradientTape() as tape:
        output = model([features, adj], training=True)
        loss_train = loss_fn(tf.gather(labels, idx_train_np), 
                            tf.gather(output, idx_train_np))
        
        l2_loss = tf.add_n([tf.nn.l2_loss(v) for v in model.trainable_variables 
                           if 'bias' not in v.name]) * args.weight_decay
        loss_train += l2_loss
        
        acc_train = accuracy(tf.gather(output, idx_train_np), 
                            tf.gather(labels, idx_train_np))
    
    gradients = tape.gradient(loss_train, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    return loss_train, acc_train


def test_step(features, adj, labels, idx_np):
    output = model([features, adj], training=False)
    loss = loss_fn(tf.gather(labels, idx_np), tf.gather(output, idx_np))
    acc = accuracy(tf.gather(output, idx_np), tf.gather(labels, idx_np))
    return loss, acc


def train(epoch):
    t = time.time()
    
    loss_train, acc_train = train_step(features, adj, labels, idx_train_np)
    
    if not args.fastmode:
        loss_val, acc_val = test_step(features, adj, labels, idx_val_np)
    else:
        loss_val, acc_val = loss_train, acc_train
    
    train_loss_history.append(loss_train.numpy())
    train_acc_history.append(acc_train.numpy())
    val_loss_history.append(loss_val.numpy())
    val_acc_history.append(acc_val.numpy())
    
    print('Epoch: {:04d}'.format(epoch+1),
          'loss_train: {:.4f}'.format(loss_train.numpy()),
          'acc_train: {:.4f}'.format(acc_train.numpy()),
          'loss_val: {:.4f}'.format(loss_val.numpy()),
          'acc_val: {:.4f}'.format(acc_val.numpy()),
          'time: {:.4f}s'.format(time.time() - t))


def test():
    loss_test, acc_test = test_step(features, adj, labels, idx_test_np)
    print("Test set results:",
          "loss= {:.4f}".format(loss_test.numpy()),
          "accuracy= {:.4f}".format(acc_test.numpy()))
    return loss_test.numpy(), acc_test.numpy()


def plot_training_history():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(train_loss_history, label='Train Loss')
    axes[0].plot(val_loss_history, label='Val Loss')
    axes[0].set_title(f'Training and Validation Loss ({args.dataset})')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(train_acc_history, label='Train Accuracy')
    axes[1].plot(val_acc_history, label='Val Accuracy')
    axes[1].set_title(f'Training and Validation Accuracy ({args.dataset})')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(f'training_history_{args.dataset}.png', dpi=150)
    print(f"Training history plot saved as training_history_{args.dataset}.png")
    plt.close()


if __name__ == '__main__':
    print(f"Training on {args.dataset} dataset...")
    t_total = time.time()
    for epoch in range(args.epochs):
        train(epoch)
    print("Optimization Finished!")
    print("Total time elapsed: {:.4f}s".format(time.time() - t_total))
    
    test_loss, test_acc = test()
    
    plot_training_history()
    
    print(f"\nFinal Results for {args.dataset}:")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")
