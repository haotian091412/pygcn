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
parser.add_argument('--datasets', type=str, default='karate,dolphins,lesmis',
                    help='Comma-separated list of datasets to compare')

args = parser.parse_args()
args.cuda = not args.no_cuda and tf.config.list_physical_devices('GPU')

np.random.seed(args.seed)
tf.random.set_seed(args.seed)

if args.cuda:
    print("Using GPU for training")
else:
    print("Using CPU for training")

datasets = args.datasets.split(',')
print(f"Comparing datasets: {datasets}")

results = {}
training_histories = {}


def train_and_evaluate(dataset_name):
    print(f"\n{'='*60}")
    print(f"Training on {dataset_name} dataset")
    print(f"{'='*60}")
    
    try:
        data = load_data(dataset_name)
    except Exception as e:
        print(f"Skipping {dataset_name} dataset - could not load: {e}")
        return None
    
    if data is None:
        print(f"Skipping {dataset_name} dataset - could not load")
        return None
    
    adj, features, labels, idx_train, idx_val, idx_test = data
    
    idx_train_np = idx_train.numpy()
    idx_val_np = idx_val.numpy()
    idx_test_np = idx_test.numpy()
    
    nfeat = features.shape[1]
    nclass = labels.numpy().max() + 1
    
    model = GCN(nfeat=nfeat,
                nhid=args.hidden,
                nclass=nclass,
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
    
    t_total = time.time()
    for epoch in range(args.epochs):
        t = time.time()
        
        loss_train, acc_train = train_step(features, adj, labels, idx_train_np)
        loss_val, acc_val = test_step(features, adj, labels, idx_val_np)
        
        train_loss_history.append(loss_train.numpy())
        train_acc_history.append(acc_train.numpy())
        val_loss_history.append(loss_val.numpy())
        val_acc_history.append(acc_val.numpy())
        
        if (epoch + 1) % 50 == 0:
            print('Epoch: {:04d}'.format(epoch+1),
                  'loss_train: {:.4f}'.format(loss_train.numpy()),
                  'acc_train: {:.4f}'.format(acc_train.numpy()),
                  'loss_val: {:.4f}'.format(loss_val.numpy()),
                  'acc_val: {:.4f}'.format(acc_val.numpy()),
                  'time: {:.4f}s'.format(time.time() - t))
    
    total_time = time.time() - t_total
    print(f"Optimization Finished! Total time: {total_time:.4f}s")
    
    loss_test, acc_test = test_step(features, adj, labels, idx_test_np)
    print(f"Test set results: loss={loss_test.numpy():.4f}, accuracy={acc_test.numpy():.4f}")
    
    history = {
        'train_loss': train_loss_history,
        'train_acc': train_acc_history,
        'val_loss': val_loss_history,
        'val_acc': val_acc_history
    }
    
    result = {
        'test_loss': loss_test.numpy(),
        'test_acc': acc_test.numpy(),
        'train_time': total_time,
        'n_nodes': features.shape[0],
        'n_features': features.shape[1],
        'n_classes': nclass
    }
    
    return result, history


def plot_comparison(results, training_histories):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    dataset_names = list(results.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(dataset_names)))
    
    for i, dataset in enumerate(dataset_names):
        history = training_histories[dataset]
        color = colors[i]
        
        axes[0, 0].plot(history['train_loss'], label=dataset, color=color, alpha=0.7)
        axes[0, 1].plot(history['train_acc'], label=dataset, color=color, alpha=0.7)
        axes[1, 0].plot(history['val_loss'], label=dataset, color=color, alpha=0.7)
        axes[1, 1].plot(history['val_acc'], label=dataset, color=color, alpha=0.7)
    
    axes[0, 0].set_title('Training Loss Comparison')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    axes[0, 1].set_title('Training Accuracy Comparison')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    axes[1, 0].set_title('Validation Loss Comparison')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    axes[1, 1].set_title('Validation Accuracy Comparison')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_comparison.png', dpi=150)
    print("Training comparison plot saved as training_comparison.png")
    plt.close()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    test_accs = [results[ds]['test_acc'] for ds in dataset_names]
    test_losses = [results[ds]['test_loss'] for ds in dataset_names]
    train_times = [results[ds]['train_time'] for ds in dataset_names]
    
    x_pos = np.arange(len(dataset_names))
    width = 0.6
    
    axes[0].bar(x_pos, test_accs, width, color=colors, alpha=0.7)
    axes[0].set_title('Test Accuracy Comparison')
    axes[0].set_xlabel('Dataset')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(dataset_names)
    axes[0].set_ylim([0, 1])
    for i, v in enumerate(test_accs):
        axes[0].text(i, v + 0.02, f'{v:.4f}', ha='center', fontsize=10)
    
    axes[1].bar(x_pos, test_losses, width, color=colors, alpha=0.7)
    axes[1].set_title('Test Loss Comparison')
    axes[1].set_xlabel('Dataset')
    axes[1].set_ylabel('Loss')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(dataset_names)
    for i, v in enumerate(test_losses):
        axes[1].text(i, v + 0.02, f'{v:.4f}', ha='center', fontsize=10)
    
    axes[2].bar(x_pos, train_times, width, color=colors, alpha=0.7)
    axes[2].set_title('Training Time Comparison')
    axes[2].set_xlabel('Dataset')
    axes[2].set_ylabel('Time (seconds)')
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(dataset_names)
    for i, v in enumerate(train_times):
        axes[2].text(i, v + 0.02, f'{v:.2f}s', ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('results_comparison.png', dpi=150)
    print("Results comparison plot saved as results_comparison.png")
    plt.close()


def print_summary(results):
    print(f"\n{'='*80}")
    print("SUMMARY OF RESULTS")
    print(f"{'='*80}")
    
    dataset_names = list(results.keys())
    
    print(f"\n{'Dataset':<15} {'Nodes':<10} {'Features':<10} {'Classes':<10} {'Test Acc':<12} {'Test Loss':<12} {'Time(s)':<10}")
    print("-" * 80)
    
    for dataset in dataset_names:
        r = results[dataset]
        print(f"{dataset:<15} {r['n_nodes']:<10} {r['n_features']:<10} {r['n_classes']:<10} "
              f"{r['test_acc']:<12.4f} {r['test_loss']:<12.4f} {r['train_time']:<10.2f}")
    
    best_acc = max(results.items(), key=lambda x: x[1]['test_acc'])
    best_loss = min(results.items(), key=lambda x: x[1]['test_loss'])
    fastest = min(results.items(), key=lambda x: x[1]['train_time'])
    
    print(f"\n{'='*80}")
    print("ANALYSIS")
    print(f"{'='*80}")
    print(f"\nBest Test Accuracy: {best_acc[0]} ({best_acc[1]['test_acc']:.4f})")
    print(f"Best Test Loss: {best_loss[0]} ({best_loss[1]['test_loss']:.4f})")
    print(f"Fastest Training: {fastest[0]} ({fastest[1]['train_time']:.2f}s)")
    
    print(f"\nPossible reasons for performance differences:")
    print("1. Dataset size and complexity:")
    for dataset in dataset_names:
        r = results[dataset]
        print(f"   - {dataset}: {r['n_nodes']} nodes, {r['n_features']} features, {r['n_classes']} classes")
    
    print("\n2. Label distribution and class separability")
    print("3. Graph structure (connectivity, density)")
    print("4. Feature quality and informativeness")
    
    print(f"\n{'='*80}")
    print("DETAILED ANALYSIS")
    print(f"{'='*80}")
    
    print(f"\nWhy {best_acc[0]} performed best:")
    print(f"  - Number of classes: {results[best_acc[0]]['n_classes']} (fewer classes = easier classification)")
    print(f"  - Feature dimension: {results[best_acc[0]]['n_features']} (more features = more information)")
    print(f"  - Training samples: {min(140, results[best_acc[0]]['n_nodes'] // 10)}")
    
    print(f"\nKey observations:")
    print("  - Karate Club is very small (34 nodes) but has clear community structure")
    print("  - Dolphins network has moderate size (62 nodes) with 2 communities")
    print("  - Les Misérables has more classes (5) making classification more challenging")


if __name__ == '__main__':
    for dataset in datasets:
        result = train_and_evaluate(dataset)
        if result is not None:
            results[dataset], training_histories[dataset] = result
    
    if results:
        plot_comparison(results, training_histories)
        print_summary(results)
    else:
        print("No datasets were successfully loaded and trained.")
