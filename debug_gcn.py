#!/usr/bin/env python3
"""
Debug script to check dataset generation and model training
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import tensorflow as tf
from pygcn.datasets import generate_pubmed_like, normalize
from pygcn.models import GCN
from pygcn.utils import accuracy
from tensorflow.keras import optimizers, losses

print("=" * 80)
print("Debugging GCN Training")
print("=" * 80)

print("\n1. Checking dataset generation...")
np.random.seed(42)

n_nodes = 5000
n_features = 500
n_classes = 3

print(f"   Nodes: {n_nodes}, Features: {n_features}, Classes: {n_classes}")

labels = np.random.randint(0, n_classes, n_nodes)
print(f"   Label distribution: {np.bincount(labels)}")

features = np.zeros((n_nodes, n_features), dtype=np.float32)
features_per_class = n_features // n_classes

print(f"\n2. Checking feature generation...")
print(f"   Features per class: {features_per_class}")

for i in range(n_nodes):
    class_idx = labels[i]
    start = class_idx * features_per_class
    end = start + features_per_class
    
    n_nonzero = np.random.randint(5, 30)
    nonzero_indices = np.random.choice(np.arange(start, end), n_nonzero, replace=False)
    features[i, nonzero_indices] = np.random.rand(n_nonzero) * 2.0

print(f"   Features shape: {features.shape}")
print(f"   Features sparsity: {np.sum(features > 0) / (n_nodes * n_features):.4f}")

print("\n3. Checking class separability...")
class_means = []
for c in range(n_classes):
    class_mask = labels == c
    class_features = features[class_mask]
    class_mean = np.mean(class_features, axis=0)
    class_means.append(class_mean)
    print(f"   Class {c}: {np.sum(class_mask)} samples, mean feature sum: {np.sum(class_mean):.4f}")

print("\n4. Checking pairwise distances between class means...")
for i in range(n_classes):
    for j in range(i+1, n_classes):
        dist = np.linalg.norm(class_means[i] - class_means[j])
        print(f"   Distance between class {i} and {j}: {dist:.4f}")

print("\n5. Checking adjacency matrix generation...")
density = 0.001
n_edges = int(n_nodes * n_nodes * density)
print(f"   Expected edges: {n_edges}")

row = np.random.randint(0, n_nodes, n_edges)
col = np.random.randint(0, n_nodes, n_edges)

same_class_mask = labels[row] == labels[col]
n_same_needed = int(n_edges * 0.7)
n_current_same = np.sum(same_class_mask)

print(f"   Current same-class edges: {n_current_same} ({n_current_same/n_edges*100:.1f}%)")
print(f"   Target same-class edges: {n_same_needed} (70%)")

print("\n6. Checking training setup...")

import scipy.sparse as sp

features_sparse = sp.csr_matrix(features)
features_sparse = normalize(features_sparse)
features_dense = np.array(features_sparse.todense())

print(f"   Normalized features shape: {features_dense.shape}")
print(f"   Normalized features mean: {np.mean(features_dense):.6f}")
print(f"   Normalized features std: {np.std(features_dense):.6f}")

print("\n7. Checking model architecture...")

model = GCN(nfeat=n_features, nhid=16, nclass=n_classes, dropout=0.5)
print(f"   Model created: GCN({n_features} -> 16 -> {n_classes})")

print("\n8. Checking forward pass...")

adj_dummy = sp.eye(n_nodes)
adj_dummy = normalize(adj_dummy + sp.eye(adj_dummy.shape[0]))

def sparse_mx_to_tf_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64).T
    values = sparse_mx.data
    shape = sparse_mx.shape
    return tf.SparseTensor(indices=indices, values=values, dense_shape=shape)

adj_tf = sparse_mx_to_tf_sparse_tensor(adj_dummy)
features_tf = tf.convert_to_tensor(features_dense, dtype=tf.float32)

output = model([features_tf, adj_tf], training=False)
print(f"   Output shape: {output.shape}")
print(f"   Output mean: {np.mean(output.numpy()):.4f}")
print(f"   Output std: {np.std(output.numpy()):.4f}")

print("\n9. Checking label distribution in splits...")

train_size = min(500, n_nodes // 10)
val_size = min(1000, n_nodes // 5)
test_size = min(3000, n_nodes // 2)

idx_train = list(range(train_size))
idx_val = list(range(train_size, train_size + val_size))
idx_test = list(range(train_size + val_size, min(train_size + val_size + test_size, n_nodes)))

print(f"   Train size: {len(idx_train)}")
print(f"   Val size: {len(idx_val)}")
print(f"   Test size: {len(idx_test)}")

train_labels = labels[idx_train]
val_labels = labels[idx_val]
test_labels = labels[idx_test]

print(f"\n   Train label distribution: {np.bincount(train_labels, minlength=n_classes)}")
print(f"   Val label distribution: {np.bincount(val_labels, minlength=n_classes)}")
print(f"   Test label distribution: {np.bincount(test_labels, minlength=n_classes)}")

print("\n" + "=" * 80)
print("Potential issues found:")
print("=" * 80)
print("1. Labels are randomly assigned, not stratified in splits")
print("2. Features may not be discriminative enough")
print("3. Training samples are just the first N nodes, not stratified")
print("4. Need to ensure each class has enough training samples")

print("\nSuggested fixes:")
print("1. Stratified sampling for train/val/test splits")
print("2. More discriminative feature generation")
print("3. Ensure each class has sufficient training samples")
print("4. Check if model is learning (monitor training accuracy)")
