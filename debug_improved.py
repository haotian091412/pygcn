#!/usr/bin/env python3
"""
Debug script to verify dataset generation and model training
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import tensorflow as tf
from pygcn.datasets import generate_graph_dataset
from pygcn.models import GCN
from pygcn.utils import accuracy
from tensorflow.keras import optimizers, losses

print("=" * 80)
print("Debugging GCN Training with Improved Dataset")
print("=" * 80)

print("\n1. Generating dataset with improved characteristics...")
np.random.seed(42)

n_nodes = 5000
n_features = 500
n_classes = 3

features, adj, labels, idx_train, idx_val, idx_test = generate_graph_dataset(
    n_nodes=n_nodes,
    n_features=n_features,
    n_classes=n_classes,
    homophily_ratio=0.7,
    feature_separation=8.0,
    random_seed=42
)

print(f"   Features shape: {features.shape}")
print(f"   Labels shape: {labels.shape}")
print(f"   Label distribution: {np.bincount(labels)}")
print(f"   Train samples: {len(idx_train)}")
print(f"   Val samples: {len(idx_val)}")
print(f"   Test samples: {len(idx_test)}")

print("\n2. Checking feature separability...")
class_means = []
for c in range(n_classes):
    class_mask = labels == c
    class_features = features[class_mask]
    class_mean = np.mean(class_features, axis=0)
    class_means.append(class_mean)
    print(f"   Class {c}: {np.sum(class_mask)} samples, mean feature norm: {np.linalg.norm(class_mean):.4f}")

print("\n3. Checking pairwise distances between class means...")
for i in range(n_classes):
    for j in range(i+1, n_classes):
        dist = np.linalg.norm(class_means[i] - class_means[j])
        print(f"   Distance between class {i} and {j}: {dist:.4f}")

print("\n4. Checking label distribution in splits...")
train_labels = labels[idx_train]
val_labels = labels[idx_val]
test_labels = labels[idx_test]

print(f"   Train label distribution: {np.bincount(train_labels, minlength=n_classes)}")
print(f"   Val label distribution: {np.bincount(val_labels, minlength=n_classes)}")
print(f"   Test label distribution: {np.bincount(test_labels, minlength=n_classes)}")

print("\n5. Setting up model...")

import scipy.sparse as sp

def sparse_mx_to_tf_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64).T
    values = sparse_mx.data
    shape = sparse_mx.shape
    return tf.SparseTensor(indices=indices, values=values, dense_shape=shape)

adj_tf = sparse_mx_to_tf_sparse_tensor(adj)
features_tf = tf.convert_to_tensor(features, dtype=tf.float32)
labels_tf = tf.convert_to_tensor(labels, dtype=tf.int64)

model = GCN(nfeat=n_features, nhid=64, nclass=n_classes, dropout=0.5)
print(f"   Model created: GCN({n_features} -> 64 -> {n_classes})")

optimizer = optimizers.Adam(learning_rate=0.01)
loss_fn = losses.SparseCategoricalCrossentropy(from_logits=False)

print("\n6. Testing initial forward pass...")
output = model([features_tf, adj_tf], training=False)
print(f"   Output shape: {output.shape}")
print(f"   Output mean: {np.mean(output.numpy()):.4f}")
print(f"   Output std: {np.std(output.numpy()):.4f}")

initial_preds = tf.argmax(output, axis=1)
initial_acc = tf.reduce_mean(tf.cast(tf.equal(initial_preds, labels_tf), tf.float32))
print(f"   Initial accuracy: {initial_acc.numpy():.4f}")

print("\n7. Training for 100 epochs...")

train_loss_history = []
train_acc_history = []
val_loss_history = []
val_acc_history = []

for epoch in range(100):
    with tf.GradientTape() as tape:
        output = model([features_tf, adj_tf], training=True)
        loss_train = loss_fn(tf.gather(labels_tf, idx_train), tf.gather(output, idx_train))
        
        l2_loss = tf.add_n([tf.nn.l2_loss(v) for v in model.trainable_variables 
                           if 'bias' not in v.name]) * 5e-4
        loss_train += l2_loss
        
        acc_train = accuracy(tf.gather(output, idx_train), tf.gather(labels_tf, idx_train))
    
    gradients = tape.gradient(loss_train, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    output_val = model([features_tf, adj_tf], training=False)
    loss_val = loss_fn(tf.gather(labels_tf, idx_val), tf.gather(output_val, idx_val))
    acc_val = accuracy(tf.gather(output_val, idx_val), tf.gather(labels_tf, idx_val))
    
    train_loss_history.append(loss_train.numpy())
    train_acc_history.append(acc_train.numpy())
    val_loss_history.append(loss_val.numpy())
    val_acc_history.append(acc_val.numpy())
    
    if (epoch + 1) % 20 == 0:
        print(f"   Epoch {epoch+1}: train_loss={loss_train.numpy():.4f}, train_acc={acc_train.numpy():.4f}, "
              f"val_loss={loss_val.numpy():.4f}, val_acc={acc_val.numpy():.4f}")

print("\n8. Testing on test set...")
output_test = model([features_tf, adj_tf], training=False)
loss_test = loss_fn(tf.gather(labels_tf, idx_test), tf.gather(output_test, idx_test))
acc_test = accuracy(tf.gather(output_test, idx_test), tf.gather(labels_tf, idx_test))

print(f"   Test loss: {loss_test.numpy():.4f}")
print(f"   Test accuracy: {acc_test.numpy():.4f}")

print("\n9. Checking per-class accuracy...")
test_preds = tf.argmax(tf.gather(output_test, idx_test), axis=1)
test_labels_np = tf.gather(labels_tf, idx_test).numpy()
test_preds_np = test_preds.numpy()

for c in range(n_classes):
    class_mask = test_labels_np == c
    if np.sum(class_mask) > 0:
        class_acc = np.mean(test_preds_np[class_mask] == c)
        print(f"   Class {c} accuracy: {class_acc:.4f} ({np.sum(class_mask)} samples)")

print("\n" + "=" * 80)
print("Summary")
print("=" * 80)
print(f"Final Test Accuracy: {acc_test.numpy():.4f}")
print(f"Final Test Loss: {loss_test.numpy():.4f}")

if acc_test.numpy() > 0.7:
    print("\n✓ SUCCESS: Accuracy is above 70%!")
else:
    print(f"\n✗ NOTE: Accuracy is {acc_test.numpy():.4f}, target is 70%-80%")
    print("  Possible issues to check:")
    print("  - Feature separation (current: 8.0, try increasing)")
    print("  - Number of training epochs (current: 100, try increasing)")
    print("  - Learning rate (current: 0.01, try adjusting)")
    print("  - Hidden layer size (current: 64, try increasing)")
    print("  - Homophily ratio (current: 0.7, try increasing)")
