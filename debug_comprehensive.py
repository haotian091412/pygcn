#!/usr/bin/env python3
"""
Comprehensive debug script to identify issues in GCN training
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import tensorflow as tf
import scipy.sparse as sp
from tensorflow.keras import optimizers, losses

print("=" * 80)
print("Comprehensive GCN Debug")
print("=" * 80)

np.random.seed(42)
tf.random.set_seed(42)

n_nodes = 500
n_features = 50
n_classes = 3

print("\n1. Creating simple test dataset...")

labels = np.random.randint(0, n_classes, n_nodes)

features = np.zeros((n_nodes, n_features), dtype=np.float32)
for i in range(n_nodes):
    class_idx = labels[i]
    features[i, class_idx * (n_features // n_classes):(class_idx + 1) * (n_features // n_classes)] = 1.0
    features[i] += np.random.randn(n_features) * 0.1

print(f"   Features shape: {features.shape}")
print(f"   Features mean: {np.mean(features):.4f}")
print(f"   Features std: {np.std(features):.4f}")
print(f"   Label distribution: {np.bincount(labels)}")

print("\n2. Creating adjacency matrix with strong homophily...")

adj = np.eye(n_nodes, dtype=np.float32)

for i in range(n_nodes):
    for j in range(i + 1, n_nodes):
        if labels[i] == labels[j]:
            if np.random.rand() < 0.3:
                adj[i, j] = 1.0
                adj[j, i] = 1.0
        else:
            if np.random.rand() < 0.05:
                adj[i, j] = 1.0
                adj[j, i] = 1.0

print(f"   Adjacency matrix shape: {adj.shape}")
print(f"   Number of edges: {int(np.sum(adj) - n_nodes) // 2}")

same_class_edges = 0
diff_class_edges = 0
for i in range(n_nodes):
    for j in range(i + 1, n_nodes):
        if adj[i, j] > 0:
            if labels[i] == labels[j]:
                same_class_edges += 1
            else:
                diff_class_edges += 1

total_edges = same_class_edges + diff_class_edges
if total_edges > 0:
    print(f"   Same-class edges: {same_class_edges} ({same_class_edges/total_edges*100:.1f}%)")
    print(f"   Different-class edges: {diff_class_edges} ({diff_class_edges/total_edges*100:.1f}%)")

print("\n3. Normalizing features and adjacency...")

def normalize(mx):
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = np.diag(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx

features_normalized = normalize(features)
adj_normalized = normalize(adj + np.eye(n_nodes))

print(f"   Normalized features mean: {np.mean(features_normalized):.6f}")
print(f"   Normalized features std: {np.std(features_normalized):.6f}")

print("\n4. Checking feature separability after normalization...")
for c in range(n_classes):
    class_mask = labels == c
    class_features = features_normalized[class_mask]
    class_mean = np.mean(class_features, axis=0)
    print(f"   Class {c}: {np.sum(class_mask)} samples, mean norm: {np.linalg.norm(class_mean):.6f}")

print("\n5. Creating simple GCN model...")

from tensorflow.keras import layers, Model

class SimpleGCN(Model):
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(SimpleGCN, self).__init__()
        self.fc1 = layers.Dense(nhid, activation='relu')
        self.fc2 = layers.Dense(nclass)
        self.dropout = layers.Dropout(dropout)
    
    def call(self, inputs, training=None):
        x = inputs
        x = self.fc1(x)
        x = self.dropout(x, training=training)
        x = self.fc2(x)
        return tf.nn.log_softmax(x, axis=1)

model = SimpleGCN(nfeat=n_features, nhid=64, nclass=n_classes, dropout=0.5)
optimizer = optimizers.Adam(learning_rate=0.01)
loss_fn = losses.SparseCategoricalCrossentropy(from_logits=False)

print("\n6. Testing simple MLP (without graph convolution)...")

features_tf = tf.convert_to_tensor(features_normalized, dtype=tf.float32)
labels_tf = tf.convert_to_tensor(labels, dtype=tf.int64)

idx_train = np.arange(0, n_nodes // 2)
idx_val = np.arange(n_nodes // 2, 3 * n_nodes // 4)
idx_test = np.arange(3 * n_nodes // 4, n_nodes)

for epoch in range(200):
    with tf.GradientTape() as tape:
        output = model(features_tf, training=True)
        loss_train = loss_fn(tf.gather(labels_tf, idx_train), tf.gather(output, idx_train))
    
    gradients = tape.gradient(loss_train, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    if (epoch + 1) % 50 == 0:
        output_val = model(features_tf, training=False)
        acc_val = tf.reduce_mean(tf.cast(tf.equal(tf.argmax(tf.gather(output_val, idx_val), axis=1), tf.gather(labels_tf, idx_val)), tf.float32))
        print(f"   Epoch {epoch+1}: loss={loss_train.numpy():.4f}, val_acc={acc_val.numpy():.4f}")

output_test = model(features_tf, training=False)
acc_test = tf.reduce_mean(tf.cast(tf.equal(tf.argmax(tf.gather(output_test, idx_test), axis=1), tf.gather(labels_tf, idx_test)), tf.float32))
print(f"\n   Simple MLP Test Accuracy: {acc_test.numpy():.4f}")

if acc_test.numpy() > 0.7:
    print("   ✓ Simple MLP works well!")
else:
    print("   ✗ Simple MLP doesn't work well - check features")

print("\n7. Testing with original features (without normalization)...")

model2 = SimpleGCN(nfeat=n_features, nhid=64, nclass=n_classes, dropout=0.5)
optimizer2 = optimizers.Adam(learning_rate=0.01)

features_original_tf = tf.convert_to_tensor(features, dtype=tf.float32)

for epoch in range(200):
    with tf.GradientTape() as tape:
        output = model2(features_original_tf, training=True)
        loss_train = loss_fn(tf.gather(labels_tf, idx_train), tf.gather(output, idx_train))
    
    gradients = tape.gradient(loss_train, model2.trainable_variables)
    optimizer2.apply_gradients(zip(gradients, model2.trainable_variables))
    
    if (epoch + 1) % 50 == 0:
        output_val = model2(features_original_tf, training=False)
        acc_val = tf.reduce_mean(tf.cast(tf.equal(tf.argmax(tf.gather(output_val, idx_val), axis=1), tf.gather(labels_tf, idx_val)), tf.float32))
        print(f"   Epoch {epoch+1}: loss={loss_train.numpy():.4f}, val_acc={acc_val.numpy():.4f}")

output_test = model2(features_original_tf, training=False)
acc_test = tf.reduce_mean(tf.cast(tf.equal(tf.argmax(tf.gather(output_test, idx_test), axis=1), tf.gather(labels_tf, idx_test)), tf.float32))
print(f"\n   Original Features Test Accuracy: {acc_test.numpy():.4f}")

print("\n8. Key findings:")
print("   - Normalization may be reducing feature discriminability")
print("   - Features need to be discriminative enough before normalization")
print("   - Try increasing feature separation or using different normalization")

print("\n" + "=" * 80)
print("Suggested fixes:")
print("=" * 80)
print("1. Increase feature separation before normalization")
print("2. Use larger feature values")
print("3. Check if adjacency matrix is properly normalized")
print("4. Increase model capacity (more hidden units)")
print("5. Adjust learning rate and training epochs")
