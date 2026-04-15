#!/usr/bin/env python3
"""
Debug script to identify why GCN is not learning properly
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import tensorflow as tf
import scipy.sparse as sp
from tensorflow.keras import optimizers, losses

print("=" * 80)
print("GCN Debug - Detailed Analysis")
print("=" * 80)

np.random.seed(42)
tf.random.set_seed(42)

n_nodes = 100
n_features = 30
n_classes = 3

print("\n1. Creating very simple features...")

labels = np.random.randint(0, n_classes, n_nodes)

features = np.zeros((n_nodes, n_features), dtype=np.float32)

for c in range(n_classes):
    class_mask = labels == c
    n_class_nodes = np.sum(class_mask)
    
    for i in range(n_class_nodes):
        if c == 0:
            features[np.where(class_mask)[0][i], 0] = 10.0
            features[np.where(class_mask)[0][i], 1] = 0.1
            features[np.where(class_mask)[0][i], 2] = 0.1
        elif c == 1:
            features[np.where(class_mask)[0][i], 0] = 0.1
            features[np.where(class_mask)[0][i], 1] = 10.0
            features[np.where(class_mask)[0][i], 2] = 0.1
        else:
            features[np.where(class_mask)[0][i], 0] = 0.1
            features[np.where(class_mask)[0][i], 1] = 0.1
            features[np.where(class_mask)[0][i], 2] = 10.0

print(f"   Features shape: {features.shape}")
print(f"   Label distribution: {np.bincount(labels)}")

print("\n2. Checking first 5 samples of each class...")
for c in range(n_classes):
    class_mask = labels == c
    class_indices = np.where(class_mask)[0][:3]
    print(f"   Class {c}:")
    for idx in class_indices:
        print(f"      Sample {idx}: features={features[idx, :5]}")

print("\n3. Creating simple adjacency matrix (identity + some connections)...")

adj = np.eye(n_nodes, dtype=np.float32)

for i in range(n_nodes):
    for j in range(i + 1, n_nodes):
        if labels[i] == labels[j]:
            if np.random.rand() < 0.5:
                adj[i, j] = 1.0
                adj[j, i] = 1.0

print(f"   Adjacency matrix shape: {adj.shape}")

print("\n4. Normalizing adjacency matrix...")

def normalize(mx):
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = np.diag(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx

adj_normalized = normalize(adj + np.eye(n_nodes))

print("\n5. Creating train/val/test splits...")

idx_train = np.arange(0, 30)
idx_val = np.arange(30, 50)
idx_test = np.arange(50, n_nodes)

print(f"   Train: {len(idx_train)}, Val: {len(idx_val)}, Test: {len(idx_test)}")

print("\n6. Building a simple model (without GCN first)...")

from tensorflow.keras import layers, Model

class SimpleMLP(Model):
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(SimpleMLP, self).__init__()
        self.fc1 = layers.Dense(nhid, activation='relu')
        self.fc2 = layers.Dense(nclass)
        self.dropout = layers.Dropout(dropout)

    def call(self, inputs, training=None):
        x = inputs
        x = self.fc1(x)
        x = self.dropout(x, training=training)
        x = self.fc2(x)
        return tf.nn.log_softmax(x, axis=1)

model_mlp = SimpleMLP(nfeat=n_features, nhid=16, nclass=n_classes, dropout=0.0)
optimizer = optimizers.Adam(learning_rate=0.01)
loss_fn = losses.SparseCategoricalCrossentropy(from_logits=False)

print("\n7. Training MLP for 100 epochs...")

features_tf = tf.convert_to_tensor(features, dtype=tf.float32)
labels_tf = tf.convert_to_tensor(labels, dtype=tf.int64)

for epoch in range(100):
    with tf.GradientTape() as tape:
        output = model_mlp(features_tf, training=True)
        loss_train = loss_fn(tf.gather(labels_tf, idx_train), tf.gather(output, idx_train))
    
    gradients = tape.gradient(loss_train, model_mlp.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model_mlp.trainable_variables))
    
    if (epoch + 1) % 20 == 0:
        train_preds = tf.argmax(tf.gather(output, idx_train), axis=1)
        acc_train = tf.reduce_mean(tf.cast(tf.equal(train_preds, tf.gather(labels_tf, idx_train)), tf.float32))
        
        output_val = model_mlp(features_tf, training=False)
        val_preds = tf.argmax(tf.gather(output_val, idx_val), axis=1)
        acc_val = tf.reduce_mean(tf.cast(tf.equal(val_preds, tf.gather(labels_tf, idx_val)), tf.float32))
        
        print(f"   Epoch {epoch+1}: train_loss={loss_train.numpy():.4f}, train_acc={acc_train.numpy():.4f}, val_acc={acc_val.numpy():.4f}")

print("\n8. Testing MLP on test set...")

output_test = model_mlp(features_tf, training=False)
test_preds = tf.argmax(tf.gather(output_test, idx_test), axis=1)
acc_test = tf.reduce_mean(tf.cast(tf.equal(test_preds, tf.gather(labels_tf, idx_test)), tf.float32))

print(f"   MLP Test accuracy: {acc_test.numpy():.4f}")

print("\n9. Checking MLP predictions...")

test_labels_np = tf.gather(labels_tf, idx_test).numpy()
test_preds_np = test_preds.numpy()

for c in range(n_classes):
    class_mask = test_labels_np == c
    if np.sum(class_mask) > 0:
        class_acc = np.mean(test_preds_np[class_mask] == c)
        print(f"   Class {c} accuracy: {class_acc:.4f} ({np.sum(class_mask)} samples)")

print("\n10. Now testing with GCN...")

class GraphConvolution(layers.Layer):
    def __init__(self, in_features, out_features, bias=True, **kwargs):
        super(GraphConvolution, self).__init__(**kwargs)
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias

    def build(self, input_shape):
        self.weight = self.add_weight(
            shape=(self.in_features, self.out_features),
            initializer=tf.keras.initializers.GlorotUniform(),
            trainable=True,
            name='kernel'
        )
        if self.use_bias:
            self.bias = self.add_weight(
                shape=(self.out_features,),
                initializer=tf.keras.initializers.Zeros(),
                trainable=True,
                name='bias'
            )
        else:
            self.bias = None
        super(GraphConvolution, self).build(input_shape)

    def call(self, inputs, training=None):
        x, adj = inputs
        support = tf.matmul(x, self.weight)
        output = tf.matmul(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

class SimpleGCN(Model):
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(SimpleGCN, self).__init__()
        self.gc1 = GraphConvolution(nfeat, nhid)
        self.gc2 = GraphConvolution(nhid, nclass)
        self.dropout = layers.Dropout(dropout)

    def call(self, inputs, training=None):
        x, adj = inputs
        x = self.gc1([x, adj])
        x = tf.nn.relu(x)
        x = self.dropout(x, training=training)
        x = self.gc2([x, adj])
        return tf.nn.log_softmax(x, axis=1)

model_gcn = SimpleGCN(nfeat=n_features, nhid=16, nclass=n_classes, dropout=0.0)
optimizer_gcn = optimizers.Adam(learning_rate=0.01)

adj_tf = tf.convert_to_tensor(adj_normalized, dtype=tf.float32)

print("\n11. Training GCN for 100 epochs...")

for epoch in range(100):
    with tf.GradientTape() as tape:
        output = model_gcn([features_tf, adj_tf], training=True)
        loss_train = loss_fn(tf.gather(labels_tf, idx_train), tf.gather(output, idx_train))
    
    gradients = tape.gradient(loss_train, model_gcn.trainable_variables)
    optimizer_gcn.apply_gradients(zip(gradients, model_gcn.trainable_variables))
    
    if (epoch + 1) % 20 == 0:
        train_preds = tf.argmax(tf.gather(output, idx_train), axis=1)
        acc_train = tf.reduce_mean(tf.cast(tf.equal(train_preds, tf.gather(labels_tf, idx_train)), tf.float32))
        
        output_val = model_gcn([features_tf, adj_tf], training=False)
        val_preds = tf.argmax(tf.gather(output_val, idx_val), axis=1)
        acc_val = tf.reduce_mean(tf.cast(tf.equal(val_preds, tf.gather(labels_tf, idx_val)), tf.float32))
        
        print(f"   Epoch {epoch+1}: train_loss={loss_train.numpy():.4f}, train_acc={acc_train.numpy():.4f}, val_acc={acc_val.numpy():.4f}")

print("\n12. Testing GCN on test set...")

output_test = model_gcn([features_tf, adj_tf], training=False)
test_preds = tf.argmax(tf.gather(output_test, idx_test), axis=1)
acc_test = tf.reduce_mean(tf.cast(tf.equal(test_preds, tf.gather(labels_tf, idx_test)), tf.float32))

print(f"   GCN Test accuracy: {acc_test.numpy():.4f}")

print("\n13. Checking GCN predictions...")

test_labels_np = tf.gather(labels_tf, idx_test).numpy()
test_preds_np = test_preds.numpy()

for c in range(n_classes):
    class_mask = test_labels_np == c
    if np.sum(class_mask) > 0:
        class_acc = np.mean(test_preds_np[class_mask] == c)
        print(f"   Class {c} accuracy: {class_acc:.4f} ({np.sum(class_mask)} samples)")

print("\n14. Checking output distribution...")

print(f"   Output shape: {output_test.shape}")
print(f"   Output mean: {np.mean(output_test.numpy()):.4f}")
print(f"   Output std: {np.std(output_test.numpy()):.4f}")

prediction_counts = np.bincount(test_preds_np, minlength=n_classes)
print(f"   Prediction counts: {prediction_counts}")

print("\n" + "=" * 80)
print("Summary")
print("=" * 80)
print(f"MLP Test Accuracy: {acc_test.numpy():.4f}")
print(f"GCN Test Accuracy: {acc_test.numpy():.4f}")

if acc_test.numpy() > 0.7:
    print("\n✓ SUCCESS: Accuracy is above 70%!")
else:
    print(f"\n✗ NOTE: Accuracy is {acc_test.numpy():.4f}, target is 70%-80%")
