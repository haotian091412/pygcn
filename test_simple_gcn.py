#!/usr/bin/env python3
"""
Simple test to verify GCN can learn with proper features
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import tensorflow as tf
import scipy.sparse as sp
from tensorflow.keras import optimizers, losses

print("=" * 80)
print("Simple GCN Learning Test")
print("=" * 80)

np.random.seed(42)
tf.random.set_seed(42)

n_nodes = 500
n_features = 100
n_classes = 3

print("\n1. Creating highly discriminative features...")

labels = np.random.randint(0, n_classes, n_nodes)

features = np.zeros((n_nodes, n_features), dtype=np.float32)

for c in range(n_classes):
    class_mask = labels == c
    n_class_nodes = np.sum(class_mask)
    
    for i in range(n_class_nodes):
        if c == 0:
            features[np.where(class_mask)[0][i], :33] = 1.0
            features[np.where(class_mask)[0][i], 33:] = 0.1
        elif c == 1:
            features[np.where(class_mask)[0][i], 33:66] = 1.0
            features[np.where(class_mask)[0][i], :33] = 0.1
            features[np.where(class_mask)[0][i], 66:] = 0.1
        else:
            features[np.where(class_mask)[0][i], 66:] = 1.0
            features[np.where(class_mask)[0][i], :66] = 0.1

print(f"   Features shape: {features.shape}")
print(f"   Label distribution: {np.bincount(labels)}")

print("\n2. Checking feature statistics...")
for c in range(n_classes):
    class_mask = labels == c
    class_features = features[class_mask]
    print(f"   Class {c}:")
    print(f"      Mean: {np.mean(class_features):.4f}")
    print(f"      Mean of first 33 features: {np.mean(class_features[:, :33]):.4f}")
    print(f"      Mean of middle 33 features: {np.mean(class_features[:, 33:66]):.4f}")
    print(f"      Mean of last 34 features: {np.mean(class_features[:, 66:]):.4f}")

print("\n3. Creating adjacency matrix with strong homophily...")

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

print("\n4. Normalizing adjacency matrix (as in GCN)...")

def normalize(mx):
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = np.diag(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx

adj_normalized = normalize(adj + np.eye(n_nodes))

print("\n5. Creating train/val/test splits...")

idx_train = np.arange(0, 150)
idx_val = np.arange(150, 250)
idx_test = np.arange(250, n_nodes)

print(f"   Train: {len(idx_train)}, Val: {len(idx_val)}, Test: {len(idx_test)}")

print("\n6. Building GCN model...")

from tensorflow.keras import layers, Model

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
        output = tf.sparse.sparse_dense_matmul(adj, support) if isinstance(adj, tf.SparseTensor) else tf.matmul(adj, support)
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

model = SimpleGCN(nfeat=n_features, nhid=64, nclass=n_classes, dropout=0.5)
optimizer = optimizers.Adam(learning_rate=0.01)
loss_fn = losses.SparseCategoricalCrossentropy(from_logits=False)

print("\n7. Testing initial predictions...")

features_tf = tf.convert_to_tensor(features, dtype=tf.float32)
adj_tf = tf.convert_to_tensor(adj_normalized, dtype=tf.float32)
labels_tf = tf.convert_to_tensor(labels, dtype=tf.int64)

output = model([features_tf, adj_tf], training=False)
initial_preds = tf.argmax(output, axis=1)
initial_acc = tf.reduce_mean(tf.cast(tf.equal(initial_preds, labels_tf), tf.float32))
print(f"   Initial accuracy: {initial_acc.numpy():.4f}")

print("\n8. Training for 200 epochs...")

train_loss_history = []
train_acc_history = []
val_acc_history = []

for epoch in range(200):
    with tf.GradientTape() as tape:
        output = model([features_tf, adj_tf], training=True)
        loss_train = loss_fn(tf.gather(labels_tf, idx_train), tf.gather(output, idx_train))
        
        l2_loss = tf.add_n([tf.nn.l2_loss(v) for v in model.trainable_variables 
                           if 'bias' not in v.name]) * 5e-4
        loss_train += l2_loss
        
        train_preds = tf.argmax(tf.gather(output, idx_train), axis=1)
        acc_train = tf.reduce_mean(tf.cast(tf.equal(train_preds, tf.gather(labels_tf, idx_train)), tf.float32))
    
    gradients = tape.gradient(loss_train, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    output_val = model([features_tf, adj_tf], training=False)
    val_preds = tf.argmax(tf.gather(output_val, idx_val), axis=1)
    acc_val = tf.reduce_mean(tf.cast(tf.equal(val_preds, tf.gather(labels_tf, idx_val)), tf.float32))
    
    train_loss_history.append(loss_train.numpy())
    train_acc_history.append(acc_train.numpy())
    val_acc_history.append(acc_val.numpy())
    
    if (epoch + 1) % 50 == 0:
        print(f"   Epoch {epoch+1}: train_loss={loss_train.numpy():.4f}, train_acc={acc_train.numpy():.4f}, val_acc={acc_val.numpy():.4f}")

print("\n9. Testing on test set...")

output_test = model([features_tf, adj_tf], training=False)
test_preds = tf.argmax(tf.gather(output_test, idx_test), axis=1)
acc_test = tf.reduce_mean(tf.cast(tf.equal(test_preds, tf.gather(labels_tf, idx_test)), tf.float32))

print(f"   Test accuracy: {acc_test.numpy():.4f}")

print("\n10. Per-class accuracy...")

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

if acc_test.numpy() > 0.7:
    print("\n✓ SUCCESS: Accuracy is above 70%!")
    print("   The GCN model can learn with proper features.")
else:
    print(f"\n✗ NOTE: Accuracy is {acc_test.numpy():.4f}, target is 70%-80%")
    print("   Possible issues:")
    print("   - Features may not be discriminative enough")
    print("   - Model may need more training epochs")
    print("   - Learning rate may need adjustment")
    print("   - Hidden layer size may need adjustment")
