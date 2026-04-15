#!/usr/bin/env python3
"""
Test script to verify the GCN implementation works correctly
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import tensorflow as tf

print("=" * 60)
print("Testing GCN Implementation")
print("=" * 60)

print("\n1. Testing TensorFlow version...")
print(f"   TensorFlow version: {tf.__version__}")

print("\n2. Testing dataset loading...")
from pygcn.datasets import load_data

datasets_to_test = ['cora', 'karate', 'citeseer', 'pubmed']

for dataset_name in datasets_to_test:
    print(f"\n   Testing {dataset_name} dataset...")
    try:
        adj, features, labels, idx_train, idx_val, idx_test = load_data(dataset_name)
        print(f"      ✓ Loaded successfully")
        print(f"        Nodes: {features.shape[0]}")
        print(f"        Features: {features.shape[1]}")
        print(f"        Classes: {labels.numpy().max() + 1}")
        print(f"        Train samples: {len(idx_train)}")
        print(f"        Val samples: {len(idx_val)}")
        print(f"        Test samples: {len(idx_test)}")
    except Exception as e:
        print(f"      ✗ Failed to load: {e}")

print("\n3. Testing GCN model...")
from pygcn.models import GCN

try:
    nfeat = features.shape[1]
    nhid = 16
    nclass = labels.numpy().max() + 1
    dropout = 0.5
    
    model = GCN(nfeat=nfeat, nhid=nhid, nclass=nclass, dropout=dropout)
    print(f"   ✓ Model created successfully")
    print(f"     Input features: {nfeat}")
    print(f"     Hidden units: {nhid}")
    print(f"     Output classes: {nclass}")
    
    output = model([features, adj], training=False)
    print(f"   ✓ Forward pass successful")
    print(f"     Output shape: {output.shape}")
    
except Exception as e:
    print(f"   ✗ Model test failed: {e}")
    import traceback
    traceback.print_exc()

print("\n4. Testing training loop...")
try:
    from tensorflow.keras import optimizers, losses
    from pygcn.utils import accuracy
    
    optimizer = optimizers.Adam(learning_rate=0.01)
    loss_fn = losses.SparseCategoricalCrossentropy(from_logits=False)
    
    @tf.function
    def train_step(features, adj, labels, idx_train):
        with tf.GradientTape() as tape:
            output = model([features, adj], training=True)
            loss_train = loss_fn(labels[idx_train], output[idx_train])
            
            l2_loss = tf.add_n([tf.nn.l2_loss(v) for v in model.trainable_variables 
                               if 'bias' not in v.name]) * 5e-4
            loss_train += l2_loss
            
            acc_train = accuracy(output[idx_train], labels[idx_train])
        
        gradients = tape.gradient(loss_train, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        
        return loss_train, acc_train
    
    loss, acc = train_step(features, adj, labels, idx_train)
    print(f"   ✓ Training step successful")
    print(f"     Initial loss: {loss.numpy():.4f}")
    print(f"     Initial accuracy: {acc.numpy():.4f}")
    
except Exception as e:
    print(f"   ✗ Training test failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("All tests completed!")
print("=" * 60)
