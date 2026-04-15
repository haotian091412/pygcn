#!/usr/bin/env python3
"""
Debug script to test different loss functions and model outputs
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import tensorflow as tf
from tensorflow.keras import optimizers, losses, layers, Model

print("=" * 80)
print("Testing Loss Functions and Model Outputs")
print("=" * 80)

np.random.seed(42)
tf.random.set_seed(42)

n_samples = 100
n_features = 10
n_classes = 3

print("\n1. Creating test data...")

labels = np.random.randint(0, n_classes, n_samples)

features = np.zeros((n_samples, n_features), dtype=np.float32)
for i in range(n_samples):
    c = labels[i]
    features[i, c * 3:(c + 1) * 3] = 1.0
    features[i] += np.random.randn(n_features) * 0.1

print(f"   Features shape: {features.shape}")
print(f"   Label distribution: {np.bincount(labels)}")

print("\n2. Testing different output types and loss functions...")

class TestModel(Model):
    def __init__(self, output_type='log_softmax'):
        super(TestModel, self).__init__()
        self.fc1 = layers.Dense(16, activation='relu')
        self.fc2 = layers.Dense(n_classes)
        self.output_type = output_type

    def call(self, inputs, training=None):
        x = self.fc1(inputs)
        x = self.fc2(x)
        if self.output_type == 'log_softmax':
            return tf.nn.log_softmax(x, axis=1)
        elif self.output_type == 'softmax':
            return tf.nn.softmax(x, axis=1)
        else:
            return x

features_tf = tf.convert_to_tensor(features, dtype=tf.float32)
labels_tf = tf.convert_to_tensor(labels, dtype=tf.int64)

idx_train = np.arange(0, 50)
idx_test = np.arange(50, n_samples)

print("\n3. Testing log_softmax output with SparseCategoricalCrossentropy...")

model1 = TestModel(output_type='log_softmax')
optimizer1 = optimizers.Adam(learning_rate=0.01)
loss_fn1 = losses.SparseCategoricalCrossentropy(from_logits=False)

for epoch in range(100):
    with tf.GradientTape() as tape:
        output = model1(features_tf, training=True)
        loss = loss_fn1(tf.gather(labels_tf, idx_train), tf.gather(output, idx_train))
    
    gradients = tape.gradient(loss, model1.trainable_variables)
    optimizer1.apply_gradients(zip(gradients, model1.trainable_variables))
    
    if (epoch + 1) % 25 == 0:
        train_preds = tf.argmax(tf.gather(output, idx_train), axis=1)
        acc_train = tf.reduce_mean(tf.cast(tf.equal(train_preds, tf.gather(labels_tf, idx_train)), tf.float32))
        print(f"   Epoch {epoch+1}: loss={loss.numpy():.4f}, train_acc={acc_train.numpy():.4f}")

output_test = model1(features_tf, training=False)
test_preds = tf.argmax(tf.gather(output_test, idx_test), axis=1)
acc_test = tf.reduce_mean(tf.cast(tf.equal(test_preds, tf.gather(labels_tf, idx_test)), tf.float32))
print(f"   Test accuracy: {acc_test.numpy():.4f}")

print("\n4. Testing log_softmax output with negative log likelihood...")

model2 = TestModel(output_type='log_softmax')
optimizer2 = optimizers.Adam(learning_rate=0.01)

def nll_loss(y_true, y_pred):
    return tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred, from_logits=False))

for epoch in range(100):
    with tf.GradientTape() as tape:
        output = model2(features_tf, training=True)
        loss = nll_loss(tf.gather(labels_tf, idx_train), tf.gather(output, idx_train))
    
    gradients = tape.gradient(loss, model2.trainable_variables)
    optimizer2.apply_gradients(zip(gradients, model2.trainable_variables))
    
    if (epoch + 1) % 25 == 0:
        train_preds = tf.argmax(tf.gather(output, idx_train), axis=1)
        acc_train = tf.reduce_mean(tf.cast(tf.equal(train_preds, tf.gather(labels_tf, idx_train)), tf.float32))
        print(f"   Epoch {epoch+1}: loss={loss.numpy():.4f}, train_acc={acc_train.numpy():.4f}")

output_test = model2(features_tf, training=False)
test_preds = tf.argmax(tf.gather(output_test, idx_test), axis=1)
acc_test = tf.reduce_mean(tf.cast(tf.equal(test_preds, tf.gather(labels_tf, idx_test)), tf.float32))
print(f"   Test accuracy: {acc_test.numpy():.4f}")

print("\n5. Testing raw logits output with from_logits=True...")

model3 = TestModel(output_type='logits')
optimizer3 = optimizers.Adam(learning_rate=0.01)
loss_fn3 = losses.SparseCategoricalCrossentropy(from_logits=True)

for epoch in range(100):
    with tf.GradientTape() as tape:
        output = model3(features_tf, training=True)
        loss = loss_fn3(tf.gather(labels_tf, idx_train), tf.gather(output, idx_train))
    
    gradients = tape.gradient(loss, model3.trainable_variables)
    optimizer3.apply_gradients(zip(gradients, model3.trainable_variables))
    
    if (epoch + 1) % 25 == 0:
        train_preds = tf.argmax(tf.gather(output, idx_train), axis=1)
        acc_train = tf.reduce_mean(tf.cast(tf.equal(train_preds, tf.gather(labels_tf, idx_train)), tf.float32))
        print(f"   Epoch {epoch+1}: loss={loss.numpy():.4f}, train_acc={acc_train.numpy():.4f}")

output_test = model3(features_tf, training=False)
test_preds = tf.argmax(tf.gather(output_test, idx_test), axis=1)
acc_test = tf.reduce_mean(tf.cast(tf.equal(test_preds, tf.gather(labels_tf, idx_test)), tf.float32))
print(f"   Test accuracy: {acc_test.numpy():.4f}")

print("\n6. Testing softmax output with SparseCategoricalCrossentropy...")

model4 = TestModel(output_type='softmax')
optimizer4 = optimizers.Adam(learning_rate=0.01)
loss_fn4 = losses.SparseCategoricalCrossentropy(from_logits=False)

for epoch in range(100):
    with tf.GradientTape() as tape:
        output = model4(features_tf, training=True)
        loss = loss_fn4(tf.gather(labels_tf, idx_train), tf.gather(output, idx_train))
    
    gradients = tape.gradient(loss, model4.trainable_variables)
    optimizer4.apply_gradients(zip(gradients, model4.trainable_variables))
    
    if (epoch + 1) % 25 == 0:
        train_preds = tf.argmax(tf.gather(output, idx_train), axis=1)
        acc_train = tf.reduce_mean(tf.cast(tf.equal(train_preds, tf.gather(labels_tf, idx_train)), tf.float32))
        print(f"   Epoch {epoch+1}: loss={loss.numpy():.4f}, train_acc={acc_train.numpy():.4f}")

output_test = model4(features_tf, training=False)
test_preds = tf.argmax(tf.gather(output_test, idx_test), axis=1)
acc_test = tf.reduce_mean(tf.cast(tf.equal(test_preds, tf.gather(labels_tf, idx_test)), tf.float32))
print(f"   Test accuracy: {acc_test.numpy():.4f}")

print("\n" + "=" * 80)
print("Summary")
print("=" * 80)
print("The issue is likely with the loss function and output type combination.")
print("")
print("In PyTorch:")
print("  - F.nll_loss expects log_softmax outputs")
print("  - F.cross_entropy expects raw logits")
print("")
print("In TensorFlow:")
print("  - SparseCategoricalCrossentropy(from_logits=False) expects probabilities (softmax)")
print("  - SparseCategoricalCrossentropy(from_logits=True) expects raw logits")
print("")
print("If using log_softmax, we should either:")
print("  1. Use from_logits=False (since log_softmax is in log probability space)")
print("  2. Or use raw logits with from_logits=True")
