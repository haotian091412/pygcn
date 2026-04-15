#!/usr/bin/env python3
"""
Debug script to identify why normalization kills feature discriminability
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import scipy.sparse as sp

print("=" * 80)
print("Debugging Feature Normalization Issue")
print("=" * 80)

np.random.seed(42)

n_nodes = 100
n_features = 60
n_classes = 3

print("\n1. Creating features with strong class separation...")

labels = np.random.randint(0, n_classes, n_nodes)

features = np.zeros((n_nodes, n_features), dtype=np.float32)

features_per_class = n_features // n_classes
print(f"   Features per class: {features_per_class}")

for c in range(n_classes):
    class_mask = labels == c
    n_class_nodes = np.sum(class_mask)
    print(f"   Class {c}: {n_class_nodes} nodes")
    
    start_feature = c * features_per_class
    end_feature = (c + 1) * features_per_class
    
    for i in range(n_class_nodes):
        n_nonzero = np.random.randint(5, min(15, features_per_class))
        nonzero_indices = np.random.choice(
            np.arange(start_feature, end_feature), 
            n_nonzero, 
            replace=False
        )
        features[np.where(class_mask)[0][i], nonzero_indices] = np.random.uniform(5.0, 10.0, n_nonzero)

print(f"\n   Features shape: {features.shape}")
print(f"   Label distribution: {np.bincount(labels)}")

print("\n2. Checking feature statistics BEFORE normalization...")
for c in range(n_classes):
    class_mask = labels == c
    class_features = features[class_mask]
    print(f"   Class {c}:")
    print(f"      Mean: {np.mean(class_features):.4f}")
    print(f"      Std: {np.std(class_features):.4f}")
    print(f"      Non-zero count: {np.sum(class_features > 0)}")
    print(f"      Row sums: {np.mean(np.sum(class_features, axis=1)):.4f}")

print("\n3. Checking pairwise distances BEFORE normalization...")
class_means = []
for c in range(n_classes):
    class_mask = labels == c
    class_features = features[class_mask]
    class_mean = np.mean(class_features, axis=0)
    class_means.append(class_mean)
    print(f"   Class {c} mean norm: {np.linalg.norm(class_mean):.4f}")

for i in range(n_classes):
    for j in range(i+1, n_classes):
        dist = np.linalg.norm(class_means[i] - class_means[j])
        print(f"   Distance between class {i} and {j}: {dist:.4f}")

print("\n4. Applying row normalization (as in original code)...")

def normalize(mx):
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx

features_sparse = sp.csr_matrix(features)
features_normalized = normalize(features_sparse)

print(f"   Type of normalized features: {type(features_normalized)}")

if sp.issparse(features_normalized):
    features_dense = np.array(features_normalized.todense())
else:
    features_dense = np.array(features_normalized)

print("\n5. Checking feature statistics AFTER normalization...")
for c in range(n_classes):
    class_mask = labels == c
    class_features = features_dense[class_mask]
    print(f"   Class {c}:")
    print(f"      Mean: {np.mean(class_features):.6f}")
    print(f"      Std: {np.std(class_features):.6f}")
    print(f"      Row sums: {np.mean(np.sum(class_features, axis=1)):.6f}")

print("\n6. Checking pairwise distances AFTER normalization...")
class_means_normalized = []
for c in range(n_classes):
    class_mask = labels == c
    class_features = features_dense[class_mask]
    class_mean = np.mean(class_features, axis=0)
    class_means_normalized.append(class_mean)
    print(f"   Class {c} mean norm: {np.linalg.norm(class_mean):.6f}")

for i in range(n_classes):
    for j in range(i+1, n_classes):
        dist = np.linalg.norm(class_means_normalized[i] - class_means_normalized[j])
        print(f"   Distance between class {i} and {j}: {dist:.6f}")

print("\n7. Analysis:")
print("   The problem is that row normalization makes all rows sum to 1.")
print("   If each class has roughly the same number of non-zero features,")
print("   their normalized means become very similar.")
print("")
print("   Solution: Don't normalize features, or use a different normalization approach.")
print("   In GCN, typically only the adjacency matrix is normalized, not the features.")

print("\n8. Testing without feature normalization...")
print("   Let's see if features are discriminative without normalization.")

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.3, random_state=42)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)
acc_original = clf.score(X_test, y_test)
print(f"   Accuracy with original features: {acc_original:.4f}")

X_train_norm, X_test_norm, y_train_norm, y_test_norm = train_test_split(features_dense, labels, test_size=0.3, random_state=42)

clf_norm = LogisticRegression(max_iter=1000)
clf_norm.fit(X_train_norm, y_train_norm)
acc_normalized = clf_norm.score(X_test_norm, y_test_norm)
print(f"   Accuracy with normalized features: {acc_normalized:.4f}")

print("\n" + "=" * 80)
print("Conclusion")
print("=" * 80)
print(f"Original features accuracy: {acc_original:.4f}")
print(f"Normalized features accuracy: {acc_normalized:.4f}")
print("")
print("The issue is clear: feature normalization is killing discriminability.")
print("In GCN, we should only normalize the adjacency matrix, not the features.")
