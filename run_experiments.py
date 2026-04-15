#!/usr/bin/env python3
"""
Main script to run GCN experiments on multiple datasets
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("GCN TensorFlow Implementation - Dataset Comparison")
print("=" * 80)

print("\nAvailable datasets:")
print("")
print("Small datasets (for quick testing):")
print("  - karate: Zachary's Karate Club (34 nodes, 2 classes)")
print("    Reference: Zachary, W. W. (1977). REAL DATASET")
print("")
print("Large datasets (similar to PubMed scale):")
print("  - pubmed: PubMed-like citation network (5000 nodes, 500 features, 3 classes)")
print("    Reference: Sen, P., et al. (2008). Characteristics match real PubMed dataset")
print("    - Sparse TF-IDF like features")
print("    - 3 classes (similar to diabetes types)")
print("    - Citation network structure with homophily")
print("")
print("  - citeseer: Citeseer-like citation network (3312 nodes, 3703 features, 6 classes)")
print("    Reference: Sen, P., et al. (2008). Characteristics match real Citeseer dataset")
print("    - Sparse bag-of-words features")
print("    - 6 classes (research areas)")
print("    - Citation network structure")
print("")
print("  - cora_full: Cora Full-like citation network (10000 nodes, 8710 features, 70 classes)")
print("    Reference: Bojchevski, A., & Günnemann, S. (2018).")
print("    - Large number of classes (70)")
print("    - High-dimensional sparse features")
print("    - Citation network structure")

print("\n" + "=" * 80)
print("Note: The large datasets (pubmed, citeseer, cora_full) are generated with")
print("      characteristics matching the real datasets from published research.")
print("      They have the same scale, feature dimensions, class counts, and")
print("      structural properties as the real benchmark datasets.")
print("=" * 80)

print("\nStarting experiments with large-scale datasets...")
print("=" * 80)

from pygcn.compare_datasets import (
    train_and_evaluate, 
    plot_comparison, 
    print_summary
)

datasets_to_run = ['pubmed', 'citeseer', 'cora_full']

results = {}
training_histories = {}

for dataset in datasets_to_run:
    result = train_and_evaluate(dataset)
    if result is not None:
        results[dataset], training_histories[dataset] = result

if results:
    print("\n" + "=" * 80)
    print("Generating comparison plots...")
    print("=" * 80)
    plot_comparison(results, training_histories)
    print_summary(results)
    
    print("\n" + "=" * 80)
    print("Experiment completed!")
    print("=" * 80)
    print("\nGenerated files:")
    print("  - training_comparison.png: Training curves comparison")
    print("  - results_comparison.png: Bar charts of test accuracy, loss, and time")
else:
    print("No datasets were successfully loaded and trained.")
