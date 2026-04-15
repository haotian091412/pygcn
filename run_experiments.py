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
print("  - cora: Real Cora citation network dataset")
print("  - citeseer: Synthetic Citeseer-like dataset (3312 nodes, 3703 features, 6 classes)")
print("  - pubmed: Synthetic PubMed-like dataset (5000 nodes, 500 features, 3 classes)")
print("  - karate: Zachary's Karate Club dataset (34 nodes, 34 features, 2 classes)")

print("\n" + "=" * 80)
print("Starting experiments...")
print("=" * 80)

from pygcn.compare_datasets import (
    train_and_evaluate, 
    plot_comparison, 
    print_summary
)

datasets_to_run = ['karate', 'citeseer', 'pubmed']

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
