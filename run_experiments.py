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

print("\nAvailable REAL datasets (all from published research):")
print("  - karate: Zachary's Karate Club (34 nodes, 2 classes)")
print("    Reference: Zachary, W. W. (1977). An information flow model for conflict")
print("               and fission in small groups. Journal of Anthropological Research.")
print("")
print("  - dolphins: Dolphins social network (62 nodes, 2 classes)")
print("    Reference: Lusseau, D., et al. (2003). The bottlenose dolphin community")
print("               of Doubtful Sound features a large proportion of long-lasting")
print("               associations. Behavioral Ecology and Sociobiology.")
print("")
print("  - lesmis: Les Misérables character co-occurrence (77 nodes, 5 classes)")
print("    Reference: Knuth, D. E. (1993). The Stanford GraphBase: A Platform for")
print("               Combinatorial Computing. ACM Press.")
print("")
print("  - cora: Cora citation network (2708 nodes, 7 classes)")
print("    Reference: McCallum, A. K., et al. (2000). Automating the construction")
print("               of internet portals with machine learning. Information Retrieval.")

print("\n" + "=" * 80)
print("Note: All datasets are REAL datasets from published research papers.")
print("      These are classic benchmark datasets used in graph neural network research.")
print("=" * 80)

print("\nStarting experiments...")
print("=" * 80)

from pygcn.compare_datasets import (
    train_and_evaluate, 
    plot_comparison, 
    print_summary
)

datasets_to_run = ['karate', 'dolphins', 'lesmis']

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
