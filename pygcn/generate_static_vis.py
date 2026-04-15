from __future__ import division
from __future__ import print_function

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from pygcn.models import GCN
from pygcn.utils import load_data, accuracy
import scipy.sparse as sp


def generate_visualization():
    print("Loading data...")
    adj, features, labels, idx_train, idx_val, idx_test = load_data()
    
    save_dir = os.path.join(os.path.dirname(__file__), '..', 'saved_models')
    
    # Try to load saved test data first (which has the correct output from training)
    test_data_path = os.path.join(save_dir, 'test_data.pth')
    if os.path.exists(test_data_path):
        print("Loading saved test data...")
        test_data = torch.load(test_data_path, map_location=torch.device('cpu'))
        output = test_data['output']
        print("Using saved output from training")
    else:
        # If no saved test data, load model and compute predictions
        print("Loading model...")
        model = GCN(nfeat=features.shape[1],
                     nhid=16,
                     nclass=labels.max().item() + 1,
                     dropout=0.5)
        
        model_path = os.path.join(save_dir, 'gcn_model.pth')
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
            print("Loaded saved model from:", model_path)
        else:
            print("No saved model found. Using untrained model.")
        
        model.eval()
        
        print("Computing predictions...")
        with torch.no_grad():
            output = model(features, adj)
    
    preds = output.max(1)[1]
    node_correct = preds.eq(labels).numpy()
    test_acc = accuracy(output[idx_test], labels[idx_test]).item()
    print(f"Test set accuracy: {test_acc:.4f}")
    
    test_indices = idx_test.numpy()
    
    print("Creating graph...")
    G = nx.Graph()
    
    for idx in test_indices:
        G.add_node(int(idx), 
                   label=int(labels[idx].item()),
                   pred=int(preds[idx].item()),
                   correct=bool(node_correct[idx]))
    
    adj_matrix = adj.to_dense().numpy()
    for i in test_indices:
        for j in test_indices:
            if i < j and adj_matrix[i, j] > 0:
                G.add_edge(int(i), int(j))
    
    print(f"Graph created with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    
    print("Computing node layout...")
    pos = nx.spring_layout(G, k=0.15, iterations=50, seed=42)
    
    class_colors = plt.cm.tab10(np.linspace(0, 1, labels.max().item() + 1))
    
    print("Generating visualization...")
    fig, ax = plt.subplots(figsize=(16, 14))
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    
    edges = list(G.edges())
    if edges:
        nx.draw_networkx_edges(G, pos, ax=ax, 
                               edge_color='gray', alpha=0.5, width=1)
    
    node_colors = []
    node_sizes = []
    node_edgecolors = []
    
    for node in G.nodes():
        node_data = G.nodes[node]
        color = class_colors[node_data['label']].copy()
        
        if node_data['correct']:
            node_edgecolors.append('green')
            node_sizes.append(300)
        else:
            node_edgecolors.append('red')
            node_sizes.append(300)
        
        node_colors.append(color)
    
    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_color=node_colors,
                           node_size=node_sizes,
                           edgecolors=node_edgecolors,
                           linewidths=2)
    
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=6, font_weight='bold')
    
    ax.set_title(f'GCN Visualization - Cora Test Set\n'
                 f'Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)\n'
                 f'Green border = Correct Prediction | Red border = Incorrect Prediction', 
                 fontsize=14, fontweight='bold')
    
    ax.axis('off')
    
    legend_elements = []
    for i in range(labels.max().item() + 1):
        legend_elements.append(Line2D([0], [0], marker='o', color='w', 
                                      markerfacecolor=class_colors[i], 
                                      markersize=10, label=f'Class {i}'))
    
    legend_elements.append(Line2D([0], [0], marker='o', color='w', 
                                  markerfacecolor='white', markeredgecolor='green',
                                  markersize=10, markeredgewidth=2, label='Correct Prediction'))
    legend_elements.append(Line2D([0], [0], marker='o', color='w', 
                                  markerfacecolor='white', markeredgecolor='red',
                                  markersize=10, markeredgewidth=2, label='Incorrect Prediction'))
    
    ax.legend(handles=legend_elements, loc='upper right', 
                   bbox_to_anchor=(1.0, 1.0), fontsize=10)
    
    os.makedirs(save_dir, exist_ok=True)
    output_path = os.path.join(save_dir, 'gcn_visualization.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_path}")
    plt.close()
    
    print("\n=== Visualization Summary ===")
    print(f"Total test nodes: {G.number_of_nodes()}")
    print(f"Total edges: {G.number_of_edges()}")
    print(f"Test accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    correct_count = sum(1 for n in G.nodes() if G.nodes[n]['correct'])
    incorrect_count = G.number_of_nodes() - correct_count
    print(f"Correct predictions: {correct_count}")
    print(f"Incorrect predictions: {incorrect_count}")
    
    return output_path


if __name__ == '__main__':
    generate_visualization()
