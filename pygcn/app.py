from __future__ import division
from __future__ import print_function

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
from flask import Flask, render_template, jsonify, request

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from pygcn.models import GCN
from pygcn.utils import load_data, accuracy, normalize, sparse_mx_to_torch_sparse_tensor
import scipy.sparse as sp

app = Flask(__name__)

class GCNVisualizer:
    def __init__(self):
        print("Initializing GCN Visualizer...")
        
        print("Loading data...")
        self.adj, self.features, self.labels, self.idx_train, self.idx_val, self.idx_test = load_data()
        
        print("Loading model...")
        self.model = GCN(nfeat=self.features.shape[1],
                         nhid=16,
                         nclass=self.labels.max().item() + 1,
                         dropout=0.5)
        
        save_dir = os.path.join(os.path.dirname(__file__), '..', 'saved_models')
        model_path = os.path.join(save_dir, 'gcn_model.pth')
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
            print("Loaded saved model from:", model_path)
        else:
            print("No saved model found. Using untrained model.")
        
        self.model.eval()
        
        self.test_indices = self.idx_test.numpy()
        self.num_classes = self.labels.max().item() + 1
        
        self.class_colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
            '#9467bd', '#8c564b', '#e377c2'
        ]
        
        self.create_graph()
        self.compute_predictions()
        self.compute_layout()
        
        print("GCN Visualizer initialized successfully!")
    
    def create_graph(self):
        print("Creating graph...")
        self.G = nx.Graph()
        
        for idx in self.test_indices:
            self.G.add_node(int(idx))
        
        adj_matrix = self.adj.to_dense().numpy()
        for i in self.test_indices:
            for j in self.test_indices:
                if i < j and adj_matrix[i, j] > 0:
                    self.G.add_edge(int(i), int(j))
        
        print(f"Graph created with {self.G.number_of_nodes()} nodes and {self.G.number_of_edges()} edges")
    
    def compute_predictions(self):
        print("Computing predictions...")
        with torch.no_grad():
            self.output = self.model(self.features, self.adj)
            self.preds = self.output.max(1)[1]
            self.node_correct = self.preds.eq(self.labels).numpy()
            self.test_acc = accuracy(self.output[self.idx_test], self.labels[self.idx_test]).item()
            print(f"Test set accuracy: {self.test_acc:.4f}")
    
    def compute_layout(self):
        print("Computing node layout...")
        self.pos = nx.spring_layout(self.G, k=0.15, iterations=50, seed=42)
        
        min_x = min(p[0] for p in self.pos.values())
        max_x = max(p[0] for p in self.pos.values())
        min_y = min(p[1] for p in self.pos.values())
        max_y = max(p[1] for p in self.pos.values())
        
        for node in self.pos:
            x = (self.pos[node][0] - min_x) / (max_x - min_x) * 800 + 100
            y = (self.pos[node][1] - min_y) / (max_y - min_y) * 600 + 100
            self.pos[node] = np.array([x, y])
    
    def get_graph_data(self):
        nodes = []
        edges = []
        
        for node in self.G.nodes():
            label = int(self.labels[node].item())
            pred = int(self.preds[node].item())
            correct = bool(self.node_correct[node])
            
            with torch.no_grad():
                probs = F.softmax(self.output[node], dim=0)
                pred_prob = probs[pred].item()
            
            nodes.append({
                'data': {
                    'id': str(node),
                    'label': str(node),
                    'true_label': label,
                    'pred_label': pred,
                    'correct': correct,
                    'pred_prob': round(pred_prob, 4),
                    'color': self.class_colors[label % len(self.class_colors)],
                    'border_color': '#00ff00' if correct else '#ff0000'
                },
                'position': {
                    'x': float(self.pos[node][0]),
                    'y': float(self.pos[node][1])
                }
            })
        
        for edge in self.G.edges():
            edges.append({
                'data': {
                    'id': f"{edge[0]}-{edge[1]}",
                    'source': str(edge[0]),
                    'target': str(edge[1])
                }
            })
        
        return {
            'nodes': nodes,
            'edges': edges,
            'test_acc': round(self.test_acc, 4),
            'num_classes': self.num_classes,
            'class_colors': self.class_colors[:self.num_classes]
        }
    
    def add_edge(self, source, target):
        source = int(source)
        target = int(target)
        
        if source == target:
            return {'success': False, 'message': 'Cannot add edge to self'}
        
        if self.G.has_edge(source, target):
            return {'success': False, 'message': 'Edge already exists'}
        
        self.G.add_edge(source, target)
        self.update_adjacency_matrix()
        self.compute_predictions()
        
        return {
            'success': True,
            'message': f'Added edge: {source} - {target}',
            'test_acc': round(self.test_acc, 4)
        }
    
    def remove_edge(self, edge_id):
        parts = edge_id.split('-')
        if len(parts) != 2:
            return {'success': False, 'message': 'Invalid edge ID'}
        
        source = int(parts[0])
        target = int(parts[1])
        
        if not self.G.has_edge(source, target):
            return {'success': False, 'message': 'Edge does not exist'}
        
        self.G.remove_edge(source, target)
        self.update_adjacency_matrix()
        self.compute_predictions()
        
        return {
            'success': True,
            'message': f'Removed edge: {source} - {target}',
            'test_acc': round(self.test_acc, 4)
        }
    
    def update_adjacency_matrix(self):
        n = self.features.shape[0]
        adj = sp.lil_matrix((n, n), dtype=np.float32)
        
        original_adj = self.adj.to_dense().numpy()
        for i in range(n):
            for j in range(n):
                if original_adj[i, j] > 0:
                    adj[i, j] = 1.0
        
        for i in self.test_indices:
            for j in self.test_indices:
                if self.G.has_edge(int(i), int(j)):
                    adj[i, j] = 1.0
                    adj[j, i] = 1.0
                else:
                    adj[i, j] = 0.0
                    adj[j, i] = 0.0
        
        adj = normalize(adj + sp.eye(adj.shape[0]))
        self.adj = sparse_mx_to_torch_sparse_tensor(adj)


visualizer = None

def get_visualizer():
    global visualizer
    if visualizer is None:
        visualizer = GCNVisualizer()
    return visualizer

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/graph', methods=['GET'])
def get_graph():
    vis = get_visualizer()
    return jsonify(vis.get_graph_data())

@app.route('/api/edge', methods=['POST'])
def add_edge():
    vis = get_visualizer()
    data = request.json
    source = data.get('source')
    target = data.get('target')
    
    if source is None or target is None:
        return jsonify({'success': False, 'message': 'Source and target are required'})
    
    result = vis.add_edge(source, target)
    return jsonify(result)

@app.route('/api/edge/<edge_id>', methods=['DELETE'])
def remove_edge(edge_id):
    vis = get_visualizer()
    result = vis.remove_edge(edge_id)
    return jsonify(result)

@app.route('/api/accuracy', methods=['GET'])
def get_accuracy():
    vis = get_visualizer()
    return jsonify({'test_acc': round(vis.test_acc, 4)})

if __name__ == '__main__':
    print("Starting Flask server...")
    app.run(debug=True, host='0.0.0.0', port=5001)
