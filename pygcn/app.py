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
        
        self.create_representative_subgraph()
        self.compute_predictions()
        self.compute_layout()
        
        print("GCN Visualizer initialized successfully!")
    
    def create_representative_subgraph(self):
        print("Creating representative subgraph...")
        
        full_G = nx.Graph()
        for idx in self.test_indices:
            full_G.add_node(int(idx))
        
        adj_matrix = self.adj.to_dense().numpy()
        for i in self.test_indices:
            for j in self.test_indices:
                if i < j and adj_matrix[i, j] > 0:
                    full_G.add_edge(int(i), int(j))
        
        print(f"Full test graph: {full_G.number_of_nodes()} nodes, {full_G.number_of_edges()} edges")
        
        components = list(nx.connected_components(full_G))
        components.sort(key=lambda x: len(x), reverse=True)
        print(f"Number of connected components: {len(components)}")
        print(f"Largest component size: {len(components[0])} nodes")
        
        largest_component = components[0]
        subgraph = full_G.subgraph(largest_component).copy()
        
        degrees = dict(subgraph.degree())
        start_node = max(degrees, key=degrees.get)
        print(f"Starting BFS from node {start_node} with degree {degrees[start_node]}")
        
        selected_nodes = set()
        queue = [start_node]
        selected_nodes.add(start_node)
        
        class_counts = {}
        start_label = int(self.labels[start_node].item())
        class_counts[start_label] = 1
        
        while queue and len(selected_nodes) < 30:
            current = queue.pop(0)
            neighbors = list(subgraph.neighbors(current))
            
            for neighbor in neighbors:
                if neighbor not in selected_nodes and len(selected_nodes) < 30:
                    neighbor_label = int(self.labels[neighbor].item())
                    
                    if neighbor_label not in class_counts:
                        class_counts[neighbor_label] = 0
                    
                    if class_counts[neighbor_label] < 6:
                        selected_nodes.add(neighbor)
                        class_counts[neighbor_label] += 1
                        queue.append(neighbor)
        
        print(f"Selected {len(selected_nodes)} nodes using BFS")
        print(f"Class distribution: {class_counts}")
        
        self.G = nx.Graph()
        for node in selected_nodes:
            self.G.add_node(node)
        
        for u in selected_nodes:
            for v in selected_nodes:
                if u < v and full_G.has_edge(u, v):
                    self.G.add_edge(u, v)
        
        self.visible_nodes = list(selected_nodes)
        print(f"Subgraph created: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges")
        
        if self.G.number_of_edges() < 10:
            print("Warning: Too few edges. Trying alternative selection...")
            self.create_dense_subgraph(full_G)
    
    def create_dense_subgraph(self, full_G):
        print("Creating dense subgraph with alternative method...")
        
        degrees = dict(full_G.degree())
        sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
        
        selected_nodes = set()
        class_counts = {}
        
        for node, degree in sorted_nodes:
            if degree < 1:
                continue
                
            label = int(self.labels[node].item())
            if label not in class_counts:
                class_counts[label] = 0
            
            if class_counts[label] < 5:
                selected_nodes.add(node)
                class_counts[label] += 1
            
            if len(selected_nodes) >= 25:
                break
        
        for node in list(selected_nodes):
            neighbors = list(full_G.neighbors(node))
            for neighbor in neighbors:
                if len(selected_nodes) < 35:
                    selected_nodes.add(neighbor)
        
        print(f"Alternative selection: {len(selected_nodes)} nodes")
        print(f"Class distribution: {class_counts}")
        
        self.G = nx.Graph()
        for node in selected_nodes:
            self.G.add_node(node)
        
        for u in selected_nodes:
            for v in selected_nodes:
                if u < v and full_G.has_edge(u, v):
                    self.G.add_edge(u, v)
        
        self.visible_nodes = list(selected_nodes)
        print(f"Alternative subgraph: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges")
    
    def compute_predictions(self):
        print("Computing predictions...")
        with torch.no_grad():
            self.output = self.model(self.features, self.adj)
            self.preds = self.output.max(1)[1]
            self.node_correct = self.preds.eq(self.labels).numpy()
            
            visible_indices = torch.tensor(self.visible_nodes, dtype=torch.long)
            self.test_acc = accuracy(self.output[visible_indices], self.labels[visible_indices]).item()
            print(f"Visible nodes accuracy: {self.test_acc:.4f}")
    
    def compute_layout(self):
        print("Computing node layout...")
        self.pos = nx.spring_layout(self.G, k=0.3, iterations=100, seed=42)
        
        min_x = min(p[0] for p in self.pos.values())
        max_x = max(p[0] for p in self.pos.values())
        min_y = min(p[1] for p in self.pos.values())
        max_y = max(p[1] for p in self.pos.values())
        
        for node in self.pos:
            x = (self.pos[node][0] - min_x) / (max_x - min_x) * 700 + 150
            y = (self.pos[node][1] - min_y) / (max_y - min_y) * 500 + 150
            self.pos[node] = np.array([x, y])
    
    def get_edge_id(self, u, v):
        if u < v:
            return f"{u}-{v}"
        else:
            return f"{v}-{u}"
    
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
            u, v = edge
            edges.append({
                'data': {
                    'id': self.get_edge_id(u, v),
                    'source': str(u),
                    'target': str(v)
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
        
        if source not in self.visible_nodes or target not in self.visible_nodes:
            return {'success': False, 'message': 'One or both nodes are not visible'}
        
        if self.G.has_edge(source, target):
            return {'success': False, 'message': 'Edge already exists'}
        
        self.G.add_edge(source, target)
        self.update_adjacency_matrix()
        self.compute_predictions()
        
        return {
            'success': True,
            'message': f'Added edge: {source} - {target}',
            'test_acc': round(self.test_acc, 4),
            'edge_id': self.get_edge_id(source, target)
        }
    
    def remove_edge(self, edge_id):
        print(f"Attempting to remove edge: {edge_id}")
        
        parts = edge_id.split('-')
        if len(parts) != 2:
            return {'success': False, 'message': f'Invalid edge ID format: {edge_id}'}
        
        try:
            source = int(parts[0])
            target = int(parts[1])
        except ValueError:
            return {'success': False, 'message': f'Invalid node IDs in edge: {edge_id}'}
        
        print(f"Parsed edge: {source} - {target}")
        print(f"Current edges: {list(self.G.edges())}")
        
        if not self.G.has_edge(source, target):
            return {'success': False, 'message': f'Edge {source}-{target} does not exist'}
        
        self.G.remove_edge(source, target)
        self.update_adjacency_matrix()
        self.compute_predictions()
        
        print(f"Successfully removed edge: {source} - {target}")
        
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
                if i in self.visible_nodes and j in self.visible_nodes:
                    if self.G.has_edge(int(i), int(j)):
                        adj[i, j] = 1.0
                        adj[j, i] = 1.0
        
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
