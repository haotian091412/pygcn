from __future__ import division
from __future__ import print_function

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseButton
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from pygcn.models import GCN
from pygcn.utils import load_data, accuracy, normalize, sparse_mx_to_torch_sparse_tensor
import scipy.sparse as sp


class GCNVisualizer:
    def __init__(self):
        # Load data
        self.adj, self.features, self.labels, self.idx_train, self.idx_val, self.idx_test = load_data()
        
        # Load model
        self.model = GCN(nfeat=self.features.shape[1],
                         nhid=16,
                         nclass=self.labels.max().item() + 1,
                         dropout=0.5)
        
        # Try to load saved model
        save_dir = os.path.join(os.path.dirname(__file__), '..', 'saved_models')
        model_path = os.path.join(save_dir, 'gcn_model.pth')
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
            print("Loaded saved model from:", model_path)
        else:
            print("No saved model found. Using untrained model.")
        
        self.model.eval()
        
        # Get test set indices
        self.test_indices = self.idx_test.numpy()
        
        # Compute initial predictions
        self.compute_predictions()
        
        # Create graph
        self.create_graph()
        
        # Setup visualization
        self.setup_visualization()
        
        # Interaction state
        self.selected_node = None
        self.dragging_node = None
        self.adding_edge = False
        self.edge_start = None
        self.temp_line = None
        
    def compute_predictions(self):
        """Compute model predictions and accuracy"""
        with torch.no_grad():
            self.output = self.model(self.features, self.adj)
            self.preds = self.output.max(1)[1]
            
            # Compute accuracy for each node
            self.node_correct = self.preds.eq(self.labels).numpy()
            
            # Compute test set accuracy
            self.test_acc = accuracy(self.output[self.idx_test], self.labels[self.idx_test]).item()
            print(f"Test set accuracy: {self.test_acc:.4f}")
    
    def create_graph(self):
        """Create NetworkX graph from adjacency matrix"""
        self.G = nx.Graph()
        
        # Add nodes (only test set nodes)
        for idx in self.test_indices:
            self.G.add_node(int(idx), 
                           label=int(self.labels[idx].item()),
                           pred=int(self.preds[idx].item()),
                           correct=bool(self.node_correct[idx]))
        
        # Add edges (only between test set nodes)
        adj_matrix = self.adj.to_dense().numpy()
        for i in self.test_indices:
            for j in self.test_indices:
                if i < j and adj_matrix[i, j] > 0:
                    self.G.add_edge(int(i), int(j))
        
        print(f"Graph created with {self.G.number_of_nodes()} nodes and {self.G.number_of_edges()} edges")
    
    def setup_visualization(self):
        """Setup matplotlib visualization"""
        self.fig, self.ax = plt.subplots(figsize=(14, 12))
        plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
        
        # Compute layout
        print("Computing node layout...")
        self.pos = nx.spring_layout(self.G, k=0.15, iterations=50, seed=42)
        
        # Define colors for different classes
        self.class_colors = plt.cm.tab10(np.linspace(0, 1, self.labels.max().item() + 1))
        
        # Connect event handlers
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        
        # Create info text
        self.info_text = self.ax.text(0.02, 0.98, '', transform=self.ax.transAxes,
                                      verticalalignment='top', fontsize=10,
                                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Create legend
        self.create_legend()
        
        # Initial draw
        self.draw_graph()
        
    def create_legend(self):
        """Create legend for node colors"""
        legend_elements = []
        for i in range(self.labels.max().item() + 1):
            legend_elements.append(Line2D([0], [0], marker='o', color='w', 
                                          markerfacecolor=self.class_colors[i], 
                                          markersize=10, label=f'Class {i}'))
        
        # Add legend for correct/incorrect
        legend_elements.append(Line2D([0], [0], marker='o', color='w', 
                                      markerfacecolor='green', markersize=10, 
                                      label='Correct Prediction'))
        legend_elements.append(Line2D([0], [0], marker='o', color='w', 
                                      markerfacecolor='red', markersize=10, 
                                      label='Incorrect Prediction'))
        
        self.ax.legend(handles=legend_elements, loc='upper right', 
                       bbox_to_anchor=(1.0, 1.0), fontsize=8)
    
    def draw_graph(self):
        """Draw the graph"""
        self.ax.clear()
        
        # Draw edges
        edges = list(self.G.edges())
        if edges:
            nx.draw_networkx_edges(self.G, self.pos, ax=self.ax, 
                                   edge_color='gray', alpha=0.5, width=1)
        
        # Draw nodes with different colors based on class
        node_colors = []
        node_sizes = []
        node_edgecolors = []
        
        for node in self.G.nodes():
            node_data = self.G.nodes[node]
            # Base color based on true label
            color = self.class_colors[node_data['label']].copy()
            
            # Adjust alpha based on correctness
            if node_data['correct']:
                # Correct prediction: green border
                node_edgecolors.append('green')
                node_sizes.append(300)
            else:
                # Incorrect prediction: red border
                node_edgecolors.append('red')
                node_sizes.append(300)
            
            node_colors.append(color)
        
        # Draw nodes
        self.node_collection = nx.draw_networkx_nodes(self.G, self.pos, ax=self.ax,
                                                       node_color=node_colors,
                                                       node_size=node_sizes,
                                                       edgecolors=node_edgecolors,
                                                       linewidths=2)
        
        # Draw node labels
        nx.draw_networkx_labels(self.G, self.pos, ax=self.ax, font_size=8, font_weight='bold')
        
        # Set title
        self.ax.set_title(f'GCN Visualization - Test Set Accuracy: {self.test_acc:.4f}\n'
                         f'Click edge to delete | Press "a" then click two nodes to add edge | '
                         f'Hover node for details', fontsize=12)
        
        # Remove axis
        self.ax.axis('off')
        
        # Redraw info text
        self.fig.canvas.draw_idle()
    
    def get_node_at_position(self, event):
        """Get node at mouse position"""
        if event.xdata is None or event.ydata is None:
            return None
        
        mouse_pos = np.array([event.xdata, event.ydata])
        
        # Find closest node
        min_dist = float('inf')
        closest_node = None
        
        for node, pos in self.pos.items():
            dist = np.linalg.norm(mouse_pos - pos)
            if dist < 0.05 and dist < min_dist:  # Threshold for node selection
                min_dist = dist
                closest_node = node
        
        return closest_node
    
    def get_edge_at_position(self, event):
        """Get edge at mouse position"""
        if event.xdata is None or event.ydata is None:
            return None
        
        mouse_pos = np.array([event.xdata, event.ydata])
        
        # Check each edge
        for edge in self.G.edges():
            u, v = edge
            pos_u = np.array(self.pos[u])
            pos_v = np.array(self.pos[v])
            
            # Calculate distance from point to line segment
            line_vec = pos_v - pos_u
            point_vec = mouse_pos - pos_u
            
            line_len = np.linalg.norm(line_vec)
            if line_len == 0:
                continue
            
            line_unitvec = line_vec / line_len
            point_vec_scaled = point_vec / line_len
            
            t = np.dot(line_unitvec, point_vec_scaled)
            t = max(0, min(1, t))
            
            nearest_point = pos_u + t * line_vec
            dist = np.linalg.norm(mouse_pos - nearest_point)
            
            if dist < 0.03:  # Threshold for edge selection
                return edge
        
        return None
    
    def on_click(self, event):
        """Handle mouse click events"""
        if event.inaxes != self.ax:
            return
        
        if event.button == MouseButton.LEFT:
            # Check if we're in add edge mode
            if self.adding_edge:
                node = self.get_node_at_position(event)
                if node is not None:
                    if self.edge_start is None:
                        # First node selected
                        self.edge_start = node
                        self.info_text.set_text(f'Selected start node: {node}\n'
                                               f'Click second node to add edge')
                        self.fig.canvas.draw_idle()
                    else:
                        # Second node selected - add edge
                        if node != self.edge_start and not self.G.has_edge(self.edge_start, node):
                            self.G.add_edge(self.edge_start, node)
                            self.update_adjacency_matrix()
                            self.compute_predictions()
                            self.info_text.set_text(f'Added edge: {self.edge_start} - {node}\n'
                                                   f'Test accuracy: {self.test_acc:.4f}')
                            self.draw_graph()
                        else:
                            self.info_text.set_text(f'Edge already exists or same node\n'
                                                   f'Press "a" to add a new edge')
                        
                        # Reset add edge mode
                        self.adding_edge = False
                        self.edge_start = None
                        self.fig.canvas.draw_idle()
            else:
                # Check if clicking on an edge
                edge = self.get_edge_at_position(event)
                if edge is not None:
                    # Delete edge
                    self.G.remove_edge(*edge)
                    self.update_adjacency_matrix()
                    self.compute_predictions()
                    self.info_text.set_text(f'Deleted edge: {edge[0]} - {edge[1]}\n'
                                           f'Test accuracy: {self.test_acc:.4f}')
                    self.draw_graph()
                else:
                    # Check if clicking on a node (for dragging)
                    node = self.get_node_at_position(event)
                    if node is not None:
                        self.dragging_node = node
    
    def on_release(self, event):
        """Handle mouse release events"""
        self.dragging_node = None
    
    def on_motion(self, event):
        """Handle mouse motion events"""
        if event.inaxes != self.ax:
            return
        
        # Update info text based on hover
        node = self.get_node_at_position(event)
        if node is not None:
            node_data = self.G.nodes[node]
            true_label = node_data['label']
            pred_label = node_data['pred']
            correct = node_data['correct']
            
            # Get prediction probability
            with torch.no_grad():
                probs = F.softmax(self.output[node], dim=0)
                pred_prob = probs[pred_label].item()
            
            self.info_text.set_text(f'Node: {node}\n'
                                   f'True Label: {true_label}\n'
                                   f'Predicted Label: {pred_label}\n'
                                   f'Prediction Probability: {pred_prob:.4f}\n'
                                   f'Correct: {correct}')
        else:
            if not self.adding_edge:
                self.info_text.set_text('')
        
        # Handle node dragging
        if self.dragging_node is not None and event.xdata is not None and event.ydata is not None:
            self.pos[self.dragging_node] = np.array([event.xdata, event.ydata])
            self.draw_graph()
        
        self.fig.canvas.draw_idle()
    
    def on_key_press(self, event):
        """Handle key press events"""
        if event.key == 'a':
            # Enter add edge mode
            self.adding_edge = True
            self.edge_start = None
            self.info_text.set_text('Add edge mode: Click first node')
            self.fig.canvas.draw_idle()
        elif event.key == 'escape':
            # Cancel add edge mode
            self.adding_edge = False
            self.edge_start = None
            self.info_text.set_text('Cancelled add edge mode')
            self.fig.canvas.draw_idle()
    
    def update_adjacency_matrix(self):
        """Update adjacency matrix based on current graph"""
        n = self.features.shape[0]
        adj = sp.lil_matrix((n, n), dtype=np.float32)
        
        # Add edges from original adjacency matrix
        original_adj = self.adj.to_dense().numpy()
        for i in range(n):
            for j in range(n):
                if original_adj[i, j] > 0:
                    adj[i, j] = 1.0
        
        # Update with current graph edges (only for test nodes)
        for i in self.test_indices:
            for j in self.test_indices:
                if self.G.has_edge(int(i), int(j)):
                    adj[i, j] = 1.0
                    adj[j, i] = 1.0
                else:
                    adj[i, j] = 0.0
                    adj[j, i] = 0.0
        
        # Normalize adjacency matrix
        adj = normalize(adj + sp.eye(adj.shape[0]))
        self.adj = sparse_mx_to_torch_sparse_tensor(adj)
    
    def show(self):
        """Show the visualization"""
        plt.show()


def main():
    visualizer = GCNVisualizer()
    visualizer.show()


if __name__ == '__main__':
    main()
