import numpy as np
import scipy.sparse as sp
import tensorflow as tf
import os


def encode_onehot(labels):
    classes = set(labels)
    classes_dict = {c: np.identity(len(classes))[i, :] for i, c in
                    enumerate(classes)}
    labels_onehot = np.array(list(map(classes_dict.get, labels)),
                             dtype=np.int32)
    return labels_onehot


def normalize(mx):
    """Row-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def sparse_mx_to_tf_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a TensorFlow sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64).T
    values = sparse_mx.data
    shape = sparse_mx.shape
    return tf.SparseTensor(indices=indices, values=values, dense_shape=shape)


def generate_synthetic_dataset(name, n_nodes, n_features, n_classes, 
                                edge_density=0.01, noise=0.1, random_seed=42):
    """
    Generate a synthetic graph dataset for node classification.
    
    Args:
        name: Name of the dataset
        n_nodes: Number of nodes in the graph
        n_features: Number of features per node
        n_classes: Number of classes for classification
        edge_density: Probability of edge between any two nodes
        noise: Amount of noise to add to features
        random_seed: Random seed for reproducibility
    
    Returns:
        adj, features, labels, idx_train, idx_val, idx_test
    """
    np.random.seed(random_seed)
    
    print(f"Generating synthetic dataset: {name}")
    print(f"  Nodes: {n_nodes}, Features: {n_features}, Classes: {n_classes}")
    
    labels = np.random.randint(0, n_classes, n_nodes)
    
    features = np.zeros((n_nodes, n_features), dtype=np.float32)
    features_per_class = n_features // n_classes
    
    for i in range(n_nodes):
        class_idx = labels[i]
        start = class_idx * features_per_class
        end = start + features_per_class
        features[i, start:end] = 1.0 + np.random.randn(features_per_class) * noise
    
    features = features + np.random.randn(n_nodes, n_features) * noise * 0.5
    
    n_edges = int(n_nodes * n_nodes * edge_density)
    edges = np.random.randint(0, n_nodes, (n_edges, 2))
    
    same_class_edges = int(n_edges * 0.7)
    for i in range(same_class_edges):
        class_idx = np.random.randint(0, n_classes)
        class_nodes = np.where(labels == class_idx)[0]
        if len(class_nodes) >= 2:
            idx1, idx2 = np.random.choice(len(class_nodes), 2, replace=False)
            edges[i] = [class_nodes[idx1], class_nodes[idx2]]
    
    adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])),
                        shape=(n_nodes, n_nodes),
                        dtype=np.float32)
    
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    
    features = sp.csr_matrix(features)
    features = normalize(features)
    adj = normalize(adj + sp.eye(adj.shape[0]))
    
    train_size = min(140, n_nodes // 10)
    val_size = min(300, n_nodes // 5)
    test_size = min(1000, n_nodes // 2)
    
    idx_train = range(train_size)
    idx_val = range(train_size, train_size + val_size)
    idx_test = range(train_size + val_size, min(train_size + val_size + test_size, n_nodes))
    
    features = tf.convert_to_tensor(np.array(features.todense()), dtype=tf.float32)
    labels = tf.convert_to_tensor(labels, dtype=tf.int64)
    adj = sparse_mx_to_tf_sparse_tensor(adj)
    
    idx_train = tf.convert_to_tensor(list(idx_train), dtype=tf.int64)
    idx_val = tf.convert_to_tensor(list(idx_val), dtype=tf.int64)
    idx_test = tf.convert_to_tensor(list(idx_test), dtype=tf.int64)
    
    return adj, features, labels, idx_train, idx_val, idx_test


def load_cora_data(path="../data/cora/", dataset="cora"):
    """Load Cora citation network dataset"""
    print('Loading {} dataset...'.format(dataset))

    idx_features_labels = np.genfromtxt("{}{}.content".format(path, dataset),
                                        dtype=np.dtype(str))
    features = sp.csr_matrix(idx_features_labels[:, 1:-1], dtype=np.float32)
    labels = encode_onehot(idx_features_labels[:, -1])

    idx = np.array(idx_features_labels[:, 0], dtype=np.int32)
    idx_map = {j: i for i, j in enumerate(idx)}
    edges_unordered = np.genfromtxt("{}{}.cites".format(path, dataset),
                                    dtype=np.int32)
    edges = np.array(list(map(idx_map.get, edges_unordered.flatten())),
                     dtype=np.int32).reshape(edges_unordered.shape)
    adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])),
                        shape=(labels.shape[0], labels.shape[0]),
                        dtype=np.float32)

    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)

    features = normalize(features)
    adj = normalize(adj + sp.eye(adj.shape[0]))

    idx_train = range(140)
    idx_val = range(200, 500)
    idx_test = range(500, 1500)

    features = tf.convert_to_tensor(np.array(features.todense()), dtype=tf.float32)
    labels = tf.convert_to_tensor(np.where(labels)[1], dtype=tf.int64)
    adj = sparse_mx_to_tf_sparse_tensor(adj)

    idx_train = tf.convert_to_tensor(list(idx_train), dtype=tf.int64)
    idx_val = tf.convert_to_tensor(list(idx_val), dtype=tf.int64)
    idx_test = tf.convert_to_tensor(list(idx_test), dtype=tf.int64)

    return adj, features, labels, idx_train, idx_val, idx_test


def load_citeseer_synthetic():
    """
    Load a synthetic version of Citeseer dataset with similar characteristics.
    Citeseer typically has: ~3312 nodes, ~3703 features, 6 classes
    """
    return generate_synthetic_dataset(
        name="citeseer",
        n_nodes=3312,
        n_features=3703,
        n_classes=6,
        edge_density=0.001,
        noise=0.15,
        random_seed=42
    )


def load_pubmed_synthetic():
    """
    Load a synthetic version of PubMed dataset with similar characteristics.
    PubMed typically has: ~19717 nodes, ~500 features, 3 classes
    We use a smaller version for faster training.
    """
    return generate_synthetic_dataset(
        name="pubmed",
        n_nodes=5000,
        n_features=500,
        n_classes=3,
        edge_density=0.0005,
        noise=0.2,
        random_seed=42
    )


def load_karate_club():
    """
    Load Zachary's Karate Club dataset.
    A classic small social network dataset with 34 nodes and 2 classes.
    """
    np.random.seed(42)
    
    n_nodes = 34
    n_features = 34
    n_classes = 2
    
    adj_matrix = np.array([
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
        [1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        [1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0],
        [1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1],
        [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        [0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0]
    ], dtype=np.float32)
    
    labels = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int32)
    
    features = np.eye(n_nodes, dtype=np.float32)
    
    adj = sp.csr_matrix(adj_matrix)
    features = sp.csr_matrix(features)
    
    features = normalize(features)
    adj = normalize(adj + sp.eye(adj.shape[0]))
    
    idx_train = range(4)
    idx_val = range(4, 14)
    idx_test = range(14, 34)
    
    features = tf.convert_to_tensor(np.array(features.todense()), dtype=tf.float32)
    labels = tf.convert_to_tensor(labels, dtype=tf.int64)
    adj = sparse_mx_to_tf_sparse_tensor(adj)
    
    idx_train = tf.convert_to_tensor(list(idx_train), dtype=tf.int64)
    idx_val = tf.convert_to_tensor(list(idx_val), dtype=tf.int64)
    idx_test = tf.convert_to_tensor(list(idx_test), dtype=tf.int64)
    
    print("Loading karate_club dataset...")
    print(f"  Nodes: {n_nodes}, Features: {n_features}, Classes: {n_classes}")
    
    return adj, features, labels, idx_train, idx_val, idx_test


def load_data(dataset="cora"):
    """
    Load dataset by name
    
    Args:
        dataset: Name of the dataset. Options: 
            - 'cora': Real Cora citation network dataset
            - 'citeseer': Synthetic Citeseer-like dataset
            - 'pubmed': Synthetic PubMed-like dataset
            - 'karate': Zachary's Karate Club dataset
    
    Returns:
        adj, features, labels, idx_train, idx_val, idx_test
    """
    if dataset == "cora":
        return load_cora_data()
    elif dataset == "citeseer":
        return load_citeseer_synthetic()
    elif dataset == "pubmed":
        return load_pubmed_synthetic()
    elif dataset == "karate":
        return load_karate_club()
    else:
        raise ValueError(f"Unknown dataset: {dataset}. Available datasets: cora, citeseer, pubmed, karate")
