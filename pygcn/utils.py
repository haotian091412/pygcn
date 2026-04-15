import numpy as np
import scipy.sparse as sp
import tensorflow as tf
import os
import urllib.request
import zipfile
import tarfile

from pygcn.datasets import load_data as load_dataset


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


def accuracy(output, labels):
    preds = tf.argmax(output, axis=1)
    correct = tf.equal(preds, labels)
    correct = tf.cast(correct, tf.float32)
    return tf.reduce_mean(correct)


def sparse_mx_to_tf_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a TensorFlow sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64).T
    values = sparse_mx.data
    shape = sparse_mx.shape
    return tf.SparseTensor(indices=indices, values=values, dense_shape=shape)


def download_and_extract(url, extract_path):
    """Download and extract a dataset"""
    if not os.path.exists(extract_path):
        os.makedirs(extract_path)
    
    file_name = os.path.join(extract_path, url.split('/')[-1])
    
    if not os.path.exists(file_name):
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, file_name)
        print("Download complete.")
    
    if file_name.endswith('.zip'):
        with zipfile.ZipFile(file_name, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
    elif file_name.endswith('.tar.gz') or file_name.endswith('.tgz'):
        with tarfile.open(file_name, 'r:gz') as tar_ref:
            tar_ref.extractall(extract_path)


def load_data(dataset="cora"):
    """
    Load dataset by name
    
    Args:
        dataset: Name of the dataset. Options: 'cora', 'citeseer', 'pubmed', 'karate'
    
    Returns:
        adj, features, labels, idx_train, idx_val, idx_test
    """
    return load_dataset(dataset)
