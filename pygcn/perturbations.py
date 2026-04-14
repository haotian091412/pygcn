import numpy as np
import scipy.sparse as sp
import torch


def random_edge_removal(adj, removal_ratio, seed=42):
    """
    随机删边扰动
    
    参数:
        adj: 邻接矩阵 (scipy sparse matrix 或 torch sparse tensor)
        removal_ratio: 删边比例 (0.0 到 1.0)
        seed: 随机种子
    
    返回:
        扰动后的邻接矩阵
    """
    np.random.seed(seed)
    
    # 转换为 scipy sparse matrix 如果是 torch tensor
    if isinstance(adj, torch.Tensor):
        adj = adj.to_dense().cpu().numpy()
        adj = sp.csr_matrix(adj)
    elif not sp.issparse(adj):
        adj = sp.csr_matrix(adj)
    
    # 获取所有边
    adj = adj.tocoo()
    rows, cols = adj.row, adj.col
    
    # 只考虑上三角部分（避免重复边）
    upper_tri_mask = rows < cols
    upper_rows = rows[upper_tri_mask]
    upper_cols = cols[upper_tri_mask]
    
    num_edges = len(upper_rows)
    num_remove = int(num_edges * removal_ratio)
    
    # 随机选择要删除的边
    if num_remove > 0:
        indices_to_remove = np.random.choice(num_edges, size=num_remove, replace=False)
        
        # 创建掩码
        keep_mask = np.ones(num_edges, dtype=bool)
        keep_mask[indices_to_remove] = False
        
        # 保留的边
        kept_rows = upper_rows[keep_mask]
        kept_cols = upper_cols[keep_mask]
        
        # 重建邻接矩阵（对称）
        new_rows = np.concatenate([kept_rows, kept_cols])
        new_cols = np.concatenate([kept_cols, kept_rows])
        new_data = np.ones(len(new_rows))
        
        # 添加自环
        n = adj.shape[0]
        diag_rows = np.arange(n)
        diag_cols = np.arange(n)
        diag_data = np.ones(n)
        
        new_rows = np.concatenate([new_rows, diag_rows])
        new_cols = np.concatenate([new_cols, diag_cols])
        new_data = np.concatenate([new_data, diag_data])
        
        perturbed_adj = sp.coo_matrix((new_data, (new_rows, new_cols)), shape=adj.shape)
    else:
        perturbed_adj = adj
    
    return perturbed_adj


def random_edge_addition(adj, addition_ratio, seed=42):
    """
    随机加边扰动
    
    参数:
        adj: 邻接矩阵
        addition_ratio: 加边比例 (相对于现有边数)
        seed: 随机种子
    
    返回:
        扰动后的邻接矩阵
    """
    np.random.seed(seed)
    
    # 转换为 scipy sparse matrix
    if isinstance(adj, torch.Tensor):
        adj = adj.to_dense().cpu().numpy()
        adj = sp.csr_matrix(adj)
    elif not sp.issparse(adj):
        adj = sp.csr_matrix(adj)
    
    adj = adj.tocoo()
    n = adj.shape[0]
    
    # 获取现有边（上三角）
    rows, cols = adj.row, adj.col
    upper_tri_mask = rows < cols
    existing_edges = set(zip(rows[upper_tri_mask], cols[upper_tri_mask]))
    num_existing = len(existing_edges)
    
    # 计算要添加的边数
    num_add = int(num_existing * addition_ratio)
    
    # 随机生成新边
    new_edges = set()
    while len(new_edges) < num_add:
        # 随机选择两个不同的节点
        u = np.random.randint(0, n)
        v = np.random.randint(0, n)
        
        if u != v:
            # 确保边不存在
            edge = tuple(sorted([u, v]))
            if edge not in existing_edges and edge not in new_edges:
                new_edges.add(edge)
    
    # 合并现有边和新边
    all_edges = existing_edges.union(new_edges)
    
    # 重建邻接矩阵
    new_rows = []
    new_cols = []
    for u, v in all_edges:
        new_rows.extend([u, v])
        new_cols.extend([v, u])
    
    # 添加自环
    diag_rows = np.arange(n)
    diag_cols = np.arange(n)
    
    new_rows.extend(diag_rows)
    new_cols.extend(diag_cols)
    
    new_data = np.ones(len(new_rows))
    
    perturbed_adj = sp.coo_matrix((new_data, (new_rows, new_cols)), shape=(n, n))
    
    return perturbed_adj


def local_rewiring(adj, rewiring_ratio, seed=42):
    """
    局部重连扰动
    
    参数:
        adj: 邻接矩阵
        rewiring_ratio: 重连比例 (0.0 到 1.0)
        seed: 随机种子
    
    返回:
        扰动后的邻接矩阵
    """
    np.random.seed(seed)
    
    # 转换为 scipy sparse matrix
    if isinstance(adj, torch.Tensor):
        adj = adj.to_dense().cpu().numpy()
        adj = sp.csr_matrix(adj)
    elif not sp.issparse(adj):
        adj = sp.csr_matrix(adj)
    
    adj = adj.tocoo()
    n = adj.shape[0]
    
    # 获取现有边（上三角）
    rows, cols = adj.row, adj.col
    upper_tri_mask = rows < cols
    existing_edges = list(zip(rows[upper_tri_mask], cols[upper_tri_mask]))
    num_edges = len(existing_edges)
    
    # 计算要重连的边数
    num_rewire = int(num_edges * rewiring_ratio)
    
    # 随机选择要重连的边
    if num_rewire > 0:
        indices_to_rewire = np.random.choice(num_edges, size=num_rewire, replace=False)
        
        # 构建邻接列表以便快速查找邻居
        adj_list = {i: set() for i in range(n)}
        for u, v in existing_edges:
            adj_list[u].add(v)
            adj_list[v].add(u)
        
        # 重连边
        rewired_edges = set(existing_edges)
        for idx in indices_to_rewire:
            u, v = existing_edges[idx]
            
            # 移除这条边
            rewired_edges.discard((u, v))
            rewired_edges.discard((v, u))
            adj_list[u].discard(v)
            adj_list[v].discard(u)
            
            # 找到 u 的邻居和 v 的邻居
            neighbors_u = adj_list[u]
            neighbors_v = adj_list[v]
            
            # 尝试找到可以重连的边
            # 策略：在 u 的邻居和 v 的邻居之间寻找可能的重连
            # 或者随机选择一个新的连接
            # 这里使用简单的策略：随机选择两个节点对进行重连
            
            # 尝试找到合适的重连对
            # 从 u 的邻居中选一个，从 v 的邻居中选一个
            if len(neighbors_u) > 0 and len(neighbors_v) > 0:
                # 随机选择 u 的一个邻居和 v 的一个邻居
                nu = np.random.choice(list(neighbors_u))
                nv = np.random.choice(list(neighbors_v))
                
                # 确保这两个节点之间没有边
                if nu != nv and (nu, nv) not in rewired_edges and (nv, nu) not in rewired_edges:
                    # 重连：移除 (u, nu) 和 (v, nv)，添加 (u, nv) 和 (v, nu)
                    rewired_edges.discard((u, nu))
                    rewired_edges.discard((nu, u))
                    rewired_edges.discard((v, nv))
                    rewired_edges.discard((nv, v))
                    
                    rewired_edges.add((u, nv))
                    rewired_edges.add((nv, u))
                    rewired_edges.add((v, nu))
                    rewired_edges.add((nu, v))
            else:
                # 如果没有足够的邻居，尝试其他策略：随机选择两个节点
                # 简单起见，我们跳过这条边的重连
                # 或者尝试随机选择两个新节点
                pass
        
        # 重建邻接矩阵
        new_rows = []
        new_cols = []
        for edge in rewired_edges:
            u, v = edge
            new_rows.append(u)
            new_cols.append(v)
        
        # 添加自环
        diag_rows = np.arange(n)
        diag_cols = np.arange(n)
        
        new_rows.extend(diag_rows)
        new_cols.extend(diag_cols)
        
        new_data = np.ones(len(new_rows))
        
        perturbed_adj = sp.coo_matrix((new_data, (new_rows, new_cols)), shape=(n, n))
    else:
        perturbed_adj = adj
    
    return perturbed_adj


def normalize_adj(adj):
    """
    归一化邻接矩阵 (D^-1/2 * A * D^-1/2)
    
    参数:
        adj: 邻接矩阵
    
    返回:
        归一化后的邻接矩阵
    """
    if sp.issparse(adj):
        adj = adj + sp.eye(adj.shape[0])
        rowsum = np.array(adj.sum(1))
        r_inv = np.power(rowsum, -1).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = sp.diags(r_inv)
        adj = r_mat_inv.dot(adj)
        return adj
    else:
        adj = adj + np.eye(adj.shape[0])
        rowsum = np.array(adj.sum(1))
        r_inv = np.power(rowsum, -1).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = np.diag(r_inv)
        adj = r_mat_inv.dot(adj)
        return adj


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """
    将 scipy sparse matrix 转换为 torch sparse tensor
    """
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
    )
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)
