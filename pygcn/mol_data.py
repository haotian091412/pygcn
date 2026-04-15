import os
import csv
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
from torch.utils.data import Dataset, DataLoader

lg = RDLogger.logger()
lg.setLevel(RDLogger.ERROR)

CACHE_DIR = '/Users/haotianma/Documents/gsb_project/solo/4/pygcn/data/cache'

ATOM_TYPES = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P', 'H']


def one_hot_encoding(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))


def get_atom_features(atom):
    features = []
    features += one_hot_encoding(atom.GetSymbol(), ATOM_TYPES)
    features += one_hot_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5])
    try:
        implicit_valence = atom.GetValence(Chem.rdchem.ValenceType.IMPLICIT)
    except:
        implicit_valence = atom.GetImplicitValence()
    features += one_hot_encoding(implicit_valence, [0, 1, 2, 3, 4, 5])
    features += [atom.GetIsAromatic()]
    features += [atom.IsInRing()]
    return np.array(features, dtype=np.float32)


def get_bond_features(bond):
    features = []
    bond_type = bond.GetBondType()
    features += [
        bond_type == Chem.rdchem.BondType.SINGLE,
        bond_type == Chem.rdchem.BondType.DOUBLE,
        bond_type == Chem.rdchem.BondType.TRIPLE,
        bond_type == Chem.rdchem.BondType.AROMATIC
    ]
    features += [bond.GetIsConjugated()]
    features += [bond.IsInRing()]
    return np.array(features, dtype=np.float32)


def smiles_to_graph(smiles, add_hs=True, use_3d=False, precomputed_coords=None):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    if add_hs:
        mol = Chem.AddHs(mol)
    
    num_atoms = mol.GetNumAtoms()
    
    atom_features = []
    for i in range(num_atoms):
        atom = mol.GetAtomWithIdx(i)
        atom_features.append(get_atom_features(atom))
    atom_features = np.array(atom_features)
    
    if precomputed_coords is not None:
        coords = precomputed_coords
    else:
        coords_generated = False
        coords = None
        
        if use_3d:
            try:
                params = AllChem.ETKDGv3()
                params.randomSeed = 42
                params.useSmallRingTorsions = True
                exit_code = AllChem.EmbedMolecule(mol, params)
                if exit_code == 0:
                    try:
                        AllChem.MMFFOptimizeMolecule(mol)
                    except:
                        pass
                    if mol.GetNumConformers() > 0:
                        conf = mol.GetConformer()
                        coords = []
                        for i in range(num_atoms):
                            pos = conf.GetAtomPosition(i)
                            coords.append([pos.x, pos.y, pos.z])
                        coords = np.array(coords, dtype=np.float32)
                        coords_generated = True
            except:
                pass
            
            if not coords_generated:
                try:
                    params = AllChem.ETKDGv2()
                    params.randomSeed = 42
                    exit_code = AllChem.EmbedMolecule(mol, params)
                    if exit_code == 0 and mol.GetNumConformers() > 0:
                        conf = mol.GetConformer()
                        coords = []
                        for i in range(num_atoms):
                            pos = conf.GetAtomPosition(i)
                            coords.append([pos.x, pos.y, pos.z])
                        coords = np.array(coords, dtype=np.float32)
                        coords_generated = True
                except:
                    pass
            
            if not coords_generated:
                try:
                    AllChem.Compute2DCoords(mol)
                    if mol.GetNumConformers() > 0:
                        conf = mol.GetConformer()
                        coords = []
                        for i in range(num_atoms):
                            pos = conf.GetAtomPosition(i)
                            coords.append([pos.x, pos.y, pos.z])
                        coords = np.array(coords, dtype=np.float32)
                        coords_generated = True
                except:
                    pass
        else:
            try:
                AllChem.Compute2DCoords(mol)
                if mol.GetNumConformers() > 0:
                    conf = mol.GetConformer()
                    coords = []
                    for i in range(num_atoms):
                        pos = conf.GetAtomPosition(i)
                        coords.append([pos.x, pos.y, pos.z])
                    coords = np.array(coords, dtype=np.float32)
                    coords_generated = True
            except:
                pass
        
        if coords is None:
            coords = np.zeros((num_atoms, 3), dtype=np.float32)
    
    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edge_index.append([i, j])
        edge_index.append([j, i])
        bond_feat = get_bond_features(bond)
        edge_attr.append(bond_feat)
        edge_attr.append(bond_feat)
    
    if len(edge_index) == 0:
        edge_index = np.zeros((0, 2), dtype=np.int64)
        edge_attr = np.zeros((0, 6), dtype=np.float32)
    else:
        edge_index = np.array(edge_index, dtype=np.int64)
        edge_attr = np.array(edge_attr, dtype=np.float32)
    
    return {
        'x': atom_features,
        'coords': coords,
        'edge_index': edge_index,
        'edge_attr': edge_attr,
        'num_atoms': num_atoms
    }


def load_cached_coords(dataset_name):
    cache_file = os.path.join(CACHE_DIR, f'{dataset_name}_3d_coords.npz')
    if not os.path.exists(cache_file):
        return None
    
    data = np.load(cache_file, allow_pickle=True)
    return {
        'smiles': data['smiles'],
        'labels': data['labels'],
        'coords': data['coords'],
        'train_indices': data['train_indices'],
        'val_indices': data['val_indices'],
        'test_indices': data['test_indices']
    }


class CachedMoleculeDataset(Dataset):
    def __init__(self, dataset_name, split='train', task_type='classification'):
        self.task_type = task_type
        self.split = split
        
        self.cache_data = load_cached_coords(dataset_name)
        if self.cache_data is None:
            raise ValueError(f"Cache not found for {dataset_name}. Please run precompute_3d_coords.py first.")
        
        if split == 'train':
            self.indices = self.cache_data['train_indices']
        elif split == 'val':
            self.indices = self.cache_data['val_indices']
        elif split == 'test':
            self.indices = self.cache_data['test_indices']
        else:
            raise ValueError(f"Unknown split: {split}")
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        smiles = self.cache_data['smiles'][actual_idx]
        label = self.cache_data['labels'][actual_idx]
        coords = self.cache_data['coords'][actual_idx]
        
        graph = smiles_to_graph(smiles, precomputed_coords=coords)
        
        if graph is None:
            return None
        
        return {
            'x': torch.FloatTensor(graph['x']),
            'coords': torch.FloatTensor(graph['coords']),
            'edge_index': torch.LongTensor(graph['edge_index'].T) if len(graph['edge_index']) > 0 else torch.LongTensor(2, 0),
            'edge_attr': torch.FloatTensor(graph['edge_attr']),
            'num_atoms': graph['num_atoms'],
            'label': torch.FloatTensor([label]) if self.task_type == 'regression' else torch.LongTensor([int(label)])
        }


class MoleculeDataset(Dataset):
    def __init__(self, csv_path, task_type='classification', use_3d=False):
        self.smiles_list = []
        self.labels = []
        self.task_type = task_type
        self.use_3d = use_3d
        
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.smiles_list.append(row['smiles'].strip())
                if task_type == 'classification':
                    self.labels.append(int(float(row['y'])))
                else:
                    self.labels.append(float(row['y']))
    
    def __len__(self):
        return len(self.smiles_list)
    
    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        label = self.labels[idx]
        
        graph = smiles_to_graph(smiles, use_3d=self.use_3d)
        
        if graph is None:
            return None
        
        return {
            'x': torch.FloatTensor(graph['x']),
            'coords': torch.FloatTensor(graph['coords']),
            'edge_index': torch.LongTensor(graph['edge_index'].T) if len(graph['edge_index']) > 0 else torch.LongTensor(2, 0),
            'edge_attr': torch.FloatTensor(graph['edge_attr']),
            'num_atoms': graph['num_atoms'],
            'label': torch.FloatTensor([label]) if self.task_type == 'regression' else torch.LongTensor([label])
        }


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    
    batch_x = []
    batch_coords = []
    batch_edge_index = []
    batch_edge_attr = []
    batch_labels = []
    batch_ptr = [0]
    
    for i, data in enumerate(batch):
        batch_x.append(data['x'])
        batch_coords.append(data['coords'])
        
        edge_index = data['edge_index'].clone()
        edge_index[0] += batch_ptr[-1]
        edge_index[1] += batch_ptr[-1]
        batch_edge_index.append(edge_index)
        
        batch_edge_attr.append(data['edge_attr'])
        batch_labels.append(data['label'])
        batch_ptr.append(batch_ptr[-1] + data['num_atoms'])
    
    return {
        'x': torch.cat(batch_x, dim=0),
        'coords': torch.cat(batch_coords, dim=0),
        'edge_index': torch.cat(batch_edge_index, dim=1) if len(batch_edge_index) > 0 else torch.LongTensor(2, 0),
        'edge_attr': torch.cat(batch_edge_attr, dim=0) if len(batch_edge_attr) > 0 else torch.FloatTensor(0, 6),
        'labels': torch.cat(batch_labels, dim=0),
        'ptr': torch.LongTensor(batch_ptr)
    }


def load_molecule_dataset(dataset_name, split='train', batch_size=32, shuffle=True, use_3d=False, use_cache=True):
    if use_cache and use_3d:
        if dataset_name == 'bbbp':
            task_type = 'classification'
        else:
            task_type = 'regression'
        
        try:
            dataset = CachedMoleculeDataset(dataset_name, split=split, task_type=task_type)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
            return dataloader
        except:
            pass
    
    data_path = f'/Users/haotianma/Documents/gsb_project/solo/4/pygcn/data/molecules/{dataset_name}_{split}.csv'
    
    if dataset_name == 'bbbp':
        task_type = 'classification'
    else:
        task_type = 'regression'
    
    dataset = MoleculeDataset(data_path, task_type=task_type, use_3d=use_3d)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    
    return dataloader
