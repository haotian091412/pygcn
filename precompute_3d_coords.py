import os
import csv
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger

lg = RDLogger.logger()
lg.setLevel(RDLogger.ERROR)

DATA_DIR = '/Users/haotianma/Documents/gsb_project/solo/4/pygcn/data/molecules'
CACHE_DIR = '/Users/haotianma/Documents/gsb_project/solo/4/pygcn/data/cache'

os.makedirs(CACHE_DIR, exist_ok=True)

DATASETS = ['bbbp', 'esol', 'freesolv']
SPLITS = ['train', 'val', 'test']


def generate_3d_coords(mol, max_attempts=3):
    if mol is None:
        return None
    
    mol = Chem.AddHs(mol)
    coords = None
    coords_generated = False
    
    for attempt in range(max_attempts):
        try:
            params = AllChem.ETKDGv3()
            params.randomSeed = 42 + attempt
            params.useSmallRingTorsions = True
            params.maxAttempts = 100
            
            exit_code = AllChem.EmbedMolecule(mol, params)
            if exit_code == 0:
                try:
                    AllChem.MMFFOptimizeMolecule(mol)
                except:
                    pass
                
                if mol.GetNumConformers() > 0:
                    conf = mol.GetConformer()
                    coords = []
                    for i in range(mol.GetNumAtoms()):
                        pos = conf.GetAtomPosition(i)
                        coords.append([pos.x, pos.y, pos.z])
                    coords = np.array(coords, dtype=np.float32)
                    coords_generated = True
                    break
        except:
            continue
    
    if not coords_generated:
        try:
            params = AllChem.ETKDGv2()
            params.randomSeed = 42
            exit_code = AllChem.EmbedMolecule(mol, params)
            if exit_code == 0 and mol.GetNumConformers() > 0:
                conf = mol.GetConformer()
                coords = []
                for i in range(mol.GetNumAtoms()):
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
                for i in range(mol.GetNumAtoms()):
                    pos = conf.GetAtomPosition(i)
                    coords.append([pos.x, pos.y, pos.z])
                coords = np.array(coords, dtype=np.float32)
                coords_generated = True
        except:
            pass
    
    if not coords_generated or coords is None:
        coords = np.zeros((mol.GetNumAtoms(), 3), dtype=np.float32)
    
    return coords


def precompute_dataset(dataset_name):
    print(f"\n{'='*60}")
    print(f"Precomputing 3D coordinates for {dataset_name.upper()}")
    print(f"{'='*60}")
    
    all_smiles = []
    all_labels = []
    all_coords = []
    all_split_indices = {'train': [], 'val': [], 'test': []}
    
    current_idx = 0
    
    for split in SPLITS:
        csv_path = os.path.join(DATA_DIR, f'{dataset_name}_{split}.csv')
        if not os.path.exists(csv_path):
            print(f"Warning: {csv_path} not found")
            continue
        
        print(f"\nProcessing {split} split...")
        smiles_list = []
        labels_list = []
        
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                smiles_list.append(row['smiles'].strip())
                labels_list.append(float(row['y']))
        
        total = len(smiles_list)
        success_count = 0
        
        for i, (smiles, label) in enumerate(zip(smiles_list, labels_list)):
            if (i + 1) % 50 == 0 or i == 0:
                print(f"  Processing molecule {i+1}/{total}...")
            
            mol = Chem.MolFromSmiles(smiles)
            coords = generate_3d_coords(mol)
            
            if coords is not None:
                all_smiles.append(smiles)
                all_labels.append(label)
                all_coords.append(coords)
                all_split_indices[split].append(current_idx)
                current_idx += 1
                success_count += 1
        
        print(f"  Successfully processed {success_count}/{total} molecules")
    
    cache_file = os.path.join(CACHE_DIR, f'{dataset_name}_3d_coords.npz')
    
    np.savez(
        cache_file,
        smiles=np.array(all_smiles),
        labels=np.array(all_labels),
        coords=np.array(all_coords, dtype=object),
        train_indices=np.array(all_split_indices['train']),
        val_indices=np.array(all_split_indices['val']),
        test_indices=np.array(all_split_indices['test'])
    )
    
    print(f"\nSaved cache to: {cache_file}")
    print(f"Total molecules: {len(all_smiles)}")
    print(f"  Train: {len(all_split_indices['train'])}")
    print(f"  Val: {len(all_split_indices['val'])}")
    print(f"  Test: {len(all_split_indices['test'])}")
    
    return cache_file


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


if __name__ == '__main__':
    print("="*60)
    print("Precomputing 3D coordinates for all datasets")
    print("="*60)
    print(f"Data directory: {DATA_DIR}")
    print(f"Cache directory: {CACHE_DIR}")
    
    for dataset in DATASETS:
        precompute_dataset(dataset)
    
    print("\n" + "="*60)
    print("All 3D coordinates precomputed successfully!")
    print("="*60)
