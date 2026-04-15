from pygcn.mol_data import load_molecule_dataset

print('Testing data loading...')
print('='*50)

print('\nLoading BBBP dataset (classification)...')
train_loader = load_molecule_dataset('bbbp', 'train', batch_size=4)
for batch in train_loader:
    if batch:
        print(f'  x shape: {batch["x"].shape}')
        print(f'  coords shape: {batch["coords"].shape}')
        print(f'  edge_index shape: {batch["edge_index"].shape}')
        print(f'  labels: {batch["labels"]}')
        print(f'  ptr: {batch["ptr"]}')
        break

print('\nLoading ESOL dataset (regression)...')
train_loader = load_molecule_dataset('esol', 'train', batch_size=4)
for batch in train_loader:
    if batch:
        print(f'  x shape: {batch["x"].shape}')
        print(f'  coords shape: {batch["coords"].shape}')
        print(f'  edge_index shape: {batch["edge_index"].shape}')
        print(f'  labels: {batch["labels"]}')
        break

print('\nLoading FreeSolv dataset (regression)...')
train_loader = load_molecule_dataset('freesolv', 'train', batch_size=4)
for batch in train_loader:
    if batch:
        print(f'  x shape: {batch["x"].shape}')
        print(f'  coords shape: {batch["coords"].shape}')
        print(f'  edge_index shape: {batch["edge_index"].shape}')
        print(f'  labels: {batch["labels"]}')
        break

print('\n' + '='*50)
print('Data loading test completed successfully!')
