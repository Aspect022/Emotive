import json, sys
sys.stdout.reconfigure(encoding='utf-8')

with open('CogProfile_Net_v2_Colab-1.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

def get_src(idx):
    return ''.join(nb['cells'][idx]['source'])

def set_src(idx, new_src):
    nb['cells'][idx]['source'] = [new_src]

# Find EEGDataset cell
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code' and 'class EEGDataset' in ''.join(cell['source']):
        c13 = i
        break

src13 = get_src(c13)

# Print the EEGDataset __getitem__ return section to find exact string
start = src13.find('def __getitem__')
print("=== EEGDataset __getitem__ ===")
print(src13[start:start+600])
print()

# Check what spec_augment looks like after injection
print("=== spec_augment present? ===", 'spec_augment' in src13)
print("=== SpecAugment applied in getitem? ===", 'sc = spec_augment' in src13 or 'spec_augment(sc)' in src13)
