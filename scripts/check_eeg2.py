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

# Find EEGDataset class and its __getitem__
eeg_start = src13.find('\nclass EEGDataset')
eeg_section = src13[eeg_start:eeg_start+1000]
print("=== EEGDataset class (1000 chars) ===")
print(eeg_section)
