import json, sys, re

with open('CogProfile_Net_v2_Colab-1.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

def get_src(idx):
    return ''.join(nb['cells'][idx]['source'])

def set_src(idx, src):
    nb['cells'][idx]['source'] = [src]

def find_code_cell(snippet):
    """Return index of first code cell containing the snippet."""
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code' and snippet in ''.join(cell['source']):
            return i
    return None

# ─── Print current cell indices for verification ─────────────────────────────
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        src = ''.join(cell['source'])
        print(f"Cell {i:02d} ({len(src):5d}): {src[:80].replace(chr(10),' | ')}")

print("\nCell containing 'euclidean_align':", find_code_cell('euclidean_align'))
print("Cell 7 has 'make_subwindows':", 'make_subwindows' in get_src(7))
print("Cell 11 has 'compute_loss':", 'compute_loss' in get_src(11))
print("Cell 13 has 'augment_pair':", 'augment_pair' in get_src(13))
print("Cell 15 has 'evaluate':", 'evaluate' in get_src(15))
