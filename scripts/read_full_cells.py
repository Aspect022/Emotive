import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('CogProfile_Net_v2_Colab-1.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Print full content of cells 7, 11, 13, 15
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] != 'code': continue
    src = ''.join(cell['source'])
    if i in [7, 11, 13, 15]:
        print(f'\n{"="*70}')
        print(f'CELL {i} ({len(src)} chars)')
        print('='*70)
        print(src)
