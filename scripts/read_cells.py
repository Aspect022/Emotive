import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open('CogProfile_Net_v2_Colab-1.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
print(f'Total cells: {len(nb["cells"])}')
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] != 'code': continue
    src = ''.join(cell['source'])
    if i in [7, 9, 13, 15]:
        print(f'=== CELL {i} ===')
        print(src[:2500])
        print()
