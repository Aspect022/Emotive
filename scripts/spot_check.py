import json, sys
sys.stdout.reconfigure(encoding='utf-8')

with open('CogProfile_Net_v2_Colab-1.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

def get_src(idx):
    return ''.join(nb['cells'][idx]['source'])

# Find and print the evaluate function else branch + check for issues
src15 = get_src(15)
pos = src15.find('avg_alpha = torch.stack')
print("=== TTA else branch ===")
print(src15[pos:pos+500])

# Also check for potential issue: unused scipy import
src7 = get_src(7)
print("\n=== scipy import usage ===")
print("'sla' import found:", 'import scipy.linalg as sla' in src7)
print("'sla.' used:", 'sla.' in src7)

# Check compute_loss return statement is intact
src11 = get_src(11)
pos11 = src11.find('def compute_loss')
print("\n=== Full compute_loss ===")
print(src11[pos11:pos11+500])
