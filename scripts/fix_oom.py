"""
OOM fix: reduce SCALOGRAMS from 9.2 GB to 6.9 GB
Changes:
  1. N_FREQ=64 -> N_FREQ=48  (saves 2.3 GB)
  2. EA in-place (no X_win.copy)  (saves 286 MB)
  3. del X_raw, y, pids + gc.collect before scalograms  (saves ~250 MB)
"""
import json, sys
sys.stdout.reconfigure(encoding='utf-8')

with open('CogProfile_Net_v2_Colab-1.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

def get_src(idx):
    return ''.join(nb['cells'][idx]['source'])

def set_src(idx, s):
    nb['cells'][idx]['source'] = [s]

# -- Find the EA cell (cell 7 after our earlier patch)
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code' and 'euclidean_align_subjects' in ''.join(cell['source']):
        c7 = i; break

src = get_src(c7)

# FIX 1: N_FREQ=64 -> N_FREQ=48
if 'N_FREQ=64' in src:
    src = src.replace('N_FREQ=64', 'N_FREQ=48')
    print("FIX 1: N_FREQ=64 -> N_FREQ=48 (SCALOGRAMS: 9.2 GB -> 6.9 GB)")
else:
    print("WARN: N_FREQ=64 not found")

# FIX 2: EA in-place (no copy)
if 'X_out = X_win.copy()' in src:
    src = src.replace(
        'X_out = X_win.copy()',
        'X_out = X_win  # in-place: boolean indexing creates copy of X_s anyway'
    )
    print("FIX 2: EA in-place, no X_win.copy() (saves 286 MB)")
else:
    print("WARN: X_out = X_win.copy() not found")

# FIX 3: del X_raw, y, pids BEFORE EA call
# Find the line: X_win = euclidean_align_subjects(X_win, subj_ids)
# and insert del + gc.collect just before it
target = 'X_win = euclidean_align_subjects(X_win, subj_ids)'
if target in src and 'del X_raw, y, pids' not in src:
    src = src.replace(
        target,
        'del X_raw, y, pids  # free ~250 MB before 6.9 GB scalogram allocation\ngc.collect()\n' + target
    )
    print("FIX 3: del X_raw, y, pids + gc.collect() inserted before EA")
elif 'del X_raw, y, pids' in src:
    print("FIX 3: del X_raw already present (skipping)")
else:
    print("WARN: EA call line not found")

set_src(c7, src)

with open('CogProfile_Net_v2_Colab-1.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

# Verify
src_check = get_src(c7)
print()
print("VERIFY N_FREQ=48:", 'N_FREQ=48' in src_check)
print("VERIFY no copy:", 'X_out = X_win.copy()' not in src_check)
print("VERIFY del before EA:", 'del X_raw, y, pids' in src_check)
print()
# Estimate new SCALOGRAMS size (assuming ~37k windows after STEP=32)
n = 37000
size_gb = n * 14 * 48 * 128 * 2 / 1e9
print(f"Estimated SCALOGRAMS size: {size_gb:.2f} GB  (was ~9.2 GB)")
print(f"Estimated peak RAM: {size_gb + 0.3 + 1.5:.2f} GB  (free: ~11.1 GB)")
print("Notebook saved.")
