import json, sys
sys.stdout.reconfigure(encoding='utf-8')

with open('CogProfile_Net_v2_Colab-1.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

def get_src(idx):
    return ''.join(nb['cells'][idx]['source'])

# ── Print every modified section in full for manual inspection ────────────────
sections = {
    "EA function + application": ("euclidean_align_subjects", 7),
    "dec_kl + lambda_dec + compute_loss": ("def dec_kl", 11),
    "spec_augment + electrode_permute": ("def spec_augment", 13),
    "EEGDataset __getitem__": ("class EEGDataset", 13),
    "apply_adabn + evaluate": ("def apply_adabn", 15),
    "Phase 1 training loop": ("PHASE 1", 15),
    "Phase 2b training loop": ("PHASE 2b", 15),
}

for title, (anchor, cell_idx) in sections.items():
    src = get_src(cell_idx)
    pos = src.find(anchor)
    if pos == -1:
        print(f"\n{'='*70}")
        print(f"SECTION: {title}")
        print(f"WARNING: anchor '{anchor}' NOT FOUND in cell {cell_idx}")
        continue
    # Print 80 lines around anchor
    chunk = src[max(0, pos-100):pos+2500]
    print(f"\n{'='*70}")
    print(f"SECTION [{cell_idx}]: {title}")
    print('='*70)
    print(chunk)
    print("... (truncated)")
