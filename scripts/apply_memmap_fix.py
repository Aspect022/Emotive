import json, sys
sys.stdout.reconfigure(encoding='utf-8')

NOTEBOOK = "CogProfile_Net_v2_Colab-1.ipynb"
with open(NOTEBOOK, "r", encoding="utf-8") as f:
    nb = json.load(f)

for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    
    # 1. Step 3: compute_all_scalograms with memmap + in-place EA
    if "def compute_all_scalograms" in src:
        src = src.replace("X_out = X_win.copy()", "X_out = X_win  # in-place: saves 271 MB")
        
        old_comp = """def compute_all_scalograms(X_win, filters_fft, batch=128):
    N=len(X_win); out=np.empty((N,14,N_FREQ,WIN),dtype=np.float16)"""
        new_comp = """def compute_all_scalograms(X_win, filters_fft, batch=128):
    N=len(X_win)
    mmap_path = "/content/scalograms.dat"
    if os.path.exists(mmap_path): os.remove(mmap_path)
    out = np.memmap(mmap_path, dtype=np.float16, mode="w+", shape=(N,14,N_FREQ,WIN))"""
        
        if old_comp in src:
            src = src.replace(old_comp, new_comp)
            src = src.replace("    return out", "    out.flush()\n    return np.memmap(mmap_path, dtype=np.float16, mode=\"r\", shape=(N,14,N_FREQ,WIN))")
            print("Updated compute_all_scalograms with np.memmap")
        cell["source"] = [src]

    # 2. Step 6: DataLoaders with num_workers=0, pin_memory=False
    if "simclr_loader=DataLoader" in src:
        src = src.replace("num_workers=2,pin_memory=True", "num_workers=0,pin_memory=False")
        src = src.replace("num_workers=2, pin_memory=True", "num_workers=0, pin_memory=False")
        cell["source"] = [src]
        print("Updated DataLoaders in Step 6 to num_workers=0, pin_memory=False")

    # 3. Step 8: Final Evaluation DataLoader
    if "lo=DataLoader(ds,256,num_workers=2" in src or "lo=DataLoader(ds,256" in src:
        src = src.replace("num_workers=2,pin_memory=True", "num_workers=0,pin_memory=False")
        src = src.replace("num_workers=2, pin_memory=True", "num_workers=0, pin_memory=False")
        cell["source"] = [src]
        print("Updated DataLoader in Step 8 to num_workers=0, pin_memory=False")

with open(NOTEBOOK, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Local notebook updated successfully.")
