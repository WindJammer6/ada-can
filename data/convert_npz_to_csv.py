import numpy as np
import pandas as pd

# ── Config ──────────────────────────────────────────────────────────────────
NPZ_PATH  = 'WM811K/wm811k-64.npz'      # change to your actual path
OUT_PATH  = 'WM811K/wm811k_64_flat.csv'

# NPZ_PATH  = 'MixedWM38/mixed2m38-64-single.npz'      # change to your actual path
# OUT_PATH  = 'MixedWM38/mixed2m38_64_single_flat.csv'
# ─────────────────────────────────────────────────────────────────────────────

CLASS_NAMES = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring',
               'Loc', 'Random', 'Scratch', 'Near-full', 'none']

print('Loading npz...')
d      = np.load(NPZ_PATH)
data   = d['data']    # expected shape: (N, 64, 64)
labels = d['label']   # expected shape: (N,)

print(f'  data shape : {data.shape}')
print(f'  label shape: {labels.shape}')

# Flatten each 64×64 image → 4096 pixel columns
flat       = data.reshape(len(data), -1)
pixel_cols = [f'pixel_{r}_{c}' for r in range(64) for c in range(64)]

print('Building DataFrame...')
df = pd.DataFrame(flat, columns=pixel_cols)
df.insert(0, 'label_name',   [CLASS_NAMES[l] for l in labels])
df.insert(0, 'label',        labels)
df.insert(0, 'sample_index', range(len(labels)))

print(f'  DataFrame shape: {df.shape}')
print(f'Saving to {OUT_PATH} ...')
df.to_csv(OUT_PATH, index=False)
print('Done.')