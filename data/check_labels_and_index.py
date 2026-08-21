import numpy as np

df = np.load('WM811K/wm811k-64.npz')
labels = df['label']
print("WM811K unique labels:", np.unique(labels))
print("WM811K label counts:", {v: int((labels==v).sum()) for v in np.unique(labels)})

df2 = np.load('MixedWM38/mixed2m38-64-single.npz')
labels2 = df2['label']
print("MixedWM38 unique labels:", np.unique(labels2))
print("MixedWM38 label counts:", {v: int((labels2==v).sum()) for v in np.unique(labels2)})