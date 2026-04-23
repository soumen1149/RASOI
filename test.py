import numpy as np
import pandas as pd
import torch

preds = torch.load("preds.pt", weights_only=False)
print(preds[0].keys())

batch = torch.load("batch.pt", weights_only=False)

print(batch['batch_idx'])
print(batch['cls'])
print(batch['im_file'])

for pred in preds:
    print(pred['cls'])
    print(pred['conf'])