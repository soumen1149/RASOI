from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.data.build import build_yolo_dataset, build_dataloader
from ultralytics.cfg import get_cfg
import torch
import yaml
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.cluster.hierarchy import cophenet
from scipy.spatial.distance import squareform

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#model = YOLO('/home/soumen/RASOI/runs/detect/train4/weights/best.pt').to(device)
model = YOLO('yolov8l.pt').to(device)
#model = YOLO('/home/soumen/RASOI_v2/yolov8l.yaml').to(device)
model.train(data='/home/soumen/RASOI_v2/train data_v3/data_v2.yaml', 
            epochs=20
            #freeze=10,
            #Adding hierarchical custom parameters
            #hierarchy_path="/home/soumen/Soumen/RASOI/hierarchy.pt",
            #num_nodes=125,
            #leaf_nodes=63,
            #alpha=0.2
            )
