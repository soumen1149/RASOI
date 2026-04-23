import torch

data_path = '/home/soumen/RASOI_v2/train data_v3/data_v2.yaml'
epochs = 100
batch = 16
imgsz = 640
freeze = 10
early_stop_patience = 0
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

base_model_path = '/home/soumen/RASOI_v2/yolov8l.pt'

hierarchy_path = "/home/soumen/RASOI_v2/hierarchy.pt"
num_nodes = 125
leaf_nodes = 63
alpha = 0.25
tal_topk = 6