"""Exporte racing_dqn_driver2_best.pt vers submission/driver2/model.onnx (poids integres)."""
import os
import torch

from model2 import DuelingQNetwork
from features2 import FEATURE_DIM
from env2 import SPEED_LEVELS, STEER_LEVELS

out_dir = os.path.join("submission", "driver2")
os.makedirs(out_dir, exist_ok=True)
n_actions = len(SPEED_LEVELS) * len(STEER_LEVELS)

model = DuelingQNetwork(FEATURE_DIM, n_actions)
model.load_state_dict(torch.load("racing_dqn_driver2_best.pt", map_location="cpu"))
model.eval()

kwargs = dict(
    input_names=["obs"], output_names=["q_values"],
    dynamic_axes={"obs": {0: "batch"}, "q_values": {0: "batch"}}, opset_version=17,
)
path = os.path.join(out_dir, "model.onnx")
dummy = torch.zeros(1, FEATURE_DIM, dtype=torch.float32)
try:
    torch.onnx.export(model, dummy, path, dynamo=False, **kwargs)
except TypeError:      # vieux torch sans l'argument dynamo
    torch.onnx.export(model, dummy, path, **kwargs)

# Si les poids ont ete ecrits dans un fichier .data, on les remet dans model.onnx
data_file = path + ".data"
if os.path.exists(data_file):
    import onnx
    onnx.save_model(onnx.load(path), path, save_as_external_data=False)
    os.remove(data_file)
    print("Poids integres dans model.onnx")

print("Export OK ->", path)