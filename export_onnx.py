"""export_onnx.py — Export du modèle DQN vers ONNX."""
import os
import torch
from model import QNetwork
from features import FEATURE_DIM
from env import SPEED_LEVELS, STEER_LEVELS

def export_driver(driver_name, checkpoint_path):
    os.makedirs(f"submission/{driver_name}", exist_ok=True)
    action_dim = len(SPEED_LEVELS) * len(STEER_LEVELS)
    net = QNetwork(FEATURE_DIM, action_dim)
    net.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    net.eval()
    dummy_input = torch.randn(1, FEATURE_DIM)
    out_path = f"submission/{driver_name}/model.onnx"
    torch.onnx.export(
        net, dummy_input, out_path,
        export_params=True, opset_version=17, do_constant_folding=True,
        input_names=['input'], output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    print(f"done {out_path} exporté.")

if __name__ == "__main__":
    export_driver("driver1", "racing_dqn_driver1_best.pt")
    # export_driver("driver2", "racing_dqn_driver2_best.pt")
    # export_driver("driver3", "racing_dqn_driver3_best.pt")