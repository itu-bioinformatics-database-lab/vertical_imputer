import torch


def get_device():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # device = "cpu"
    return device


def get_gpu_usage():
    """Function to get GPU usage using nvidia-smi"""
    result = torch.cuda.memory_summary(device=None, abbreviated=False)
    return result


def reset_weights(m):
    """Try resetting model weights to avoid weight leakage."""
    for layer in m.children():
        if hasattr(layer, "reset_parameters"):
            # print(f"Reset trainable parameters of layer = {layer}")
            layer.reset_parameters()
