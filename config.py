import torch

# Device
DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

# Dataset path (update to your local path)
DATA_ROOT = r"C:\Users\RAMESH\Desktop\Datasets\Cityscapes"  # <-- CHANGE THIS PATH

# Training parameters
BATCH_SIZE = 2
NUM_EPOCHS = 10
LEARNING_RATE = 0.005
LIMIT_SAMPLES = None  # Set to int for debugging, None for full dataset

# Image resizing
IMAGE_SIZE = (1024, 512)  # optional resizing


# Classes for detection
VALID_CLASSES = [
    "car", "person", "traffic light", "traffic sign", "bicycle", "motorcycle", "bus", "truck"
]
CLASS_MAP = {cls: idx + 1 for idx, cls in enumerate(VALID_CLASSES)}
NUM_CLASSES = len(CLASS_MAP) + 1  # +1 for background