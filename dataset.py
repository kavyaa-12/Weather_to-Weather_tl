import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from config import DATA_ROOT, VALID_CLASSES, CLASS_MAP

class CityscapesDetection(Dataset):
    def __init__(self, split="train", limit=None):
        self.split = split
        self.images_root = os.path.join(DATA_ROOT, "leftImg8bit", split)
        self.anns_root = os.path.join(DATA_ROOT, "gtFine", split)
        self.transforms = T.Compose([T.ToTensor()])
        self.limit = limit
        self.samples = self._collect_samples()
        if len(self.samples) == 0:
            raise RuntimeError(f"No samples found in {self.images_root}")

    def _collect_samples(self):
        samples = []
        for city in os.listdir(self.images_root):
            city_img_path = os.path.join(self.images_root, city)
            city_ann_path = os.path.join(self.anns_root, city)
            for img_file in os.listdir(city_img_path):
                if img_file.endswith("_leftImg8bit.png"):
                    ann_file = img_file.replace("_leftImg8bit.png", "_gtFine_polygons.json")
                    if os.path.exists(os.path.join(city_ann_path, ann_file)):
                        samples.append((os.path.join(city_img_path, img_file),
                                        os.path.join(city_ann_path, ann_file)))
        if self.limit:
            samples = samples[:self.limit]
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, ann_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        with open(ann_path, "r") as f:
            ann_data = json.load(f)

        boxes, labels = [], []
        for obj in ann_data.get("objects", []):
            label = obj.get("label")
            if label in CLASS_MAP:
                poly = obj["polygon"]
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                boxes.append([min(xs), min(ys), max(xs), max(ys)])
                labels.append(CLASS_MAP[label])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        target = {"boxes": boxes, "labels": labels, "image_id": torch.tensor([idx])}


        if self.transforms:
            image = self.transforms(image)
        return image, target