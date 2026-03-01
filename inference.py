import torch
from dataset import CityscapesDetection
from model import get_model
from config import DEVICE, LIMIT_SAMPLES

def collate_fn(batch):
    return tuple(zip(*batch))

def main():
    # Load model
    model = get_model(pretrained=False)
    model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # Load dataset (can use val or test split)
    dataset = CityscapesDetection(split="val", limit=LIMIT_SAMPLES)

    for idx in range(5):  # visualize first 5 images
        image, target = dataset[idx]
        with torch.no_grad():
            prediction = model([image.to(DEVICE)])
        boxes = prediction[0]["boxes"].cpu()
        labels = prediction[0]["labels"].cpu()
        scores = prediction[0]["scores"].cpu()
        print(f"Image {idx} predictions:")
        for b, l, s in zip(boxes, labels, scores):
            print(f"Label {l}, Score {s:.2f}, Box {b}")


if __name__ == "__main__":
    main()