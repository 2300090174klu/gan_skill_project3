from data_loader import get_dataloader
import torch

def main():
    classes = [
        "Bacterial leaf blight",
        "Brown spot",
        "Leaf smut"
    ]

    TRAIN_DIR = r"D:\gan_skilling_project3\dataset\real\train"

    train_loader = get_dataloader(
        root_dir=TRAIN_DIR,
        classes=classes,
        img_size=64,
        batch_size=64,
        shuffle=True
    )

    images, labels = next(iter(train_loader))

    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Labels:", labels[:10])

if __name__ == "__main__":
    main()
