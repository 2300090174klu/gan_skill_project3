import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class RiceLeafDataset(Dataset):
    def __init__(self, root_dir, classes, img_size=64, transform=None):
        self.root_dir = root_dir
        self.classes = classes
        self.img_size = img_size
        self.image_paths = []
        self.labels = []

        for label, class_name in enumerate(classes):
            class_path = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_path):
                continue

            for img_name in os.listdir(class_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(
                        os.path.join(class_path, img_name)
                    )
                    self.labels.append(label)

        if transform:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5]
                )  # [-1, 1] normalization for DCGAN
            ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        label = self.labels[idx]
        return image, label


# ✅ DataLoader function
def get_dataloader(root_dir, classes, img_size=64, batch_size=64, shuffle=True):
    dataset = RiceLeafDataset(
        root_dir=root_dir,
        classes=classes,
        img_size=img_size
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0   # ✅ WINDOWS FIX
    )

    return dataloader

