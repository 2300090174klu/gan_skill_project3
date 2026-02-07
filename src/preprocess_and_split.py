import os
import cv2
import random

# INPUT: original dataset
INPUT_DIR = r"D:\gan_skilling_project3\dataset\real\train"

# OUTPUT: preprocessed JPG dataset
OUTPUT_DIR = r"D:\gan_skilling_project3\dataset\real_processed"

IMG_SIZE = 64
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)

classes = os.listdir(INPUT_DIR)

for class_name in classes:
    class_path = os.path.join(INPUT_DIR, class_name)
    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    total = len(images)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, split_images in splits.items():
        save_dir = os.path.join(OUTPUT_DIR, split, class_name)
        os.makedirs(save_dir, exist_ok=True)

        for img_name in split_images:
            img_path = os.path.join(class_path, img_name)

            img = cv2.imread(img_path)
            if img is None:
                continue

            # Resize
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            # Save as JPG
            save_path = os.path.join(save_dir, img_name)
            cv2.imwrite(save_path, img)

print("✅ Preprocessing completed — images saved as JPG!")
