import os

ROOT_DIR = r"D:\gan_skilling_project3\dataset\real_processed"

deleted = 0

for root, dirs, files in os.walk(ROOT_DIR):
    for file in files:
        if file.endswith(".npy"):
            file_path = os.path.join(root, file)
            os.remove(file_path)
            deleted += 1

print(f"✅ Deleted {deleted} .npy files successfully")
