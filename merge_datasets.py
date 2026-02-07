import os
import shutil

REAL_DIR = r"D:\gan_skilling_project3\dataset\real\train"
SYNTH_DIR = r"D:\gan_skilling_project3\dataset\gan_generated"
AUG_DIR = r"D:\gan_skilling_project3\dataset\augmented"

CLASSES = ["Bacterial leaf blight", "Brown spot", "Leaf smut"]

os.makedirs(AUG_DIR, exist_ok=True)

for cls in CLASSES:
    os.makedirs(os.path.join(AUG_DIR, cls), exist_ok=True)

    for src_dir in [REAL_DIR, SYNTH_DIR]:
        src_class = os.path.join(src_dir, cls)
        for img in os.listdir(src_class):
            src = os.path.join(src_class, img)
            dst = os.path.join(AUG_DIR, cls, img)

            if not os.path.exists(dst):
                shutil.copy(src, dst)

print("✅ Augmented dataset created")
