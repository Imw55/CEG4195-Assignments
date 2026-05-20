from datasets import load_dataset
import numpy as np
import cv2
import os

splits = ["train", "validation", "test"]

ds = load_dataset("keremberke/satellite-building-segmentation", name="full")

def get_masks(dataset):
    ds_out = {}

    for split in splits:
        res = []

        for d in dataset[split]:
            img = np.array(d["image"])
            h, w = img.shape[:2]

            mask = np.zeros((h, w), dtype=np.uint8)

            for seg in d["objects"]["segmentation"]:
                if len(seg) == 0: continue
                points = np.array(seg).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [points], 1)

            res.append((img, mask))

        ds_out[split] = res

    return ds_out


def save_dataset(dataset):
    base_dir = r"C:\Github\CEG4195\L2\Dataset"

    for split in splits:
        
        img_dir = os.path.join(base_dir, split, "images")
        mask_dir = os.path.join(base_dir, split, "masks")

        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        for i, (img, mask) in enumerate(dataset[split]):

            cv2.imwrite(os.path.join(img_dir, f"img_{i}.png"),cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            mask_to_save = (mask * 255).astype("uint8")
            cv2.imwrite(os.path.join(mask_dir, f"mask_{i}.png"),mask_to_save)


ds_mask = get_masks(ds)
save_dataset(ds_mask)
