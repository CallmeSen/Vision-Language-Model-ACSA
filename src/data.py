import json
import os
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from typing import List, Dict, Any, Optional, Tuple

from src.config import (
    DATA_DIR, IMAGE_SIZE, MAX_IMAGES, MAX_TEXT_LEN,
    ASPECT_LABELS, NUM_ASPECTS, VIT_NAME,
)

SENTIMENT_TO_CLASS = {
    "Irrelative": 0,
    "Negative": 1,
    "Neutral": 2,
    "Positive": 3,
}

_siglip_processor = None

def _get_siglip_processor():
    global _siglip_processor
    if _siglip_processor is None:
        from transformers import AutoProcessor
        _siglip_processor = AutoProcessor.from_pretrained(VIT_NAME)
    return _siglip_processor


class MultimodalSentimentDataset(Dataset):
    """
    Per-aspect dataset: each instance is fixed to one aspect.
    Loads text and images for each sample.
    """

    def __init__(
        self,
        split: str,
        data_dir: str = DATA_DIR,
        load_roi: bool = True,
    ):
        self.split = split
        self.data_dir = data_dir
        self.load_roi = load_roi

        split_file = os.path.join(data_dir, f"{split}.json")
        with open(split_file, "r", encoding="utf-8") as f:
            self.samples = json.load(f)

        self.image_dir = os.path.join(data_dir, "image")

        # Load roi_data.csv: per image_name → list of {boxes, labels}
        roi_csv_path = os.path.join(data_dir, "roi_data.csv")
        if load_roi and os.path.exists(roi_csv_path):
            self.roi_df = pd.read_csv(roi_csv_path)
            self._build_roi_dict()
        else:
            self.roi_df = None
            self._roi_dict = {}

    def _build_roi_dict(self):
        """Group roi_data.csv by file_name → list of {boxes, labels} per image."""
        self._roi_dict = {}
        if self.roi_df is None:
            return
        for _, row in self.roi_df.iterrows():
            file_name = str(row["file_name"])
            box = [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
            label = str(row.get("label", "object"))
            if file_name not in self._roi_dict:
                self._roi_dict[file_name] = {"boxes": [], "labels": []}
            self._roi_dict[file_name]["boxes"].append(box)
            self._roi_dict[file_name]["labels"].append(label)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, image_name: str) -> Optional[Image.Image]:
        """Load and preprocess a single image."""
        image_path = os.path.join(self.image_dir, image_name)
        try:
            img = Image.open(image_path).convert("RGB")
            img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
            return img
        except (FileNotFoundError, IOError):
            return None

    def _images_to_tensor(self, images: List[Optional[Image.Image]]) -> torch.Tensor:
        """Convert list of PIL images (None for padded slots) to [M, 3, H, W] tensor using SigLIP processor.
        Padded slots remain zero tensors."""
        processor = _get_siglip_processor()
        tensor = torch.zeros((MAX_IMAGES, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.float32)

        for i, img in enumerate(images[:MAX_IMAGES]):
            if img is None:
                continue  # leave tensor[i] as zeros (padded slot)
            img = img.convert("RGB")
            inputs = processor(images=img, return_tensors="pt")
            tensor[i] = inputs["pixel_values"][0]

        return tensor

    def _get_aspect_label(self, sample: Dict) -> Dict[int, int]:
        """
        Extract all aspect-sentiment labels for this sample.
        Returns dict: aspect_idx → class_id (0-3).
        """
        labels = {}
        text_img_labels = sample.get("text_img_label", [])
        for lbl_str in text_img_labels:
            for idx, aspect_name in enumerate(ASPECT_LABELS):
                prefix = f"{aspect_name}#"
                if lbl_str.startswith(prefix):
                    sentiment = lbl_str[len(prefix):]
                    class_id = SENTIMENT_TO_CLASS.get(sentiment, 0)
                    labels[idx] = class_id
        return labels

    def _get_image_names(self, sample: Dict) -> List[str]:
        """Get list of image filenames for this sample."""
        return sample.get("list_img", [])

    def _find_roi_for_image(self, image_name: str) -> Optional[Dict[str, Any]]:
        """Resolve ROI data by exact filename, then by filename stem."""
        roi = self._roi_dict.get(image_name)
        if roi is not None:
            return roi
        return self._roi_dict.get(os.path.splitext(image_name)[0])

    def _get_roi_for_image(self, image_name: str) -> Dict[str, Any]:
        """Return copied ROI data for an image, or an empty ROI payload."""
        roi = self._find_roi_for_image(image_name)
        if roi is None:
            return {"boxes": [], "labels": []}
        return {"boxes": [box[:] for box in roi["boxes"]], "labels": roi["labels"][:]}

    def get_roi_coverage(self) -> Dict[str, int]:
        """Return deterministic ROI coverage independent of DataLoader workers."""
        coverage = {
            "image_references": 0,
            "filename_matches": 0,
            "filename_unmatched": 0,
            "images_with_boxes": 0,
            "boxes_supplied": 0,
        }
        if not self.load_roi:
            return coverage
        for sample in self.samples:
            for image_name in self._get_image_names(sample):
                coverage["image_references"] += 1
                roi = self._find_roi_for_image(image_name)
                if roi is None:
                    coverage["filename_unmatched"] += 1
                    continue
                coverage["filename_matches"] += 1
                box_count = len(roi["boxes"])
                if box_count:
                    coverage["images_with_boxes"] += 1
                    coverage["boxes_supplied"] += box_count
        return coverage

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]

        comment = sample.get("comment", "")

        image_names = self._get_image_names(sample)
        # Collect real images; pad with None so padded slots stay as zero tensors
        images = []
        for name in image_names[:MAX_IMAGES]:
            img = self._load_image(name)
            images.append(img)  # may be None if load failed

        num_real = len([img for img in images if img is not None])

        # Build explicit image mask: 1 for real images, 0 for padded slots.
        # Set mask per-slot to avoid misalignment if a non-terminal image fails to load.
        image_mask = torch.zeros(MAX_IMAGES, dtype=torch.float32)
        for i, img in enumerate(images[:MAX_IMAGES]):
            if img is not None:
                image_mask[i] = 1.0

        images_tensor = self._images_to_tensor(images)

        aspect_labels = self._get_aspect_label(sample)

        # Build roi_data per image (only for real images)
        roi_data_per_img = [self._get_roi_for_image(name) for name in image_names]

        # Store raw images (None for padded) for ROI cropping in encode_roi
        raw_images = images[:MAX_IMAGES]
        while len(raw_images) < MAX_IMAGES:
            raw_images.append(None)

        return {
            "comment": comment,
            "pixel_values": images_tensor,
            "image_mask": image_mask,
            "raw_images": raw_images,
            "image_names": image_names,
            "aspect_labels": aspect_labels,
            "roi_data": roi_data_per_img,
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    image_masks = torch.stack([b["image_mask"] for b in batch])
    comments = [b["comment"] for b in batch]
    image_names = [b["image_names"] for b in batch]
    aspect_labels = [b["aspect_labels"] for b in batch]
    roi_data = [b["roi_data"] for b in batch]
    raw_images = [b["raw_images"] for b in batch]

    return {
        "comments": comments,
        "pixel_values": pixel_values,
        "image_mask": image_masks,
        "image_names": image_names,
        "aspect_labels": aspect_labels,
        "roi_data": roi_data,
        "raw_images": raw_images,
    }


def build_dataloaders(
    batch_size: int = 4,
    data_dir: str = DATA_DIR,
    num_workers: int = 4,
) -> Dict[str, DataLoader]:
    dataloaders = {}
    for split in ["train", "dev", "test"]:
        dataset = MultimodalSentimentDataset(
            split=split,
            data_dir=data_dir,
        )
        dataloaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            collate_fn=collate_fn,
        )
    return dataloaders


def build_dataloader(
    split: str,
    tokenizer,
    batch_size: int = 4,
    data_dir: str = DATA_DIR,
    num_workers: int = 4,
    shuffle: bool = True,
) -> DataLoader:
    dataset = MultimodalSentimentDataset(
        split=split,
        data_dir=data_dir,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
