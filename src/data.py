import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

from src.config import (
    ASPECT_LABELS,
    DATA_DIR,
    IMAGE_SIZE,
    MAX_IMAGES,
    MAX_TEXT_LEN,
    NUM_ASPECTS,
    VIT_NAME,
)

SENTIMENT_TO_CLASS = {
    "Irrelative": 0,
    "Negative": 1,
    "Neutral": 2,
    "Positive": 3,
}

_ASPECT_NAME_TO_IDX = {name: idx for idx, name in enumerate(ASPECT_LABELS)}
_ASPECT_NAME_LOWER_TO_IDX = {name.lower(): idx for idx, name in enumerate(ASPECT_LABELS)}

_siglip_processor = None


def _get_siglip_processor():
    global _siglip_processor
    if _siglip_processor is None:
        from transformers import AutoProcessor
        _siglip_processor = AutoProcessor.from_pretrained(VIT_NAME)
    return _siglip_processor


def _flip_roi_boxes_horizontally(boxes: List[List[float]]) -> List[List[float]]:
    flipped = []
    for box in boxes:
        x1, y1, x2, y2 = [float(c) for c in box]
        max_coord = max(abs(x1), abs(y1), abs(x2), abs(y2))
        ref_w = 1.0 if max_coord <= 1.0 else 512.0
        nx1 = max(0.0, min(ref_w, ref_w - x2))
        nx2 = max(0.0, min(ref_w, ref_w - x1))
        if nx2 < nx1:
            nx1, nx2 = nx2, nx1
        flipped.append([nx1, y1, nx2, y2])
    return flipped


def _augment_image_and_roi(
    img: Image.Image, roi: Dict[str, Any]
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Apply mild geometry-consistent augmentation (horizontal flip + mild color jitter)."""
    out_img = img
    out_roi = {"boxes": [b[:] for b in roi.get("boxes", [])], "labels": list(roi.get("labels", []))}

    if random.random() < 0.5:
        out_img = out_img.transpose(Image.FLIP_LEFT_RIGHT)
        if out_roi["boxes"]:
            out_roi["boxes"] = _flip_roi_boxes_horizontally(out_roi["boxes"])

    if random.random() < 0.5:
        out_img = ImageEnhance.Brightness(out_img).enhance(random.uniform(0.88, 1.12))
        out_img = ImageEnhance.Contrast(out_img).enhance(random.uniform(0.88, 1.12))
        out_img = ImageEnhance.Color(out_img).enhance(random.uniform(0.88, 1.12))

    return out_img, out_roi


class MultimodalSentimentDataset(Dataset):
    def __init__(
        self,
        split: str,
        data_dir: str = DATA_DIR,
        load_roi: bool = True,
        augment: Optional[bool] = None,
    ):
        self.split = split
        self.data_dir = data_dir
        self.load_roi = load_roi
        self.augment = (split == "train") if augment is None else bool(augment)

        split_file = os.path.join(data_dir, f"{split}.json")
        with open(split_file, "r", encoding="utf-8") as f:
            self.samples = json.load(f)

        self.image_dir = os.path.join(data_dir, "image")

        roi_csv_path = os.path.join(data_dir, "roi_data.csv")
        if load_roi and os.path.exists(roi_csv_path):
            self.roi_df = pd.read_csv(roi_csv_path)
            self._build_roi_dict()
        else:
            self.roi_df = None
            self._roi_dict = {}

    def _build_roi_dict(self):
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
        """Load native-resolution RGB image to preserve detail for sharp ROI crops."""
        image_path = os.path.join(self.image_dir, image_name)
        try:
            with Image.open(image_path) as img:
                return img.convert("RGB")
        except (FileNotFoundError, IOError, OSError):
            return None

    def _images_to_tensor(self, images: List[Optional[Image.Image]]) -> torch.Tensor:
        processor = _get_siglip_processor()
        tensor = torch.zeros((MAX_IMAGES, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.float32)

        for i, img in enumerate(images[:MAX_IMAGES]):
            if img is None:
                continue
            resized = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
            inputs = processor(images=resized, return_tensors="pt")
            tensor[i] = inputs["pixel_values"][0]

        return tensor

    def _get_aspect_label(self, sample: Dict) -> Dict[int, int]:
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

    def _get_image_aspect_labels(
        self, sample: Dict, image_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract per-image multi-label aspect targets from ViMACSA `label_each_img`."""
        img_targets = torch.zeros((MAX_IMAGES, NUM_ASPECTS), dtype=torch.float32)
        img_valid = torch.zeros(MAX_IMAGES, dtype=torch.float32)
        label_each_img = sample.get("label_each_img")
        if not isinstance(label_each_img, list):
            return img_targets, img_valid

        for m in range(min(MAX_IMAGES, len(label_each_img))):
            if image_mask[m].item() <= 0:
                continue
            img_valid[m] = 1.0
            for aspect_name in label_each_img[m] or []:
                idx = _ASPECT_NAME_TO_IDX.get(aspect_name)
                if idx is None and isinstance(aspect_name, str):
                    idx = _ASPECT_NAME_LOWER_TO_IDX.get(aspect_name.strip().lower())
                if idx is not None:
                    img_targets[m, idx] = 1.0
        return img_targets, img_valid

    def _get_image_names(self, sample: Dict) -> List[str]:
        return sample.get("list_img", [])

    def _find_roi_for_image(self, image_name: str) -> Optional[Dict[str, Any]]:
        roi = self._roi_dict.get(image_name)
        if roi is not None:
            return roi
        return self._roi_dict.get(os.path.splitext(image_name)[0])

    def _get_roi_for_image(self, image_name: str) -> Dict[str, Any]:
        roi = self._find_roi_for_image(image_name)
        if roi is None:
            return {"boxes": [], "labels": []}
        return {"boxes": [box[:] for box in roi["boxes"]], "labels": roi["labels"][:]}

    def get_roi_coverage(self) -> Dict[str, int]:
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
            for image_name in self._get_image_names(sample)[:MAX_IMAGES]:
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
        images = []
        roi_data_per_img = []
        for name in image_names[:MAX_IMAGES]:
            img = self._load_image(name)
            roi = self._get_roi_for_image(name)
            if img is not None and self.augment:
                img, roi = _augment_image_and_roi(img, roi)
            images.append(img)
            roi_data_per_img.append(roi)

        image_mask = torch.zeros(MAX_IMAGES, dtype=torch.float32)
        for i, img in enumerate(images):
            if img is not None:
                image_mask[i] = 1.0

        images_tensor = self._images_to_tensor(images)
        aspect_labels = self._get_aspect_label(sample)
        image_aspect_labels, image_aspect_valid = self._get_image_aspect_labels(
            sample, image_mask
        )

        raw_images: List[Optional[Image.Image]] = list(images[:MAX_IMAGES])
        while len(raw_images) < MAX_IMAGES:
            raw_images.append(None)

        return {
            "comment": comment,
            "pixel_values": images_tensor,
            "image_mask": image_mask,
            "raw_images": raw_images,
            "image_names": image_names,
            "aspect_labels": aspect_labels,
            "image_aspect_labels": image_aspect_labels,
            "image_aspect_valid": image_aspect_valid,
            "roi_data": roi_data_per_img,
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    image_masks = torch.stack([b["image_mask"] for b in batch])
    out = {
        "comments": [b["comment"] for b in batch],
        "pixel_values": pixel_values,
        "image_mask": image_masks,
        "image_names": [b["image_names"] for b in batch],
        "aspect_labels": [b["aspect_labels"] for b in batch],
        "roi_data": [b["roi_data"] for b in batch],
        "raw_images": [b["raw_images"] for b in batch],
    }
    if "image_aspect_labels" in batch[0]:
        out["image_aspect_labels"] = torch.stack([b["image_aspect_labels"] for b in batch])
        out["image_aspect_valid"] = torch.stack([b["image_aspect_valid"] for b in batch])
    return out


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
