"""VL4 dataset loaders and image-grouped split utilities."""

from src.data.pope_data import POPE_SPLITS, POPEDataset
from src.data.splits import (
    assign_split,
    build_unique_pope_pairs,
    hash_image_key,
    load_split_manifest,
    make_image_grouped_split,
    save_split_manifest,
    summarize_split_counts,
)

__all__ = [
    "POPE_SPLITS",
    "POPEDataset",
    "assign_split",
    "build_unique_pope_pairs",
    "hash_image_key",
    "load_split_manifest",
    "make_image_grouped_split",
    "save_split_manifest",
    "summarize_split_counts",
]
