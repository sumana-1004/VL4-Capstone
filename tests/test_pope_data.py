
import json

import pytest
from PIL import Image

from src.data.pope_data import POPEDataset


def test_pope_dataset_loads_records(tmp_path):
    """Test loading a POPE JSONL file and its image."""

    project_dir = tmp_path

    data_dir = (
        project_dir / "data" / "processed" / "POPE"
    )
    image_dir = (
        project_dir / "data" / "raw" / "POPE" / "images"
    )

    data_dir.mkdir(parents=True)
    image_dir.mkdir(parents=True)

    image_path = image_dir / "test_image.jpg"
    Image.new("RGB", (64, 64), "white").save(image_path)

    record = {
        "item_id": "random_test_001",
        "question": "Is there a dog in the image?",
        "answer": "yes",
        "image_path": "data/raw/POPE/images/test_image.jpg",
        "category": "random",
    }

    jsonl_path = data_dir / "random.jsonl"

    with jsonl_path.open("w", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")

    dataset = POPEDataset("random", project_dir)

    assert len(dataset) == 1

    example = dataset[0]

    assert example["item_id"] == "random_test_001"
    assert example["question"] == "Is there a dog in the image?"
    assert example["answer"] == "yes"
    assert example["image"].size == (64, 64)
    assert example["image"].mode == "RGB"


def test_invalid_category_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        POPEDataset("invalid", tmp_path)
