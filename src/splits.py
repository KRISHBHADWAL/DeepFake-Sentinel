"""Group face crops by source video and bind validation membership to the weights."""
import hashlib
import json
import re
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Subset

from dataset import DeepfakeDataset
from config import IMAGE_SIZE, MODEL_NAME


def source_id(path):
    stem = Path(path).stem
    match = re.fullmatch(r"(.+)(?:_f\d+_face\d+|_frame_\d+)", stem)
    if not match:
        raise ValueError(f"Unknown crop name {stem}. Use the filenames from extract_faces.py.")
    return match[1]


def inventory(ds):
    names = [Path(p).relative_to(ds.data_dir).as_posix() for p in ds.filepaths]
    groups = [source_id(name) for name in names]
    digest = hashlib.sha256(json.dumps(names).encode()).hexdigest()
    return groups, digest


def partitions(dataset, groups, validation):
    train_idx = [i for i, g in enumerate(groups) if g not in validation]
    val_idx = [i for i, g in enumerate(groups) if g in validation]
    for indices in (train_idx, val_idx):
        if {dataset.labels[i] for i in indices} != {0, 1}:
            raise ValueError("Both splits need real and fake videos. Add more source videos.")
    return train_idx, val_idx


def training_sets(directory, fraction=0.15, seed=42):
    training = DeepfakeDataset(directory, is_train=True, image_size=IMAGE_SIZE)
    clean = DeepfakeDataset(directory, is_train=False, image_size=IMAGE_SIZE)
    if training.filepaths != clean.filepaths:
        raise ValueError("Dataset changed while preparing the split.")
    groups, digest = inventory(clean)
    splitter = GroupShuffleSplit(n_splits=32, test_size=fraction, random_state=seed)
    for _, idx in splitter.split(groups, groups=groups):
        validation = {groups[i] for i in idx}
        try:
            train_idx, val_idx = partitions(clean, groups, validation)
        except ValueError:
            continue
        manifest = dict(validation_sources=sorted(validation), inventory=digest,
                        model=MODEL_NAME, image_size=IMAGE_SIZE, seed=seed)
        return Subset(training, train_idx), Subset(clean, val_idx), manifest
    raise ValueError("Cannot create a grouped split with both classes. Add more videos or adjust VAL_SPLIT.")


def checksum(path):
    with open(path, "rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def save_manifest(weights, manifest):
    path = Path(weights).with_suffix(".split.json")
    path.write_text(json.dumps({**manifest, "weights_sha256": checksum(weights)}, indent=2),
                    encoding="utf-8")


def validation_set(directory, weights):
    path = Path(weights).with_suffix(".split.json")
    if not path.is_file():
        raise ValueError("No matching split manifest. Train a new checkpoint before reporting validation metrics.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest["model"], manifest["image_size"]) != (MODEL_NAME, IMAGE_SIZE):
        raise ValueError("Model configuration differs from the training run.")
    if checksum(weights) != manifest["weights_sha256"]:
        raise ValueError("Checkpoint does not match the saved split.")
    clean = DeepfakeDataset(directory, is_train=False, image_size=IMAGE_SIZE)
    groups, digest = inventory(clean)
    if digest != manifest["inventory"]:
        raise ValueError("Crop filenames changed since training. Restore the original dataset.")
    _, idx = partitions(clean, groups, set(manifest["validation_sources"]))
    return Subset(clean, idx)
