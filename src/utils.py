import csv
import json
import os
import random
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import requests
import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm.auto import tqdm


PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(obj, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device_name: str = "auto") -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def resolve_archive_path(tar_path: str) -> str:
    candidates = [Path(tar_path)]
    if str(tar_path).endswith(".tar.gz"):
        candidates.append(Path(str(tar_path).replace(".tar.gz", ".tar")))
    elif str(tar_path).endswith(".tar"):
        candidates.append(Path(str(tar_path) + ".gz"))

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(tar_path)


def safe_extract_jsons(tar_path: str, extract_dir: str) -> None:
    tar_path = resolve_archive_path(str(tar_path))
    extract_dir_path = Path(extract_dir).resolve()
    if not os.path.exists(tar_path):
        raise FileNotFoundError(
            f"Missing archive: {tar_path}\n"
            "Copy the VIST archive into data/raw/ or update config.yaml."
        )

    with tarfile.open(tar_path, "r:*") as tar:
        for member in tar.getmembers():
            if not member.name.endswith(".json"):
                continue
            destination = (extract_dir_path / member.name).resolve()
            if not str(destination).startswith(str(extract_dir_path)):
                raise RuntimeError(f"Refusing unsafe tar member path: {member.name}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            with open(destination, "wb") as out:
                out.write(extracted.read())


def ensure_vist_data(cfg: dict) -> Dict[str, str]:
    data_cfg = cfg["data"]
    extract_dir = data_cfg["extract_dir"]
    Path(extract_dir).mkdir(parents=True, exist_ok=True)

    safe_extract_jsons(data_cfg["sis_tar"], extract_dir)
    if os.path.exists(data_cfg.get("dii_tar", "")):
        safe_extract_jsons(data_cfg["dii_tar"], extract_dir)

    paths = {
        "sis_train": os.path.join(extract_dir, "sis", "train.story-in-sequence.json"),
        "sis_val": os.path.join(extract_dir, "sis", "val.story-in-sequence.json"),
        "sis_test": os.path.join(extract_dir, "sis", "test.story-in-sequence.json"),
        "dii_train": os.path.join(extract_dir, "dii", "train.description-in-isolation.json"),
        "dii_val": os.path.join(extract_dir, "dii", "val.description-in-isolation.json"),
        "dii_test": os.path.join(extract_dir, "dii", "test.description-in-isolation.json"),
    }
    missing = [p for p in paths.values() if ("dii" not in p and not os.path.exists(p))]
    if missing:
        raise FileNotFoundError(f"Expected extracted files were not found: {missing}")
    return paths


def load_vist_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def flatten_annotations(raw_annotations: Sequence) -> List[dict]:
    flat = []
    for item in raw_annotations:
        if isinstance(item, list):
            flat.extend(x for x in item if isinstance(x, dict))
        elif isinstance(item, dict):
            flat.append(item)
    return flat


def build_image_index(*json_blobs: dict) -> Dict[str, dict]:
    image_index = {}
    for blob in json_blobs:
        if not blob:
            continue
        for image in blob.get("images", []):
            image_id = str(image.get("id", ""))
            if image_id:
                image_index[image_id] = image
    return image_index


def build_stories(sis_blob: dict, input_steps: int = 4, max_stories: Optional[int] = None) -> List[dict]:
    grouped = defaultdict(list)
    for ann in flatten_annotations(sis_blob.get("annotations", [])):
        story_id = str(ann.get("story_id", ""))
        if not story_id:
            continue
        grouped[story_id].append(ann)

    stories = []
    needed = input_steps + 1
    for story_id, items in grouped.items():
        items = sorted(items, key=lambda x: int(x.get("worker_arranged_photo_order", 0)))
        if len(items) < needed:
            continue

        clean_items = []
        for item in items[:needed]:
            photo_id = str(item.get("photo_flickr_id", ""))
            text = str(item.get("text") or item.get("original_text") or "").strip()
            if not photo_id or not text:
                break
            clean_items.append({"photo_id": photo_id, "text": text})

        if len(clean_items) == needed:
            stories.append(
                {
                    "story_id": story_id,
                    "album_id": str(items[0].get("album_id", "")),
                    "items": clean_items,
                }
            )

    stories = sorted(stories, key=lambda x: x["story_id"])
    if max_stories is not None:
        stories = stories[: int(max_stories)]
    return stories


TOKEN_RE = re.compile(r"[a-z0-9]+|[.,!?;']")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


class Vocabulary:
    def __init__(self, token_to_id: Optional[Dict[str, int]] = None):
        self.token_to_id = token_to_id or {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        self.id_to_token = {i: tok for tok, i in self.token_to_id.items()}

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 2, max_size: Optional[int] = None):
        counter = Counter()
        for text in texts:
            counter.update(tokenize(text))

        vocab = cls()
        candidates = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
        for token, freq in candidates:
            if freq < min_freq:
                continue
            if token in vocab.token_to_id:
                continue
            if max_size is not None and len(vocab.token_to_id) >= max_size:
                break
            idx = len(vocab.token_to_id)
            vocab.token_to_id[token] = idx
            vocab.id_to_token[idx] = token
        return vocab

    def __len__(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK]

    def encode(self, text: str, max_len: int) -> torch.Tensor:
        ids = [self.bos_id]
        ids += [self.token_to_id.get(tok, self.unk_id) for tok in tokenize(text)]
        ids.append(self.eos_id)
        ids = ids[:max_len]
        if len(ids) < max_len:
            ids += [self.pad_id] * (max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        words = []
        for idx in ids:
            token = self.id_to_token.get(int(idx), UNK)
            if token == EOS:
                break
            if skip_special and token in SPECIAL_TOKENS:
                continue
            words.append(token)
        text = " ".join(words)
        text = re.sub(r"\s+([.,!?;'])", r"\1", text)
        return text.strip()

    def to_dict(self) -> dict:
        return {"token_to_id": self.token_to_id}

    @classmethod
    def from_dict(cls, obj: dict):
        return cls(token_to_id={str(k): int(v) for k, v in obj["token_to_id"].items()})


def story_texts(stories: Sequence[dict]) -> List[str]:
    return [item["text"] for story in stories for item in story["items"]]


def make_image_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def image_cache_path(image_dir: str, photo_id: str) -> Path:
    return Path(image_dir) / f"{photo_id}.jpg"


def choose_image_url(meta: Optional[dict]) -> Optional[str]:
    if not meta:
        return None
    for key in ("url_o", "url_l", "url_c", "url_m", "url_z", "url_n"):
        url = meta.get(key)
        if url:
            return url
    return None


def download_image(url: str, dst: Path, timeout: int = 12) -> bool:
    try:
        response = requests.get(url, timeout=timeout, stream=True)
        response.raise_for_status()
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        return True
    except Exception:
        return False


def load_story_image(
    photo_id: str,
    image_index: Dict[str, dict],
    image_dir: str,
    download_images: bool,
    timeout: int,
    image_size: int,
) -> Image.Image:
    dst = image_cache_path(image_dir, photo_id)
    if not dst.exists() and download_images:
        url = choose_image_url(image_index.get(str(photo_id)))
        if url:
            download_image(url, dst, timeout=timeout)

    try:
        return Image.open(dst).convert("RGB")
    except Exception:
        # This keeps training runnable if a Flickr URL is unavailable.
        return Image.new("RGB", (image_size, image_size), color=(128, 128, 128))


class VISTStoryDataset(Dataset):
    def __init__(
        self,
        stories: Sequence[dict],
        image_index: Dict[str, dict],
        vocab: Vocabulary,
        image_dir: str,
        input_steps: int = 4,
        max_len: int = 32,
        image_size: int = 224,
        download_images: bool = True,
        image_timeout: int = 12,
    ):
        self.stories = list(stories)
        self.image_index = image_index
        self.vocab = vocab
        self.image_dir = image_dir
        self.input_steps = input_steps
        self.max_len = max_len
        self.image_size = image_size
        self.download_images = download_images
        self.image_timeout = image_timeout
        self.transform = make_image_transform(image_size)

    def __len__(self) -> int:
        return len(self.stories)

    def __getitem__(self, idx: int) -> dict:
        story = self.stories[idx]
        input_items = story["items"][: self.input_steps]
        target_item = story["items"][self.input_steps]

        images = []
        input_ids = []
        for item in input_items:
            pil_image = load_story_image(
                item["photo_id"],
                self.image_index,
                self.image_dir,
                self.download_images,
                self.image_timeout,
                self.image_size,
            )
            images.append(self.transform(pil_image))
            input_ids.append(self.vocab.encode(item["text"], self.max_len))

        return {
            "images": torch.stack(images, dim=0),
            "input_ids": torch.stack(input_ids, dim=0),
            "target_ids": self.vocab.encode(target_item["text"], self.max_len),
            "story_id": story["story_id"],
            "target_text": target_item["text"],
        }


def prefetch_story_images(
    stories: Sequence[dict],
    image_index: Dict[str, dict],
    image_dir: str,
    input_steps: int,
    timeout: int,
    include_target: bool = False,
) -> None:
    n = input_steps + 1 if include_target else input_steps
    photo_ids = []
    for story in stories:
        photo_ids.extend(item["photo_id"] for item in story["items"][:n])

    for photo_id in tqdm(sorted(set(photo_ids)), desc="Caching images"):
        dst = image_cache_path(image_dir, photo_id)
        if dst.exists():
            continue
        url = choose_image_url(image_index.get(str(photo_id)))
        if url:
            download_image(url, dst, timeout=timeout)


def token_accuracy(logits: torch.Tensor, targets: torch.Tensor, pad_id: int) -> float:
    preds = logits.argmax(dim=-1)
    mask = targets.ne(pad_id)
    correct = ((preds == targets) & mask).sum().item()
    total = mask.sum().item()
    return correct / max(total, 1)


def simple_bleu(prediction: str, reference: str, max_n: int = 2) -> float:
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams = Counter(tuple(pred_tokens[i : i + n]) for i in range(len(pred_tokens) - n + 1))
        ref_ngrams = Counter(tuple(ref_tokens[i : i + n]) for i in range(len(ref_tokens) - n + 1))
        if not pred_ngrams:
            precisions.append(0.0)
            continue
        overlap = sum(min(count, ref_ngrams[ng]) for ng, count in pred_ngrams.items())
        precisions.append((overlap + 1.0) / (sum(pred_ngrams.values()) + 1.0))

    brevity = min(1.0, np.exp(1.0 - len(ref_tokens) / max(len(pred_tokens), 1)))
    return float(brevity * np.exp(np.mean(np.log(np.maximum(precisions, 1e-8)))))


def append_metrics_csv(path: str, row: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
