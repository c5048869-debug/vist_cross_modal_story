import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.model import build_model
from src.utils import (
    VISTStoryDataset,
    Vocabulary,
    append_metrics_csv,
    build_image_index,
    build_stories,
    ensure_vist_data,
    get_device,
    load_config,
    load_vist_json,
    prefetch_story_images,
    save_json,
    set_seed,
    simple_bleu,
    story_texts,
    token_accuracy,
)


def prepare_data(cfg: dict):
    paths = ensure_vist_data(cfg)

    sis_train = load_vist_json(paths["sis_train"])
    sis_val = load_vist_json(paths["sis_val"])
    sis_test = load_vist_json(paths["sis_test"])

    image_index = build_image_index(sis_train, sis_val, sis_test)
    input_steps = cfg["data"]["input_steps"]

    train_stories = build_stories(sis_train, input_steps, cfg["data"]["max_train_stories"])
    val_stories = build_stories(sis_val, input_steps, cfg["data"]["max_val_stories"])
    test_stories = build_stories(sis_test, input_steps, cfg["data"]["max_test_stories"])

    vocab = Vocabulary.build(
        story_texts(train_stories),
        min_freq=cfg["data"]["min_freq"],
    )

    if cfg["data"].get("prefetch_images", False):
        for split_name, stories in [("train", train_stories), ("val", val_stories)]:
            print(f"Prefetching {split_name} images...")
            prefetch_story_images(
                stories,
                image_index,
                cfg["data"]["image_dir"],
                input_steps=input_steps,
                timeout=cfg["data"]["image_timeout"],
                include_target=False,
            )

    datasets = {
        "train": VISTStoryDataset(
            train_stories,
            image_index,
            vocab,
            cfg["data"]["image_dir"],
            input_steps=input_steps,
            max_len=cfg["data"]["max_len"],
            image_size=cfg["data"]["image_size"],
            download_images=cfg["data"]["download_images"],
            image_timeout=cfg["data"]["image_timeout"],
        ),
        "val": VISTStoryDataset(
            val_stories,
            image_index,
            vocab,
            cfg["data"]["image_dir"],
            input_steps=input_steps,
            max_len=cfg["data"]["max_len"],
            image_size=cfg["data"]["image_size"],
            download_images=cfg["data"]["download_images"],
            image_timeout=cfg["data"]["image_timeout"],
        ),
        "test": VISTStoryDataset(
            test_stories,
            image_index,
            vocab,
            cfg["data"]["image_dir"],
            input_steps=input_steps,
            max_len=cfg["data"]["max_len"],
            image_size=cfg["data"]["image_size"],
            download_images=cfg["data"]["download_images"],
            image_timeout=cfg["data"]["image_timeout"],
        ),
    }

    return datasets, vocab


def make_loaders(cfg: dict, datasets: dict) -> dict:
    batch_size = cfg["train"]["batch_size"]
    num_workers = cfg["data"].get("num_workers", 0)
    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }


def move_batch(batch: dict, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        batch["images"].to(device, non_blocking=True),
        batch["input_ids"].to(device, non_blocking=True),
        batch["target_ids"].to(device, non_blocking=True),
    )


def train_one_epoch(model, loader, optimizer, criterion, cfg, vocab, device) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    steps = 0

    progress = tqdm(loader, desc="train", leave=False)
    for batch in progress:
        images, input_ids, target_ids = move_batch(batch, device)
        targets = target_ids[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        logits = model(images, input_ids, target_ids)
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["clip_grad_norm"])
        optimizer.step()

        acc = token_accuracy(logits.detach(), targets, vocab.pad_id)
        total_loss += float(loss.detach())
        total_acc += acc
        steps += 1
        progress.set_postfix(loss=total_loss / steps, acc=total_acc / steps)

    return {
        "loss": total_loss / max(steps, 1),
        "token_acc": total_acc / max(steps, 1),
    }


@torch.no_grad()
def evaluate(model, loader, criterion, cfg, vocab, device, split: str = "val") -> Tuple[Dict[str, float], list]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_bleu = 0.0
    steps = 0
    n_predictions = 0
    samples = []

    for batch in tqdm(loader, desc=split, leave=False):
        images, input_ids, target_ids = move_batch(batch, device)
        targets = target_ids[:, 1:]
        logits = model(images, input_ids, target_ids)
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        acc = token_accuracy(logits, targets, vocab.pad_id)

        generated = model.generate(images, input_ids, max_len=cfg["generation"]["max_decode_len"])
        for pred_ids, ref_text, story_id in zip(generated.cpu(), batch["target_text"], batch["story_id"]):
            pred_text = vocab.decode(pred_ids.tolist())
            bleu = simple_bleu(pred_text, ref_text)
            total_bleu += bleu
            n_predictions += 1
            if len(samples) < 10:
                samples.append(
                    {
                        "story_id": story_id,
                        "prediction": pred_text,
                        "reference": ref_text,
                        "bleu2": bleu,
                    }
                )

        total_loss += float(loss)
        total_acc += acc
        steps += 1

    metrics = {
        "loss": total_loss / max(steps, 1),
        "token_acc": total_acc / max(steps, 1),
        "bleu2": total_bleu / max(n_predictions, 1),
    }
    return metrics, samples


def write_samples(samples: list, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, sample in enumerate(samples, start=1):
            f.write(f"Sample {i} | story_id={sample['story_id']} | BLEU-2={sample['bleu2']:.4f}\n")
            f.write(f"Prediction: {sample['prediction']}\n")
            f.write(f"Reference:  {sample['reference']}\n\n")


def run_experiment(config_path: str) -> Dict[str, float]:
    cfg = load_config(config_path)
    set_seed(cfg["experiment"]["seed"])

    output_dir = cfg["experiment"]["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    save_json(cfg, os.path.join(output_dir, "used_config.json"))

    device = get_device(cfg["experiment"].get("device", "auto"))
    print(f"Using device: {device}")

    datasets, vocab = prepare_data(cfg)
    loaders = make_loaders(cfg, datasets)
    save_json(vocab.to_dict(), os.path.join(output_dir, "vocab.json"))

    print(
        f"Stories: train={len(datasets['train'])}, val={len(datasets['val'])}, "
        f"test={len(datasets['test'])}; vocab={len(vocab)}"
    )

    model = build_model(cfg, len(vocab), vocab.pad_id, vocab.bos_id, vocab.eos_id).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {cfg['model']['variant']} | total params={total_params:,} | trainable={trainable_params:,}")

    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    best_val_loss = float("inf")
    best_metrics = {}
    metrics_path = os.path.join(output_dir, "metrics.csv")

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        train_metrics = train_one_epoch(model, loaders["train"], optimizer, criterion, cfg, vocab, device)
        val_metrics, val_samples = evaluate(model, loaders["val"], criterion, cfg, vocab, device, split="val")

        gate_mean = None
        if getattr(model, "last_info", None) and "gate_mean" in model.last_info:
            gate_mean = float(model.last_info["gate_mean"])

        row = {
            "epoch": epoch,
            "model": cfg["model"]["variant"],
            "train_loss": train_metrics["loss"],
            "train_token_acc": train_metrics["token_acc"],
            "val_loss": val_metrics["loss"],
            "val_token_acc": val_metrics["token_acc"],
            "val_bleu2": val_metrics["bleu2"],
            "gate_mean": gate_mean if gate_mean is not None else "",
        }
        append_metrics_csv(metrics_path, row)

        print(
            f"Epoch {epoch}/{cfg['train']['epochs']} | "
            f"train_loss={row['train_loss']:.4f} | train_acc={row['train_token_acc']:.3f} | "
            f"val_loss={row['val_loss']:.4f} | val_acc={row['val_token_acc']:.3f} | "
            f"val_bleu2={row['val_bleu2']:.3f} | gate_mean={row['gate_mean']}"
        )

        if cfg["train"].get("save_every_epoch", True):
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "vocab": vocab.to_dict(),
                    "config": cfg,
                },
                os.path.join(output_dir, f"checkpoint_epoch_{epoch}.pt"),
            )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_metrics = row
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "vocab": vocab.to_dict(),
                    "config": cfg,
                },
                os.path.join(output_dir, "best_model.pt"),
            )
            write_samples(val_samples, os.path.join(output_dir, "sample_predictions.txt"))

    test_metrics, test_samples = evaluate(model, loaders["test"], criterion, cfg, vocab, device, split="test")
    write_samples(test_samples, os.path.join(output_dir, "test_sample_predictions.txt"))
    save_json({"best_val": best_metrics, "test": test_metrics}, os.path.join(output_dir, "final_metrics.json"))

    print("Final test metrics:", test_metrics)
    print(f"Results saved in: {output_dir}")
    return test_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file.")
    args = parser.parse_args()
    run_experiment(args.config)


if __name__ == "__main__":
    main()
