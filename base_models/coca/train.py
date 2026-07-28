"""Train the CoCa IR-to-SMILES base model without analysis or plotting outputs."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.dataset import MyDataset
from utils.model import CoCa
from utils.tokenizer import Tokenizer
from utils.vit import SimpleViT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the CoCa IR-to-SMILES base model.")
    parser.add_argument("--split-csv", required=True, help="CSV containing train/val/test splits.")
    parser.add_argument("--vocab", required=True, help="Tokenizer vocabulary JSON file.")
    parser.add_argument("--output", required=True, help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=23)
    parser.add_argument("--seed", type=int, default=3247)
    parser.add_argument("--device", default="cuda")
    return parser


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(tokenizer: Tokenizer, device: torch.device) -> CoCa:
    vit = SimpleViT(
        seq_len=2000,
        patch_size=40,
        num_classes=None,
        dim=1024,
        depth=6,
        heads=8,
        mlp_dim=1024,
        channels=1,
        dim_head=64,
    )
    return CoCa(
        dim=512,
        img_encoder=vit,
        image_dim=1024,
        num_tokens=len(tokenizer.vocab),
        unimodal_depth=6,
        multimodal_depth=9,
        dim_head=64,
        heads=8,
        caption_loss_weight=1.0,
        contrastive_loss_weight=0.0,
        pad_id=int(tokenizer.pad_token_id),
    ).to(device)


def mean_loss(model: CoCa, loader: DataLoader, tokenizer: Tokenizer, device: torch.device) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for spectrum, smiles in loader:
            loss, *_ = model(
                tokenizer,
                text=smiles.to(device),
                images=spectrum.to(device),
                return_loss=True,
            )
            losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("inf")


def main() -> None:
    args = build_parser().parse_args()
    seed_everything(args.seed)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer().load_vocab(args.vocab)
    train_set = MyDataset(args.split_csv, "train", tokenizer, args.max_length)
    val_set = MyDataset(args.split_csv, "val", tokenizer, args.max_length)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    model = build_model(tokenizer, device)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(args.epochs):
        model.train()
        losses: list[float] = []
        for spectrum, smiles in tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}"):
            optimizer.zero_grad()
            loss, *_ = model(
                tokenizer,
                text=smiles.to(device),
                images=spectrum.to(device),
                return_loss=True,
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        validation_loss = mean_loss(model, val_loader, tokenizer, device)
        training_loss = float(np.mean(losses)) if losses else float("inf")
        print(f"epoch={epoch + 1} train_loss={training_loss:.6f} val_loss={validation_loss:.6f}")
        if validation_loss <= best_loss:
            best_loss = validation_loss
            torch.save(model.state_dict(), output)

    print(f"Saved best checkpoint to: {output}")


if __name__ == "__main__":
    main()
