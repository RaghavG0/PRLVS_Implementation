"""
Train PRLVS

Example:

python train.py \
    --dataset summe \
    --h5_path data/eccv16_dataset_summe_google_pool5.h5 \
    --wandb
"""

import argparse
import os
import random
import numpy as np
import torch

from src.dataset import VideoDataset
from src.trainer import PRLVSTrainer
from src.evaluate import evaluate_fscore

try:
    import wandb
except ImportError:
    wandb = None


def parse_args():
    parser = argparse.ArgumentParser("PRLVS Training")

    parser.add_argument(
        "--dataset",
        type=str,
        default="summe",
        choices=["summe", "tvsum"],
    )

    parser.add_argument(
        "--h5_path",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--fold",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--K",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--wd",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
    )

    parser.add_argument(
        "--T",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--E_c",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--feat_dim",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--save_dir",
        type=str,
        default="checkpoints",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--wandb",
        action="store_true",
    )

    parser.add_argument(
        "--wandb_project",
        type=str,
        default="prlvs",
    )

    parser.add_argument(
        "--wandb_name",
        type=str,
        default=None,
    )

    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()

    set_seed(args.seed)

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # datasets
    train_dataset = VideoDataset(
        args.h5_path,
        split="train",
        fold=args.fold,
        seed=args.seed,
    )

    test_dataset = VideoDataset(
        args.h5_path,
        split="test",
        fold=args.fold,
        seed=args.seed,
    )

    print(
        f"Train videos: {len(train_dataset)} | "
        f"Test videos: {len(test_dataset)}"
    )
    print(f"Device: {device}")

    # trainer
    trainer = PRLVSTrainer(
        feat_dim=args.feat_dim,
        hidden_dim=args.hidden_dim,
        K=args.K,
        lr=args.lr,
        weight_decay=args.wd,
        gamma=args.gamma,
        T=args.T,
        Ec=args.E_c,
        device=device,
    )

    # wandb
    use_wandb = args.wandb and wandb is not None

    if args.wandb and wandb is None:
        print("wandb not installed -> skipping")

    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name,
            config=vars(args),
        )

    os.makedirs(args.save_dir, exist_ok=True)

    best_fscore = -1.0

    for epoch in range(args.epochs):

        train_info = trainer.train_epoch(
            train_dataset,
            epoch,
        )

        log_dict = {
            "epoch": epoch,
            "train/avg_loss": train_info["avg_loss"],
            "train/avg_r_v": train_info["avg_r_v"],
            "train/mode": 0 if train_info["mode"] == "horizontal" else 1,
        }

        if use_wandb:
            wandb.log(log_dict)

        # evaluate every 10 epochs
        if (epoch + 1) % 10 == 0:
            fscore = evaluate_fscore(
                trainer,
                test_dataset,
                args.K,
            )

            print(
                f"[Epoch {epoch+1:03d}] "
                f"loss={train_info['avg_loss']:.4f} | "
                f"rv={train_info['avg_r_v']:.4f} | "
                f"mode={train_info['mode']} | "
                f"F-score={fscore:.2f}%"
            )

            if use_wandb:
                wandb.log(
                    {
                        "test/mean_fscore": fscore,
                    }
                )

            # save best
            if fscore > best_fscore:
                best_fscore = fscore

                ckpt = {
                    "epoch": epoch,
                    "h_policy": trainer.h_policy.state_dict(),
                    "v_policy": trainer.v_policy.state_dict(),
                    "optimizer": trainer.optimizer.state_dict(),
                    "best_fscore": best_fscore,
                }

                save_path = os.path.join(
                    args.save_dir,
                    f"{args.dataset}_fold{args.fold}_best.pt",
                )

                torch.save(ckpt, save_path)

                print(
                    f"Saved best checkpoint -> {save_path}"
                )

    print(
        f"\nTraining complete | "
        f"Best F-score = {best_fscore:.2f}%"
    )

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()