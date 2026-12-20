import os
import glob
import json
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils

from models import StyleInspiredGenerator, Discriminator


class AnimeFaceDataset(Dataset):
    def __init__(self, root_dir, image_size=64):
        self.files = []
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            self.files.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))
        if len(self.files) == 0:
            raise RuntimeError(f"Nu s-au gasit imagini in folderul: {root_dir}")

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        return self.transform(img)


def save_loss_plot(history, save_path):
    plt.figure(figsize=(8, 4))
    plt.plot(history["g_loss"], label="Generator Loss")
    plt.plot(history["d_loss"], label="Discriminator Loss")
    plt.xlabel("Epoca")
    plt.ylabel("Loss")
    plt.title("Evolutia pierderilor - Baseline StyleGAN-inspirat (50 epoci)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def train():
    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    data_dir = os.path.join("data", "anime_faces")
    samples_dir = os.path.join("outputs", "samples")
    ckpt_dir = os.path.join("outputs", "checkpoints")
    os.makedirs(samples_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Rulare pe dispozitivul: {device}")

    image_size = 64
    batch_size = 64
    z_dim = 128
    w_dim = 128
    epochs = 50
    lr_g = 1.5e-4
    lr_d = 1.5e-4

    dataset = AnimeFaceDataset(data_dir, image_size=image_size)
    print(f"Total imagini incarcate: {len(dataset)}")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True
    )

    gen = StyleInspiredGenerator(z_dim=z_dim, w_dim=w_dim).to(device)
    disc = Discriminator().to(device)

    opt_g = torch.optim.Adam(gen.parameters(), lr=lr_g, betas=(0.0, 0.99))
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr_d, betas=(0.0, 0.99))
    criterion = nn.BCEWithLogitsLoss()

    fixed_z = torch.randn(36, z_dim, device=device)
    history = {"g_loss": [], "d_loss": []}

    for epoch in range(1, epochs + 1):
        gen.train()
        disc.train()
        running_g, running_d = 0.0, 0.0

        pbar = tqdm(dataloader, desc=f"Epoca {epoch}/{epochs}")
        for real_imgs in pbar:
            real_imgs = real_imgs.to(device, non_blocking=True)
            bs = real_imgs.size(0)

            # 1. Antrenare Discriminator (cu label smoothing 0.9 pentru stabilitate)
            opt_d.zero_grad()
            z = torch.randn(bs, z_dim, device=device)
            fake_imgs = gen(z).detach()

            real_preds = disc(real_imgs)
            fake_preds = disc(fake_imgs)

            real_targets = torch.full_like(real_preds, 0.9)
            fake_targets = torch.zeros_like(fake_preds)

            loss_d_real = criterion(real_preds, real_targets)
            loss_d_fake = criterion(fake_preds, fake_targets)
            loss_d = 0.5 * (loss_d_real + loss_d_fake)
            loss_d.backward()
            opt_d.step()

            # 2. Antrenare Generator
            opt_g.zero_grad()
            z = torch.randn(bs, z_dim, device=device)
            gen_imgs = gen(z)
            preds = disc(gen_imgs)
            loss_g = criterion(preds, torch.ones_like(preds))
            loss_g.backward()
            opt_g.step()

            running_g += loss_g.item()
            running_d += loss_d.item()
            pbar.set_postfix(G=f"{loss_g.item():.3f}", D=f"{loss_d.item():.3f}")

        avg_g = running_g / len(dataloader)
        avg_d = running_d / len(dataloader)
        history["g_loss"].append(avg_g)
        history["d_loss"].append(avg_d)
        print(f"[Epoca {epoch}/{epochs}] G_loss: {avg_g:.4f} | D_loss: {avg_d:.4f}")

        if epoch == 1 or epoch % 2 == 0 or epoch == epochs:
            gen.eval()
            with torch.no_grad():
                sample_imgs = gen(fixed_z)
                grid = utils.make_grid(sample_imgs, nrow=6, normalize=True, value_range=(-1, 1))
                utils.save_image(grid, os.path.join(samples_dir, f"baseline_epoch_{epoch:03d}.png"))

        if epoch % 5 == 0 or epoch == epochs:
            torch.save({
                "epoch": epoch,
                "z_dim": z_dim,
                "w_dim": w_dim,
                "gen_state_dict": gen.state_dict(),
                "disc_state_dict": disc.state_dict(),
                "opt_g_state_dict": opt_g.state_dict(),
                "opt_d_state_dict": opt_d.state_dict(),
                "history": history
            }, os.path.join(ckpt_dir, f"baseline_epoch_{epoch:03d}.pt"))

    with open(os.path.join("outputs", "baseline_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    save_loss_plot(history, os.path.join("outputs", "baseline_loss_curve.png"))
    print("Antrenare baseline (50 epoci) finalizata cu succes!")


if __name__ == "__main__":
    train()