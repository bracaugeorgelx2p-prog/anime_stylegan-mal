import os
import copy
import glob
import json
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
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
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        return self.transform(img)


@torch.no_grad()
def update_ema(ema_model, model, decay=0.999):
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for ema_b, b in zip(ema_model.buffers(), model.buffers()):
        ema_b.data.copy_(b.data)


def r1_penalty(real_preds, real_imgs):
    grad_real = torch.autograd.grad(
        outputs=real_preds.sum(), inputs=real_imgs, create_graph=True
    )[0]
    return grad_real.pow(2).reshape(grad_real.size(0), -1).sum(1).mean()


def save_loss_plot(history, save_path):
    plt.figure(figsize=(8, 4))
    plt.plot(history["g_loss"], label="Generator Loss (Hinge)")
    plt.plot(history["d_loss"], label="Discriminator Loss (Hinge + R1)")
    plt.xlabel("Epoca")
    plt.ylabel("Loss")
    plt.title("Evolutia pierderilor - StyleGAN v2 (EMA + Hinge + R1)")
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
    samples_dir = os.path.join("outputs", "v2_samples")
    ckpt_dir = os.path.join("outputs", "v2_checkpoints")
    os.makedirs(samples_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Rulare StyleGAN v2 (EMA + Hinge + R1) pe: {device}")

    image_size = 64
    batch_size = 64
    z_dim = 128
    w_dim = 128
    epochs = 70
    lr_g = 2e-4
    lr_d = 1e-4  # TTUR: discriminator mai temperat ca sa nu sufoce generatorul
    r1_gamma = 5.0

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
    gen_ema = copy.deepcopy(gen).eval()
    disc = Discriminator().to(device)

    opt_g = torch.optim.Adam(gen.parameters(), lr=lr_g, betas=(0.0, 0.99))
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr_d, betas=(0.0, 0.99))

    fixed_z = torch.randn(36, z_dim, device=device)
    history = {"g_loss": [], "d_loss": []}
    step = 0

    for epoch in range(1, epochs + 1):
        gen.train()
        disc.train()
        running_g, running_d = 0.0, 0.0

        pbar = tqdm(dataloader, desc=f"Epoca {epoch}/{epochs}")
        for real_imgs in pbar:
            step += 1
            real_imgs = real_imgs.to(device, non_blocking=True)
            bs = real_imgs.size(0)

            # 1. Antrenare Discriminator (Hinge Loss + R1 periodic)
            opt_d.zero_grad()
            z = torch.randn(bs, z_dim, device=device)
            with torch.no_grad():
                fake_imgs = gen(z)

            do_r1 = (step % 16 == 0)
            if do_r1:
                real_imgs.requires_grad_(True)

            real_preds = disc(real_imgs)
            fake_preds = disc(fake_imgs)

            loss_d = F.relu(1.0 - real_preds).mean() + F.relu(1.0 + fake_preds).mean()

            if do_r1:
                penalty = r1_penalty(real_preds, real_imgs)
                loss_d = loss_d + (r1_gamma * 0.5 * penalty * 16)
                real_imgs.requires_grad_(False)

            loss_d.backward()
            opt_d.step()

            # 2. Antrenare Generator (Hinge Loss)
            opt_g.zero_grad()
            z = torch.randn(bs, z_dim, device=device)
            gen_imgs = gen(z)
            preds = disc(gen_imgs)
            loss_g = -preds.mean()
            loss_g.backward()
            opt_g.step()

            # Actualizare EMA Generator
            update_ema(gen_ema, gen, decay=0.999)

            running_g += loss_g.item()
            running_d += loss_d.item()
            pbar.set_postfix(G=f"{loss_g.item():.3f}", D=f"{loss_d.item():.3f}")

        avg_g = running_g / len(dataloader)
        avg_d = running_d / len(dataloader)
        history["g_loss"].append(avg_g)
        history["d_loss"].append(avg_d)
        print(f"[Epoca {epoch}/{epochs}] G_loss: {avg_g:.4f} | D_loss: {avg_d:.4f}")

        if epoch == 1 or epoch % 2 == 0 or epoch == epochs:
            gen_ema.eval()
            with torch.no_grad():
                sample_imgs = gen_ema(fixed_z)
                grid = utils.make_grid(sample_imgs, nrow=6, normalize=True, value_range=(-1, 1))
                utils.save_image(grid, os.path.join(samples_dir, f"v2_ema_epoch_{epoch:03d}.png"))

        if epoch % 5 == 0 or epoch == epochs:
            torch.save({
                "epoch": epoch,
                "z_dim": z_dim,
                "w_dim": w_dim,
                "gen_state_dict": gen.state_dict(),
                "gen_ema_state_dict": gen_ema.state_dict(),
                "disc_state_dict": disc.state_dict(),
                "history": history
            }, os.path.join(ckpt_dir, f"v2_epoch_{epoch:03d}.pt"))

    with open(os.path.join("outputs", "v2_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    save_loss_plot(history, os.path.join("outputs", "v2_loss_curve.png"))
    print("Antrenare StyleGAN v2 finalizata cu succes!")


if __name__ == "__main__":
    train()