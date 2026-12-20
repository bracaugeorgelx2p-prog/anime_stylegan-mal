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
from torchvision import transforms, utils, models

from models import StyleInspiredGenerator, Discriminator


class AnimeFaceDataset(Dataset):
    def __init__(self, root_dir, image_size=64):
        self.files = []
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            self.files.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))
        if len(self.files) == 0:
            raise RuntimeError(f"Nu s-au gasit imagini in: {root_dir}")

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


class VGGPerceptualLoss(nn.Module):
    """Calculeaza distanta perceptuala pe hartile de trasaturi VGG16 (relu1_2, relu2_2, relu3_3)."""
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        self.slice1 = nn.Sequential(*list(vgg[:4])).eval()
        self.slice2 = nn.Sequential(*list(vgg[4:9])).eval()
        self.slice3 = nn.Sequential(*list(vgg[9:16])).eval()

        for p in self.parameters():
            p.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _normalize_imagenet(self, x):
        # Din [-1, 1] in [0, 1], apoi normalizare ImageNet
        x = (x + 1.0) * 0.5
        return (x - self.mean) / self.std

    def forward(self, fake_imgs, real_imgs):
        x = self._normalize_imagenet(fake_imgs)
        y = self._normalize_imagenet(real_imgs)

        f1_x, f1_y = self.slice1(x), self.slice1(y)
        f2_x, f2_y = self.slice2(f1_x), self.slice2(f1_y)
        f3_x, f3_y = self.slice3(f2_x), self.slice3(f2_y)

        loss = (
            F.l1_loss(f1_x, f1_y)
            + F.l1_loss(f2_x, f2_y)
            + F.l1_loss(f3_x, f3_y)
        )
        return loss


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


def run_extension_2():
    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_ckpt_path = os.path.join("outputs", "v2_checkpoints", "v2_epoch_060.pt")
    if not os.path.exists(base_ckpt_path):
        raise FileNotFoundError(f"Nu am gasit checkpoint-ul: {base_ckpt_path}")

    data_dir = os.path.join("data", "anime_faces")
    samples_dir = os.path.join("outputs", "v2_ext2_samples")
    ckpt_dir = os.path.join("outputs", "v2_ext2_checkpoints")
    os.makedirs(samples_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    print(f"Incarcare v2_epoch_060.pt si initializare VGG16 Perceptual Loss pe {device}...")
    ckpt = torch.load(base_ckpt_path, map_location=device)
    z_dim = ckpt.get("z_dim", 128)
    w_dim = ckpt.get("w_dim", 128)

    gen = StyleInspiredGenerator(z_dim=z_dim, w_dim=w_dim).to(device)
    gen.load_state_dict(ckpt["gen_state_dict"])

    gen_ema = StyleInspiredGenerator(z_dim=z_dim, w_dim=w_dim).to(device)
    gen_ema.load_state_dict(ckpt.get("gen_ema_state_dict", ckpt["gen_state_dict"]))
    gen_ema.eval()

    disc = Discriminator().to(device)
    disc.load_state_dict(ckpt["disc_state_dict"])

    # Pastram o copie inghetata a modelului v2 (epoca 60) pentru comparatie vizuala directa
    gen_before = copy.deepcopy(gen_ema).eval()

    perceptual_crit = VGGPerceptualLoss().to(device)

    dataset = AnimeFaceDataset(data_dir, image_size=64)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

    opt_g = torch.optim.Adam(gen.parameters(), lr=1e-4, betas=(0.0, 0.99))
    opt_d = torch.optim.Adam(disc.parameters(), lr=1e-4, betas=(0.0, 0.99))

    epochs = 20
    lambda_perc = 0.25  # pondere moderata ca sa nu blocheze diversitatea GAN-ului
    r1_gamma = 5.0
    fixed_z = torch.randn(16, z_dim, device=device)
    history = {"g_adv": [], "g_perc": [], "d_loss": []}
    step = 0

    for epoch in range(1, epochs + 1):
        gen.train()
        disc.train()
        run_adv, run_perc, run_d = 0.0, 0.0, 0.0

        pbar = tqdm(dataloader, desc=f"Ext2 Fine-tune {epoch}/{epochs}")
        for real_imgs in pbar:
            step += 1
            real_imgs = real_imgs.to(device, non_blocking=True)
            bs = real_imgs.size(0)

            # 1. Discriminator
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

            # 2. Generator (Hinge Adversarial + Perceptual Feature Matching)
            opt_g.zero_grad()
            z = torch.randn(bs, z_dim, device=device)
            gen_imgs = gen(z)
            preds = disc(gen_imgs)
            loss_adv = -preds.mean()

            # Comparatie perceptuala la nivel de batch (statistici de trasaturi) + esantioane reale
            loss_perc = perceptual_crit(gen_imgs, real_imgs)
            loss_g = loss_adv + lambda_perc * loss_perc
            loss_g.backward()
            opt_g.step()

            update_ema(gen_ema, gen, decay=0.999)

            run_adv += loss_adv.item()
            run_perc += loss_perc.item()
            run_d += loss_d.item()
            pbar.set_postfix(Adv=f"{loss_adv.item():.3f}", Perc=f"{loss_perc.item():.3f}")

        history["g_adv"].append(run_adv / len(dataloader))
        history["g_perc"].append(run_perc / len(dataloader))
        history["d_loss"].append(run_d / len(dataloader))
        print(f"[Ext2 Epoca {epoch}/{epochs}] Adv: {history['g_adv'][-1]:.4f} | Perc: {history['g_perc'][-1]:.4f} | D: {history['d_loss'][-1]:.4f}")

        if epoch % 2 == 0 or epoch == epochs:
            gen_ema.eval()
            with torch.no_grad():
                imgs_after = gen_ema(fixed_z)
                grid_after = utils.make_grid(imgs_after, nrow=4, normalize=True, value_range=(-1, 1))
                utils.save_image(grid_after, os.path.join(samples_dir, f"ext2_perc_epoch_{epoch:02d}.png"))

    # Comparatie finala: sus/stanga = v2 inainte, jos/dreapta = v2 + Perceptual Loss
    gen_ema.eval()
    with torch.no_grad():
        before_imgs = gen_before(fixed_z[:8])
        after_imgs = gen_ema(fixed_z[:8])
        comp = torch.cat([before_imgs, after_imgs], dim=0)
        grid_comp = utils.make_grid(comp, nrow=8, normalize=True, value_range=(-1, 1))
        utils.save_image(grid_comp, os.path.join(samples_dir, "ext2_before_vs_after_perceptual.png"))

    torch.save({
        "epoch": 60 + epochs,
        "z_dim": z_dim,
        "w_dim": w_dim,
        "gen_state_dict": gen.state_dict(),
        "gen_ema_state_dict": gen_ema.state_dict(),
        "disc_state_dict": disc.state_dict(),
        "ext2_history": history
    }, os.path.join(ckpt_dir, "v2_ext2_perceptual_final.pt"))

    plt.figure(figsize=(8, 4))
    plt.plot(history["g_adv"], label="Adversarial Loss")
    plt.plot(history["g_perc"], label="VGG16 Perceptual Loss")
    plt.plot(history["d_loss"], label="Discriminator Loss")
    plt.xlabel("Epoca Fine-tuning")
    plt.ylabel("Loss")
    plt.title("Extensia 2: Evolutia pierderilor cu VGG16 Perceptual Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(samples_dir, "ext2_loss_curve.png"), dpi=150)
    plt.close()

    print("Extensia 2 finalizata! Fisiere salvate in outputs\\v2_ext2_samples\\")


if __name__ == "__main__":
    run_extension_2()