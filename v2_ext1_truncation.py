import os
import torch
from torchvision import utils

from models import StyleInspiredGenerator


@torch.no_grad()
def compute_w_avg(gen, z_dim, device, n_samples=5000):
    gen.eval()
    ws = []
    batch_size = 500
    for _ in range(n_samples // batch_size):
        z = torch.randn(batch_size, z_dim, device=device)
        w = gen.mapping(z)
        ws.append(w)
    w_all = torch.cat(ws, dim=0)
    return w_all.mean(dim=0, keepdim=True)


@torch.no_grad()
def generate_with_truncation(gen, z, w_avg, psi=0.7):
    gen.eval()
    w = gen.mapping(z)
    w_trunc = w_avg + psi * (w - w_avg)
    return gen.forward_from_w(w_trunc)


def run_extension_1_v2():
    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = os.path.join("outputs", "v2_checkpoints", "v2_epoch_040.pt")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Nu am gasit checkpoint-ul v2: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device)
    z_dim = checkpoint.get("z_dim", 128)
    w_dim = checkpoint.get("w_dim", 128)

    gen = StyleInspiredGenerator(z_dim=z_dim, w_dim=w_dim).to(device)
    state_dict = checkpoint.get("gen_ema_state_dict", checkpoint["gen_state_dict"])
    gen.load_state_dict(state_dict)
    gen.eval()

    print(f"Model v2 (EMA) incarcat din: {ckpt_path}")
    print("Calculare centru de masa al spatiului latent (w_avg)...")
    w_avg = compute_w_avg(gen, z_dim, device, n_samples=5000)

    out_dir = os.path.join("outputs", "v2_samples")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Demonstratie curata v2 (psi = 1.0, fara trunchiere)
    z_demo = torch.randn(36, z_dim, device=device)
    v2_imgs = generate_with_truncation(gen, z_demo, w_avg, psi=1.0)
    grid_v2 = utils.make_grid(v2_imgs, nrow=6, normalize=True, value_range=(-1, 1))
    utils.save_image(grid_v2, os.path.join(out_dir, "v2_inference_psi10.png"))

    # 2. Comparatie Extensia 1: aceleasi 8 personaje pentru diferite valori psi
    psi_values = [1.0, 0.75, 0.5, 0.25]
    z_fixed = torch.randn(8, z_dim, device=device)
    rows = []

    for psi in psi_values:
        imgs = generate_with_truncation(gen, z_fixed, w_avg, psi=psi)
        rows.append(imgs)

    all_imgs = torch.cat(rows, dim=0)  # 4 randuri x 8 coloane
    grid_comp = utils.make_grid(all_imgs, nrow=8, normalize=True, value_range=(-1, 1))
    comp_path = os.path.join(out_dir, "v2_ext1_truncation_comparison.png")
    utils.save_image(grid_comp, comp_path)

    # 3. Generare grila optimizata cu psi = 0.7
    best_imgs = generate_with_truncation(gen, z_demo, w_avg, psi=0.7)
    grid_best = utils.make_grid(best_imgs, nrow=6, normalize=True, value_range=(-1, 1))
    best_path = os.path.join(out_dir, "v2_ext1_truncated_psi07.png")
    utils.save_image(grid_best, best_path)

    print("Gata! Fisiere salvate in outputs\\v2_samples:")
    print(" - v2_inference_psi10.png (fara trunchiere)")
    print(" - v2_ext1_truncation_comparison.png (randurile: psi = 1.0, 0.75, 0.5, 0.25)")
    print(" - v2_ext1_truncated_psi07.png (36 personaje cu psi = 0.7)")


if __name__ == "__main__":
    run_extension_1_v2()