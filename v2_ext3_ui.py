import os
import torch
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import utils
import gradio as gr

from models import StyleInspiredGenerator


CKPT_CANDIDATES = {
    "v2 (Epoca 60 - EMA)": os.path.join("outputs", "v2_checkpoints", "v2_epoch_060.pt"),
    "v2 + Ext2 Perceptual (EMA)": os.path.join("outputs", "v2_ext2_checkpoints", "v2_ext2_perceptual_final.pt"),
}


class LatentExplorer:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models_cache = {}
        self.w_avg_cache = {}

    def load_model_and_w_avg(self, label):
        if label in self.models_cache:
            return self.models_cache[label], self.w_avg_cache[label]

        ckpt_path = CKPT_CANDIDATES[label]
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Nu am gasit checkpoint-ul: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=self.device)
        z_dim = ckpt.get("z_dim", 128)
        w_dim = ckpt.get("w_dim", 128)

        gen = StyleInspiredGenerator(z_dim=z_dim, w_dim=w_dim).to(self.device)
        state_dict = ckpt.get("gen_ema_state_dict", ckpt["gen_state_dict"])
        gen.load_state_dict(state_dict)
        gen.eval()

        with torch.no_grad():
            ws = []
            for _ in range(10):
                z = torch.randn(500, z_dim, device=self.device)
                ws.append(gen.mapping(z))
            w_avg = torch.cat(ws, dim=0).mean(dim=0, keepdim=True)

        self.models_cache[label] = gen
        self.w_avg_cache[label] = w_avg
        return gen, w_avg

    @staticmethod
    def beautify_pil(img, enabled=True, display_size=256):
        # Upsample curat de la 64x64 la display_size
        out = img.resize((display_size, display_size), Image.Resampling.BICUBIC)
        if enabled:
            out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=65, threshold=3))
            out = ImageEnhance.Contrast(out).enhance(1.08)
            out = ImageEnhance.Color(out).enhance(1.06)
        return out

    @staticmethod
    def tensor_to_pil(tensor_img):
        # tensor_img: [3, H, W] in [-1, 1]
        arr = ((tensor_img.clamp(-1, 1) + 1.0) * 0.5 * 255.0).byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(arr)

    @torch.no_grad()
    def generate_grid(self, model_label, seed, psi, count, beautify):
        gen, w_avg = self.load_model_and_w_avg(model_label)
        g = torch.Generator(device=self.device).manual_seed(int(seed))
        z = torch.randn(int(count), gen.z_dim, generator=g, device=self.device)

        w = gen.mapping(z)
        w_trunc = w_avg + float(psi) * (w - w_avg)
        imgs = gen.forward_from_w(w_trunc)

        nrow = 4 if int(count) in (4, 8, 16) else 3
        grid = utils.make_grid(imgs, nrow=nrow, normalize=True, value_range=(-1, 1), padding=2)
        pil_grid = self.tensor_to_pil(grid)
        target_w = nrow * 128
        target_h = int(round(pil_grid.height * (target_w / max(1, pil_grid.width))))
        return self.beautify_pil(pil_grid, enabled=beautify, display_size=target_w).resize(
            (target_w, target_h), Image.Resampling.BICUBIC
        )

    @torch.no_grad()
    def interpolate_faces(self, model_label, seed_a, seed_b, psi, steps, beautify):
        gen, w_avg = self.load_model_and_w_avg(model_label)
        ga = torch.Generator(device=self.device).manual_seed(int(seed_a))
        gb = torch.Generator(device=self.device).manual_seed(int(seed_b))

        za = torch.randn(1, gen.z_dim, generator=ga, device=self.device)
        zb = torch.randn(1, gen.z_dim, generator=gb, device=self.device)

        wa = w_avg + float(psi) * (gen.mapping(za) - w_avg)
        wb = w_avg + float(psi) * (gen.mapping(zb) - w_avg)

        alphas = np.linspace(0.0, 1.0, int(steps))
        frames = []
        for a in alphas:
            w_mix = (1.0 - float(a)) * wa + float(a) * wb
            img = gen.forward_from_w(w_mix)[0]
            frames.append(img)

        batch = torch.stack(frames, dim=0)
        grid = utils.make_grid(batch, nrow=int(steps), normalize=True, value_range=(-1, 1), padding=2)
        pil_grid = self.tensor_to_pil(grid)
        target_w = int(steps) * 128
        target_h = int(round(pil_grid.height * (target_w / max(1, pil_grid.width))))
        return self.beautify_pil(pil_grid, enabled=beautify, display_size=target_w).resize(
            (target_w, target_h), Image.Resampling.BICUBIC
        )

    @torch.no_grad()
    def style_mix_faces(self, model_label, seed_coarse, seed_fine, psi, crossover, beautify):
        gen, w_avg = self.load_model_and_w_avg(model_label)
        gc = torch.Generator(device=self.device).manual_seed(int(seed_coarse))
        gf = torch.Generator(device=self.device).manual_seed(int(seed_fine))

        zc = torch.randn(1, gen.z_dim, generator=gc, device=self.device)
        zf = torch.randn(1, gen.z_dim, generator=gf, device=self.device)

        wc = w_avg + float(psi) * (gen.mapping(zc) - w_avg)
        wf = w_avg + float(psi) * (gen.mapping(zf) - w_avg)

        img_c = gen.forward_from_w(wc)[0]
        img_f = gen.forward_from_w(wf)[0]
        img_m = gen.forward_style_mixing(wc, wf, crossover=int(crossover))[0]

        batch = torch.stack([img_c, img_f, img_m], dim=0)
        grid = utils.make_grid(batch, nrow=3, normalize=True, value_range=(-1, 1), padding=2)
        pil_grid = self.tensor_to_pil(grid)
        return self.beautify_pil(pil_grid, enabled=beautify, display_size=3 * 160).resize(
            (3 * 160, 160), Image.Resampling.BICUBIC
        )


def build_ui():
    explorer = LatentExplorer()
    available_labels = [k for k, v in CKPT_CANDIDATES.items() if os.path.exists(v)]
    if not available_labels:
        available_labels = list(CKPT_CANDIDATES.keys())

    with gr.Blocks(title="Anime Character GAN - Latent Space Explorer") as demo:
        gr.Markdown("## Explorare interactivă a spațiului latent (Anime Character Generation)")
        gr.Markdown(
            "Alege modelul antrenat, ajustează parametrul **ψ (Truncation)**, explorează interpolarea între două personaje "
            "sau combină stilurile (**Style Mixing**)."
        )

        with gr.Row():
            model_dd = gr.Dropdown(choices=available_labels, value=available_labels[0], label="Checkpoint model")
            beautify_cb = gr.Checkbox(value=True, label="Îmbunătățire vizuală (claritate & contrast la afișare)")

        with gr.Tab("1. Generare & Truncation (ψ)"):
            with gr.Row():
                seed_in = gr.Number(value=42, precision=0, label="Seed")
                psi_sl = gr.Slider(minimum=0.0, maximum=1.2, value=0.7, step=0.05, label="Psi (ψ)")
                count_dd = gr.Dropdown(choices=[4, 8, 12, 16], value=8, label="Număr personaje")
            btn_gen = gr.Button("Generează personaje", variant="primary")
            out_gen = gr.Image(label="Rezultat generat")
            btn_gen.click(explorer.generate_grid, inputs=[model_dd, seed_in, psi_sl, count_dd, beautify_cb], outputs=out_gen)

        with gr.Tab("2. Interpolare în spațiul latent"):
            with gr.Row():
                seed_a = gr.Number(value=10, precision=0, label="Seed A (stânga)")
                seed_b = gr.Number(value=25, precision=0, label="Seed B (dreapta)")
                psi_interp = gr.Slider(minimum=0.0, maximum=1.2, value=0.7, step=0.05, label="Psi (ψ)")
                steps_sl = gr.Slider(minimum=4, maximum=10, value=6, step=1, label="Pași interpolare")
            btn_interp = gr.Button("Generează interpolarea", variant="primary")
            out_interp = gr.Image(label="Tranziție de la Personajul A la Personajul B")
            btn_interp.click(
                explorer.interpolate_faces,
                inputs=[model_dd, seed_a, seed_b, psi_interp, steps_sl, beautify_cb],
                outputs=out_interp,
            )

        with gr.Tab("3. Style Mixing (Grosier + Fin)"):
            with gr.Row():
                seed_c = gr.Number(value=12, precision=0, label="Seed Grosier (structură)")
                seed_f = gr.Number(value=33, precision=0, label="Seed Fin (culori / detalii)")
                psi_mix = gr.Slider(minimum=0.0, maximum=1.2, value=0.7, step=0.05, label="Psi (ψ)")
                cross_sl = gr.Slider(minimum=0, maximum=5, value=2, step=1, label="Strat crossover (0..5)")
            btn_mix = gr.Button("Combină stilurile", variant="primary")
            out_mix = gr.Image(label="Stânga: Grosier | Mijloc: Fin | Dreapta: Combinat")
            btn_mix.click(
                explorer.style_mix_faces,
                inputs=[model_dd, seed_c, seed_f, psi_mix, cross_sl, beautify_cb],
                outputs=out_mix,
            )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="127.0.0.1", share=False)