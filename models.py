import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PixelNorm(nn.Module):
    def forward(self, x):
        return x * torch.rsqrt(torch.mean(x ** 2, dim=1, keepdim=True) + 1e-8)


class EqualLinear(nn.Module):
    """Linear layer cu Equalized Learning Rate (din StyleGAN)."""
    def __init__(self, in_dim, out_dim, bias=True, bias_init=0.0, lr_mul=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim).div_(lr_mul))
        self.bias = nn.Parameter(torch.full((out_dim,), bias_init)) if bias else None
        self.scale = (1.0 / math.sqrt(in_dim)) * lr_mul
        self.lr_mul = lr_mul

    def forward(self, x):
        bias = self.bias * self.lr_mul if self.bias is not None else None
        return F.linear(x, self.weight * self.scale, bias=bias)


class EqualConv2d(nn.Module):
    """Conv2d cu Equalized Learning Rate (din StyleGAN)."""
    def __init__(self, in_c, out_c, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_c, in_c, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_c)) if bias else None
        self.scale = 1.0 / math.sqrt(in_c * kernel_size * kernel_size)
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        return F.conv2d(x, self.weight * self.scale, bias=self.bias, stride=self.stride, padding=self.padding)


class MappingNetwork(nn.Module):
    """Mapeaza z -> w cu PixelNorm si EqualLinear (lr_mul=0.01 ca in StyleGAN)."""
    def __init__(self, z_dim=128, w_dim=128, num_layers=6):
        super().__init__()
        layers = [PixelNorm()]
        for i in range(num_layers):
            in_features = z_dim if i == 0 else w_dim
            layers.append(EqualLinear(in_features, w_dim, lr_mul=0.01))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class AdaIN(nn.Module):
    """Adaptive Instance Normalization stabilizat (fara artefacte de tip picatura)."""
    def __init__(self, channels, w_dim):
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels, eps=1e-6)
        self.style_scale = EqualLinear(w_dim, channels, bias_init=1.0)
        self.style_bias = EqualLinear(w_dim, channels, bias_init=0.0)

    def forward(self, x, w):
        normalized = self.norm(x)
        scale = self.style_scale(w).unsqueeze(2).unsqueeze(3)
        bias = self.style_bias(w).unsqueeze(2).unsqueeze(3)
        return scale * normalized + bias


class NoiseInjection(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        noise = torch.randn(x.size(0), 1, x.size(2), x.size(3), device=x.device)
        return x + self.weight * noise


class StyleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, w_dim, upsample=True):
        super().__init__()
        self.upsample = upsample
        self.conv1 = EqualConv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.noise1 = NoiseInjection(out_channels)
        self.adain1 = AdaIN(out_channels, w_dim)

        self.conv2 = EqualConv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.noise2 = NoiseInjection(out_channels)
        self.adain2 = AdaIN(out_channels, w_dim)

        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x, w):
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.act(self.adain1(self.noise1(self.conv1(x)), w))
        x = self.act(self.adain2(self.noise2(self.conv2(x)), w))
        return x


class StyleInspiredGenerator(nn.Module):
    """Generator StyleGAN imbunatatit pentru imagini anime 64x64."""
    def __init__(self, z_dim=128, w_dim=128, base_channels=256):
        super().__init__()
        self.z_dim = z_dim
        self.w_dim = w_dim
        self.mapping = MappingNetwork(z_dim=z_dim, w_dim=w_dim, num_layers=6)
        self.const_input = nn.Parameter(torch.randn(1, base_channels, 4, 4))

        self.block_4x4 = StyleBlock(base_channels, base_channels, w_dim, upsample=False)
        self.block_8x8 = StyleBlock(base_channels, base_channels, w_dim, upsample=True)
        self.block_16x16 = StyleBlock(base_channels, base_channels // 2, w_dim, upsample=True)
        self.block_32x32 = StyleBlock(base_channels // 2, base_channels // 4, w_dim, upsample=True)
        self.block_64x64 = StyleBlock(base_channels // 4, base_channels // 8, w_dim, upsample=True)

        self.to_rgb = EqualConv2d(base_channels // 8, 3, kernel_size=1)

    def forward_from_w(self, w):
        x = self.const_input.repeat(w.size(0), 1, 1, 1)
        x = self.block_4x4(x, w)
        x = self.block_8x8(x, w)
        x = self.block_16x16(x, w)
        x = self.block_32x32(x, w)
        x = self.block_64x64(x, w)
        return torch.tanh(self.to_rgb(x))

    def forward_style_mixing(self, w_coarse, w_fine, crossover=2):
        """Extensia 2: combina stilul grosier (forma/pozitie) cu stilul fin (culori/ochi)."""
        blocks = [self.block_4x4, self.block_8x8, self.block_16x16, self.block_32x32, self.block_64x64]
        x = self.const_input.repeat(w_coarse.size(0), 1, 1, 1)
        for idx, block in enumerate(blocks):
            w_cur = w_coarse if idx < crossover else w_fine
            x = block(x, w_cur)
        return torch.tanh(self.to_rgb(x))

    def forward(self, z):
        w = self.mapping(z)
        return self.forward_from_w(w)


class Discriminator(nn.Module):
    """Discriminator cu EqualConv2d + Spectral Normalization (fara InstanceNorm ca sa nu distruga culorile)."""
    def __init__(self, base_channels=64):
        super().__init__()

        def disc_block(in_c, out_c):
            return nn.Sequential(
                nn.utils.spectral_norm(nn.Conv2d(in_c, out_c, 4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True)
            )

        self.net = nn.Sequential(
            disc_block(3, base_channels),
            disc_block(base_channels, base_channels * 2),
            disc_block(base_channels * 2, base_channels * 4),
            disc_block(base_channels * 4, base_channels * 8),
            nn.utils.spectral_norm(nn.Conv2d(base_channels * 8, 1, kernel_size=4, stride=1, padding=0))
        )

    def forward(self, img):
        return self.net(img).view(-1)