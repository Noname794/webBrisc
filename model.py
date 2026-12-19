import torch
from torch import nn
from torch.nn import functional as F
import segmentation_models_pytorch as smp


def conv_gn_gelu(in_ch, out_ch, kernel_size=3, padding=1, stride=1, dilation=1):
    groups = 8 if out_ch % 8 == 0 else (4 if out_ch % 4 == 0 else 1)
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=False),
        nn.GroupNorm(groups, out_ch),
        nn.GELU(),
    )


def estimate_midline_and_reflection_grid(image, height, width):
    with torch.autocast(device_type=image.device.type, enabled=False):
        gray = image[:, :3].float().mean(dim=1, keepdim=True)
        low = F.adaptive_avg_pool2d(gray, (height, width))
        flat = low.flatten(1)
        q25 = torch.quantile(flat, 0.25, dim=1, keepdim=True).view(-1, 1, 1, 1)
        fg = torch.sigmoid((low - q25) * 4.0)

        y = torch.linspace(-1.0, 1.0, steps=height, device=image.device, dtype=torch.float32)
        x = torch.linspace(-1.0, 1.0, steps=width, device=image.device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        grid_x = grid_x.unsqueeze(0).unsqueeze(0)
        grid_y = grid_y.unsqueeze(0).unsqueeze(0)

        mass = fg.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        x_mid = ((fg * grid_x).sum(dim=(-2, -1), keepdim=True) / mass).clamp(-0.15, 0.15)

        ref_x = (2.0 * x_mid - grid_x).squeeze(1)
        ref_y = grid_y.expand(image.shape[0], -1, -1, -1).squeeze(1)
        ref_grid = torch.stack([ref_x, ref_y], dim=-1)

        fg_ref = F.grid_sample(fg, ref_grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        inter = (fg * fg_ref).sum(dim=(-2, -1))
        union = (fg + fg_ref - fg * fg_ref).sum(dim=(-2, -1)).clamp_min(1e-5)
        skull_sym = (inter / union).view(-1, 1, 1, 1)
        return ref_grid, skull_sym


class ContralateralAsymmetryBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.offset_net = nn.Sequential(
            conv_gn_gelu(channels * 2, channels // 2, kernel_size=3, padding=1),
            nn.Conv2d(channels // 2, 2, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.offset_net[-1].weight)
        nn.init.zeros_(self.offset_net[-1].bias)

        self.gate_net = nn.Sequential(
            conv_gn_gelu(channels * 3 + 1, channels, kernel_size=1, padding=0),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.fuse_proj = nn.Sequential(
            conv_gn_gelu(channels * 2, channels, kernel_size=3, padding=1),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
        )
        nn.init.zeros_(self.fuse_proj[-1].weight)

    def forward(self, feat, rgb_image, plane_non_sagittal_prob):
        with torch.autocast(device_type=feat.device.type, enabled=False):
            f = feat.float()
            b, c, h, w = f.shape
            base_grid, skull_sym = estimate_midline_and_reflection_grid(rgb_image, h, w)
            contra0 = F.grid_sample(f, base_grid, mode="bilinear", padding_mode="border", align_corners=False)

            delta = torch.tanh(self.offset_net(torch.cat([f, contra0], dim=1)))
            scale_x = 2.0 / max(w, 2)
            scale_y = 2.0 / max(h, 2)
            offset_grid = base_grid + torch.stack(
                [delta[:, 0] * scale_x * 2.0, delta[:, 1] * scale_y * 2.0], dim=-1)
            contra = F.grid_sample(f, offset_grid.clamp(-1.0, 1.0),
                                   mode="bilinear", padding_mode="border", align_corners=False)

            abs_diff = (f - contra).abs()
            signed_diff = f - contra
            f_norm = F.normalize(f, dim=1, eps=1e-6)
            c_norm = F.normalize(contra, dim=1, eps=1e-6)
            cos_dissim = (1.0 - (f_norm * c_norm).sum(dim=1, keepdim=True)).clamp(0.0, 2.0) * 0.5

            spatial_gate = self.gate_net(torch.cat([f, contra, abs_diff, cos_dissim], dim=1))
            sym_confidence = ((skull_sym - 0.65) / 0.25).clamp(0.0, 1.0)
            plane_gate = plane_non_sagittal_prob.view(b, 1, 1, 1) * sym_confidence
            delta_feat = self.fuse_proj(torch.cat([abs_diff, signed_diff], dim=1))
            out = f + plane_gate * spatial_gate * delta_feat
        return out.to(feat.dtype)


class HRDetailStem(nn.Module):
    def __init__(self, in_channels=6, ch1=24, ch2=32):
        super().__init__()
        self.stem1_conv = nn.Sequential(
            conv_gn_gelu(in_channels + 2, ch1, kernel_size=3, padding=1),
            conv_gn_gelu(ch1, ch1, kernel_size=3, padding=1),
        )
        self.stem1_res = nn.Sequential(
            conv_gn_gelu(ch1, ch1, kernel_size=3, padding=1),
            nn.Conv2d(ch1, ch1, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8 if ch1 % 8 == 0 else 4, ch1),
        )
        self.stem2_down = conv_gn_gelu(ch1, ch2, kernel_size=3, stride=2, padding=1)
        self.stem2_res = nn.Sequential(
            conv_gn_gelu(ch2, ch2, kernel_size=3, padding=2, dilation=2),
            nn.Conv2d(ch2, ch2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8 if ch2 % 8 == 0 else 4, ch2),
        )

        self.gate_2x = nn.Sequential(
            nn.Conv2d(32 + ch2, 32, kernel_size=1),
            nn.Sigmoid(),
        )
        self.proj_2x = nn.Conv2d(ch2, 32, kernel_size=1, bias=False)
        nn.init.zeros_(self.proj_2x.weight)

        self.gate_1x = nn.Sequential(
            nn.Conv2d(16 + ch1, 16, kernel_size=1),
            nn.Sigmoid(),
        )
        self.proj_1x = nn.Conv2d(ch1, 16, kernel_size=1, bias=False)
        nn.init.zeros_(self.proj_1x.weight)

    def forward(self, enc_in, rgb, non_sagittal):
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            rgb_f = rgb.float()
            b, _, h, w = rgb_f.shape
            ref_grid, skull_sym = estimate_midline_and_reflection_grid(rgb_f, h, w)
            gray = rgb_f.mean(dim=1, keepdim=True)
            contra_gray = F.grid_sample(gray, ref_grid, mode="bilinear", padding_mode="border", align_corners=False)
            sym_conf = ((skull_sym - 0.65) / 0.25).clamp(0.0, 1.0)
            p_gate = non_sagittal.view(b, 1, 1, 1) * sym_conf
            abs_diff = (gray - contra_gray).abs() * p_gate
            signed_diff = (gray - contra_gray) * p_gate
            full_in = torch.cat([enc_in.float(), abs_diff, signed_diff], dim=1)

        s1 = self.stem1_conv(full_in.to(enc_in.dtype))
        s1 = F.gelu(s1 + self.stem1_res(s1))
        s2 = self.stem2_down(s1)
        s2 = F.gelu(s2 + self.stem2_res(s2))
        return s1, s2

    def fuse_2x(self, dec_2x, s2):
        if s2.shape[-2:] != dec_2x.shape[-2:]:
            s2 = F.interpolate(s2, size=dec_2x.shape[-2:], mode="bilinear", align_corners=False)
        g = self.gate_2x(torch.cat([dec_2x, s2], dim=1))
        return dec_2x + g * self.proj_2x(s2)

    def fuse_1x(self, dec_1x, s1):
        if s1.shape[-2:] != dec_1x.shape[-2:]:
            s1 = F.interpolate(s1, size=dec_1x.shape[-2:], mode="bilinear", align_corners=False)
        g = self.gate_1x(torch.cat([dec_1x, s1], dim=1))
        return dec_1x + g * self.proj_1x(s1)


class LesionZoomBoundaryRefiner(nn.Module):
    def __init__(self, stem1_ch=24, hyper_ch=48, zoom_size=192):
        super().__init__()
        self.zoom_size = int(zoom_size)
        self.p8 = nn.Conv2d(128, 16, kernel_size=1, bias=False)
        self.p4 = nn.Conv2d(64, 16, kernel_size=1, bias=False)
        self.p2 = nn.Conv2d(32, 16, kernel_size=1, bias=False)
        self.p1 = nn.Conv2d(16, 16, kernel_size=1, bias=False)
        self.hyper_fuse = conv_gn_gelu(16 * 4 + stem1_ch, hyper_ch, kernel_size=3, padding=1)

        zoom_in_ch = hyper_ch + 4 + 1
        self.zoom_net = nn.Sequential(
            conv_gn_gelu(zoom_in_ch, 48, kernel_size=3, padding=1),
            conv_gn_gelu(48, 48, kernel_size=3, padding=2, dilation=2),
            conv_gn_gelu(48, 32, kernel_size=3, padding=1),
            nn.Conv2d(32, 4, kernel_size=1),
        )
        nn.init.zeros_(self.zoom_net[-1].weight)
        nn.init.zeros_(self.zoom_net[-1].bias)

        bound_in_ch = hyper_ch + 4 + 1 + 1 + 4
        self.boundary_net = nn.Sequential(
            conv_gn_gelu(bound_in_ch, 48, kernel_size=3, padding=1),
            conv_gn_gelu(48, 32, kernel_size=3, padding=1),
            nn.Conv2d(32, 4, kernel_size=1),
        )
        nn.init.zeros_(self.boundary_net[-1].weight)
        nn.init.zeros_(self.boundary_net[-1].bias)

    def _compute_lesion_zoom_delta(self, hyper, coarse_probs, sdf_pred):
        b, _, h, w = hyper.shape
        zoom_src = torch.cat([hyper, coarse_probs, sdf_pred], dim=1)
        fg_prob = (1.0 - coarse_probs[:, 0]).detach()

        crop_grids = []
        inv_grids = []
        base_lin = torch.linspace(-1.0, 1.0, self.zoom_size, device=hyper.device, dtype=torch.float32)
        zy, zx = torch.meshgrid(base_lin, base_lin, indexing="ij")
        fy = torch.linspace(-1.0, 1.0, h, device=hyper.device, dtype=torch.float32)
        fx = torch.linspace(-1.0, 1.0, w, device=hyper.device, dtype=torch.float32)
        gy_full, gx_full = torch.meshgrid(fy, fx, indexing="ij")

        for i in range(b):
            mask_i = fg_prob[i] >= 0.20
            if int(mask_i.sum().item()) >= 16:
                ys, xs = torch.where(mask_i)
                margin = max(16, int(0.08 * max(h, w)))
                y0 = max(0, int(ys.min().item()) - margin)
                y1 = min(h - 1, int(ys.max().item()) + margin)
                x0 = max(0, int(xs.min().item()) - margin)
                x1 = min(w - 1, int(xs.max().item()) + margin)
                if (y1 - y0) < 96:
                    cy = 0.5 * (y0 + y1)
                    y0 = max(0, int(cy - 48))
                    y1 = min(h - 1, y0 + 96)
                if (x1 - x0) < 96:
                    cx = 0.5 * (x0 + x1)
                    x0 = max(0, int(cx - 48))
                    x1 = min(w - 1, x0 + 96)
                ny0 = 2.0 * (y0 / max(1, h - 1)) - 1.0
                ny1 = 2.0 * (y1 / max(1, h - 1)) - 1.0
                nx0 = 2.0 * (x0 / max(1, w - 1)) - 1.0
                nx1 = 2.0 * (x1 / max(1, w - 1)) - 1.0
            else:
                ny0, ny1, nx0, nx1 = -0.75, 0.75, -0.75, 0.75

            cy_n = 0.5 * (ny0 + ny1)
            hy_n = max(0.15, 0.5 * (ny1 - ny0))
            cx_n = 0.5 * (nx0 + nx1)
            hx_n = max(0.15, 0.5 * (nx1 - nx0))

            crop_x = cx_n + zx * hx_n
            crop_y = cy_n + zy * hy_n
            crop_grids.append(torch.stack([crop_x, crop_y], dim=-1))

            inv_x = (gx_full - cx_n) / hx_n
            inv_y = (gy_full - cy_n) / hy_n
            inv_grids.append(torch.stack([inv_x, inv_y], dim=-1))

        crop_grid = torch.stack(crop_grids, dim=0)
        inv_grid = torch.stack(inv_grids, dim=0)

        zoomed_in = F.grid_sample(zoom_src, crop_grid, mode="bilinear", padding_mode="border", align_corners=False)
        zoomed_delta = self.zoom_net(zoomed_in)
        unwarped_delta = F.grid_sample(zoomed_delta, inv_grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return unwarped_delta

    def forward(self, s8, s4, s2, s1, stem_1x, coarse_logits, sdf_pred):
        with torch.autocast(device_type=coarse_logits.device.type, enabled=False):
            h, w = int(coarse_logits.shape[-2]), int(coarse_logits.shape[-1])
            f8 = F.interpolate(self.p8(s8.float()), size=(h, w), mode="bilinear", align_corners=False)
            f4 = F.interpolate(self.p4(s4.float()), size=(h, w), mode="bilinear", align_corners=False)
            f2 = F.interpolate(self.p2(s2.float()), size=(h, w), mode="bilinear", align_corners=False)
            f1 = self.p1(s1.float()) if s1.shape[-2:] == (h, w) else F.interpolate(
                self.p1(s1.float()), size=(h, w), mode="bilinear", align_corners=False)
            st1 = stem_1x.float() if stem_1x.shape[-2:] == (h, w) else F.interpolate(
                stem_1x.float(), size=(h, w), mode="bilinear", align_corners=False)

            hyper = self.hyper_fuse(torch.cat([f8, f4, f2, f1, st1], dim=1))
            c_logits = coarse_logits.float()
            c_probs = F.softmax(c_logits, dim=1)
            sdf_f = sdf_pred.float()

            zoom_delta = self._compute_lesion_zoom_delta(hyper, c_probs, sdf_f)
            p_gl = c_probs[:, 1:2]
            uncert_gate = (4.0 * p_gl * (1.0 - p_gl) + torch.exp(-3.5 * sdf_f.abs())).clamp(0.0, 1.0)

            bound_in = torch.cat([hyper, c_probs, sdf_f, uncert_gate, zoom_delta], dim=1)
            bound_delta = self.boundary_net(bound_in)
            refined_logits = c_logits + 0.5 * zoom_delta + uncert_gate * bound_delta
            return refined_logits


class V56Cascade(nn.Module):
    def __init__(self):
        super().__init__()
        unet = smp.Unet(
            encoder_name="mit_b4",
            encoder_weights=None,
            in_channels=6,
            classes=4,
            decoder_channels=(256, 128, 64, 32, 16),
            decoder_attention_type="scse",
        )
        self.encoder = unet.encoder
        self.decoder = unet.decoder
        self.segmentation_head = unet.segmentation_head

        self.plane_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.encoder.out_channels[-1], 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )
        self.asym8 = ContralateralAsymmetryBlock(128)
        self.asym4 = ContralateralAsymmetryBlock(64)
        self.hr_stem = HRDetailStem(in_channels=6)
        self.sdf_head = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Tanh(),
        )
        self.cascade_refiner = LesionZoomBoundaryRefiner()

    @staticmethod
    def append_coordinates(rgb):
        batch, _, height, width = rgb.shape
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, height, device=rgb.device, dtype=rgb.dtype),
            torch.linspace(-1, 1, width, device=rgb.device, dtype=rgb.dtype),
            indexing="ij",
        )
        radius = torch.sqrt(x.square() + y.square())
        coords = torch.stack((x, y, radius)).expand(batch, -1, -1, -1)
        return torch.cat((rgb, coords), dim=1)

    def forward(self, rgb):
        enc_in = self.append_coordinates(rgb)
        _, half, quarter, eighth, sixteenth, deep = self.encoder(enc_in)
        plane = self.plane_head(deep.float()).softmax(dim=1)
        non_sagittal = plane[:, 0] + plane[:, 1]
        stem1, stem2 = self.hr_stem(enc_in, rgb, non_sagittal)

        blocks = self.decoder.blocks
        s16 = blocks[0](self.decoder.center(deep), *sixteenth.shape[-2:], sixteenth)
        s8 = blocks[1](s16, *eighth.shape[-2:], eighth)
        s8 = self.asym8(s8, rgb, non_sagittal)
        s4 = blocks[2](s8, *quarter.shape[-2:], quarter)
        s4 = self.asym4(s4, rgb, non_sagittal)
        s2 = blocks[3](s4, *half.shape[-2:], half)
        s2 = self.hr_stem.fuse_2x(s2, stem2)
        s1 = blocks[4](s2, *rgb.shape[-2:])
        s1 = self.hr_stem.fuse_1x(s1, stem1)
        coarse = self.segmentation_head(s1)
        sdf = self.sdf_head(s1)
        return self.cascade_refiner(s8, s4, s2, s1, stem1, coarse, sdf)
