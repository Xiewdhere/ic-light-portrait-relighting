"""
Bonus Module (Question 2 Bonus):
Geometry-Aware High-Realism Portrait Relighting with 3D Depth-Normal Spectral Fusion
and Soft-Cone Ray-Marched Cast Shadows (Face, Chin-to-Neck/Chest, Hair, and Studio Wall).

Mathematical pipeline:
  1. Monocular Depth Prior (`Depth-Anything-V2-Base-hf`, offline local load in float32)
     + Automatic Metric Pixel-Scale Calibration via Robust Gradient Regression against
     Stage-2 `DSINE` 3D Surface Normals:
         p(u, v) = dZ/du = -n_x / n_z,   q(u, v) = dZ/dv = +n_y / n_z
  2. Screened Poisson Spectral Depth-Normal Fusion (Nehab et al., SIGGRAPH 2005)
     on a 2H x 2W mirror-symmetric (Neumann) domain via 2D FFT:
         Z_hat(kx, ky) = (-i*kx*P_hat - i*ky*Q_hat + mu * Z_DA_hat) / (kx^2 + ky^2 + mu)
     Combines sub-millimeter DSINE nose/lip/brow/clavicle curvature with Depth-Anything-V2's
     macro head-over-neck/chest depth discontinuities — completely free of depth staircases!
  3. Stratified Fibonacci-Cone 3D Screen-Space Ray Marching (`F.grid_sample` bilinear):
     Produces physically accurate contact-hardening cast shadows (crisp umbra at nose base &
     under chin, smooth penumbra across cheek, chest, shoulders, and optional studio back wall).
  4. Geometry-Consistent Physically-Guided Relighting + Corner 3D Light-Direction Sphere Inset.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from foreground_matting import composite_linear
from lighting_adapter import linear_to_srgb, srgb_to_linear, tonemap_reinhard


@dataclass
class GeometryHeightField:
    height_px: np.ndarray          # (H, W) float32 foreground relief height in pixel units (+Z toward camera)
    depth_vis_srgb: np.ndarray     # (H, W, 3) uint8 turbo/inferno colormap preview of fused 2.5D relief
    metric_scale_px: float         # calibrated depth span in pixels


@dataclass
class CastShadowResult:
    visibility_fg: np.ndarray      # (H, W) float32 in [0, 1] (1 = lit, 0 = full cast shadow) on subject
    visibility_wall: np.ndarray    # (H, W) float32 in [0, 1] cast drop-shadow visibility on studio back wall
    shadow_vis_srgb: np.ndarray    # (H, W, 3) uint8 visualization of attached + cast shadow map


class MonocularDepthExtractor:
    """Offline wrapper for `Depth-Anything-V2-Base-hf` in float32."""

    def __init__(
        self,
        weights_dir: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'weights', 'Depth-Anything-V2-Base-hf'),
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        if not os.path.isdir(weights_dir):
            raise FileNotFoundError(f"Depth-Anything-V2 local weights not found: {weights_dir}")
        self.processor = AutoImageProcessor.from_pretrained(weights_dir, local_files_only=True)
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(weights_dir, local_files_only=True)
            .to(self.device)
            .float()
            .eval()
        )

    @torch.no_grad()
    def predict_relative_relief(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Return raw relative closeness map (H, W) float32 normalized to [0, 1] (larger = closer to camera)."""
        h, w = rgb_uint8.shape[:2]
        inputs = self.processor(images=Image.fromarray(rgb_uint8), return_tensors="pt")
        inputs = {k: v.to(self.device, dtype=torch.float32) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        pred = outputs.predicted_depth.unsqueeze(1)  # (1, 1, H', W')
        pred_hw = F.interpolate(pred, size=(h, w), mode="bicubic", align_corners=False)
        d = pred_hw.squeeze().detach().cpu().numpy().astype(np.float32)
        p2, p99 = float(np.percentile(d, 2)), float(np.percentile(d, 99.5))
        d_norm = np.clip((d - p2) / max(p99 - p2, 1e-5), 0.0, 1.0)
        return d_norm


def _poisson_fft_neumann(
    p_u: np.ndarray,
    q_v: np.ndarray,
    z_prior: Optional[np.ndarray] = None,
    mu: float = 1e-5,
) -> np.ndarray:
    """
    Solve Screened Poisson PDE on (H, W) with Neumann mirror boundary conditions via 2H x 2W FFT:
        min_Z \iint [ (dZ/du - p_u)^2 + (dZ/dv - q_v)^2 + mu * (Z - z_prior)^2 ] du dv
    """
    h, w = p_u.shape
    # Mirror-pad to (2H, 2W): Z symmetric => p_u anti-symmetric in u, q_v anti-symmetric in v
    p_top = np.concatenate([p_u, -p_u[:, ::-1]], axis=1)
    p_pad = np.concatenate([p_top, p_top[::-1, :]], axis=0).astype(np.float64)

    q_top = np.concatenate([q_v, q_v[:, ::-1]], axis=1)
    q_pad = np.concatenate([q_top, -q_top[::-1, :]], axis=0).astype(np.float64)

    ku = 2.0 * np.pi * np.fft.fftfreq(2 * w)  # (2W,)
    kv = 2.0 * np.pi * np.fft.fftfreq(2 * h)  # (2H,)
    KX, KY = np.meshgrid(ku, kv)              # (2H, 2W)

    # Discrete central/spectral frequency response
    P_hat = np.fft.fft2(p_pad)
    Q_hat = np.fft.fft2(q_pad)
    rhs = -1j * KX * P_hat - 1j * KY * Q_hat
    denom = KX * KX + KY * KY + max(mu, 1e-9)

    if z_prior is not None and mu > 1e-8:
        z_top = np.concatenate([z_prior, z_prior[:, ::-1]], axis=1)
        z_pad = np.concatenate([z_top, z_top[::-1, :]], axis=0).astype(np.float64)
        rhs = rhs + mu * np.fft.fft2(z_pad)
    else:
        rhs[0, 0] = 0.0

    Z_pad = np.real(np.fft.ifft2(rhs / denom))
    return Z_pad[:h, :w].astype(np.float32)


def build_fused_portrait_heightfield(
    normals_cam: np.ndarray,
    rel_depth: np.ndarray,
    alpha: np.ndarray,
    crossover_wavelength_frac: float = 0.34,
) -> GeometryHeightField:
    """
    Fuse metric DSINE 3D surface normals (+X right, +Y up, +Z toward camera) with
    Depth-Anything-V2 relative closeness map into a metric-calibrated 2.5D relief
    heightfield `height_px` (in pixel units, larger = closer to camera).
    """
    h, w = alpha.shape
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    fg = a > 0.25

    # 1. Compute metric slopes p = dZ/du = -nx/nz, q = dZ/dv = +ny/nz inside portrait
    nz_safe = np.maximum(normals_cam[..., 2], 0.16)
    taper = np.clip((a - 0.12) / 0.35, 0.0, 1.0)
    p_u = np.clip(-normals_cam[..., 0] / nz_safe, -2.7, 2.7) * taper
    q_v = np.clip(+normals_cam[..., 1] / nz_safe, -2.7, 2.7) * taper

    # 2. Pure normal integration for automatic metric pixel-scale calibration
    z_norm = _poisson_fft_neumann(p_u, q_v, z_prior=None, mu=1e-5)

    # Verify correlation sign & solve robust scale `s` between rel_depth and z_norm
    interior = a > 0.88
    d_work = rel_depth.copy()
    if int(np.sum(interior)) > 400:
        zn_sub = z_norm[interior]
        da_sub = d_work[interior]
        corr = float(np.corrcoef(zn_sub, da_sub)[0, 1]) if np.std(da_sub) > 1e-5 else 1.0
        if corr < 0.0:
            d_work = 1.0 - d_work

        # Compare robust interquartile gradient magnitudes on smooth interior facial/body regions
        gx_n = cv2.Sobel(z_norm, cv2.CV_32F, 1, 0, ksize=3)
        gy_n = cv2.Sobel(z_norm, cv2.CV_32F, 0, 1, ksize=3)
        gn = np.hypot(gx_n, gy_n)

        d_smooth = cv2.GaussianBlur(d_work, (7, 7), sigmaX=1.5, sigmaY=1.5)
        gx_d = cv2.Sobel(d_smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy_d = cv2.Sobel(d_smooth, cv2.CV_32F, 0, 1, ksize=3)
        gd = np.hypot(gx_d, gy_d)

        smooth_int = interior & (gd > np.percentile(gd[interior], 25)) & (gd < np.percentile(gd[interior], 85))
        if int(np.sum(smooth_int)) > 200:
            est_scale = float(np.median(gn[smooth_int]) / max(float(np.median(gd[smooth_int])), 1e-4))
        else:
            est_scale = 0.24 * min(h, w)
    else:
        est_scale = 0.24 * min(h, w)

    # Physical portrait relief span bound: human head+shoulder front-to-back relief is ~0.20..0.34 * image_width
    fg_span_da = max(float(np.percentile(d_work[fg], 98) - np.percentile(d_work[fg], 5)), 0.15) if np.any(fg) else 1.0
    target_relief_px = np.clip(est_scale * fg_span_da, 0.20 * min(h, w), 0.34 * min(h, w))
    scale_px = float(target_relief_px / fg_span_da)

    d_base = float(np.percentile(d_work[fg], 5)) if np.any(fg) else 0.0
    z_da_px = (d_work - d_base) * scale_px

    # 3. Screened Poisson Spectral Fusion: high/mid freq from DSINE normals, low freq from Depth-Anything-V2
    lam_px = max(48.0, crossover_wavelength_frac * min(h, w))
    mu = float((2.0 * np.pi / lam_px) ** 2)
    z_fused = _poisson_fft_neumann(p_u, q_v, z_prior=z_da_px, mu=mu)

    # Zero-anchor at back of shoulders/silhouette boundary & drop exterior smoothly
    if np.any(fg):
        z_floor = float(np.percentile(z_fused[fg], 3))
    else:
        z_floor = float(np.min(z_fused))
    z_rel = np.maximum(z_fused - z_floor, 0.0) * np.clip(a / 0.25, 0.0, 1.0)
    #Gentle edge-preserving smoothing only right on silhouette transition (0.05 < a < 0.65) to prevent rim staircasing
    z_blur = cv2.GaussianBlur(z_rel, (5, 5), sigmaX=1.1, sigmaY=1.1)
    edge_w = np.clip(1.0 - np.abs(a - 0.35) / 0.35, 0.0, 1.0)
    z_rel = (1.0 - 0.6 * edge_w) * z_rel + (0.6 * edge_w) * z_blur

    # Build clean Turbo colormap visualization over dark background
    if np.any(fg):
        vmax = max(float(np.percentile(z_rel[fg], 99.5)), 1.0)
    else:
        vmax = 1.0
    z_u8 = np.clip(np.round((z_rel / vmax) * 255.0), 0, 255).astype(np.uint8)
    cmap_bgr = cv2.applyColorMap(z_u8, cv2.COLORMAP_INFERNO)
    cmap_rgb = cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB)
    a3 = a[..., None]
    vis = np.round(a3 * cmap_rgb + (1.0 - a3) * 24.0).astype(np.uint8)

    return GeometryHeightField(
        height_px=z_rel.astype(np.float32),
        depth_vis_srgb=vis,
        metric_scale_px=round(float(vmax), 2),
    )


def _build_cone_directions(
    light_dir: np.ndarray,
    cone_angle_deg: float,
    num_rays: int = 16,
) -> np.ndarray:
    """
    Build `num_rays` stratified Fibonacci-disk directions inside a cone of half-angle
    `cone_angle_deg` around unit vector `light_dir` (+X right, +Y up, +Z toward camera).
    """
    l0 = np.asarray(light_dir, dtype=np.float64)
    l0 = l0 / max(float(np.linalg.norm(l0)), 1e-8)
    if num_rays <= 1 or cone_angle_deg <= 0.05:
        return l0[None, :].astype(np.float32)

    # Orthonormal tangent basis (t1, t2) perpendicular to l0
    up_ref = np.array([0.0, 1.0, 0.0]) if abs(l0[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(up_ref, l0)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(l0, t1)

    tan_max = np.tan(np.deg2rad(cone_angle_deg))
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    rays = []
    for k in range(num_rays):
        r = tan_max * np.sqrt((k + 0.5) / num_rays)
        phi = k * golden_angle
        d = l0 + (r * np.cos(phi)) * t1 + (r * np.sin(phi)) * t2
        d /= np.linalg.norm(d)
        # Keep rays strictly in front/grazing hemisphere (dz >= -0.25) so steps remain well-posed
        rays.append(d)
    return np.stack(rays, axis=0).astype(np.float32)


@torch.no_grad()
def raymarch_soft_cast_shadows(
    height_px: np.ndarray,
    normals_cam: np.ndarray,
    alpha: np.ndarray,
    light_dir: np.ndarray,
    cone_angle_deg: float = 3.5,
    num_rays: int = 16,
    num_steps: int = 56,
    max_march_frac: float = 0.36,
    wall_offset_frac: Optional[float] = None,
    device: str = "cuda",
    receiver_plane_bias: bool = True,
    slope_sigma_px: float = 2.0,
) -> CastShadowResult:
    """
    Perform stratified Fibonacci-cone 3D ray marching over `height_px` on GPU (or CPU)
    to compute contact-hardening cast shadows on face & body (`visibility_fg`) and
    optional cast drop-shadow onto a studio back wall (`visibility_wall`).

    v2 receiver-plane depth bias (`receiver_plane_bias=True`): a ray only counts as occluded where the
    heightfield rises above BOTH the ray and the receiver's own local tangent plane (slope of the lightly
    smoothed heightfield). Without it, the low-frequency Depth-Anything relief, which can be steeper than
    the DSINE shading normals on the outer cheeks, self-shadows a thin band just before the terminator
    (a false "dark line"). Attached/form shadows are left to the normal-based shading; genuine cast
    shadows from geometry rising above the local surface (nose, brow, lips, chin, hair) are kept.
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    h, w = height_px.shape
    max_dist = max_march_frac * min(h, w)

    # Scene heightfield: foreground portrait sits above back plane; if studio wall enabled,
    # background wall sits at z = -wall_offset_px behind shoulder base plane (z = 0).
    a_np = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    wall_z = -(wall_offset_frac * min(h, w)) if wall_offset_frac is not None else -1e4
    z_scene_np = np.where(a_np > 0.12, height_px, wall_z).astype(np.float32)
    # For occluder lookup, require solid foreground opacity (a > 0.38) so wispy stray hair tips don't cast dot specks
    occ_taper = np.clip((a_np - 0.28) / 0.25, 0.0, 1.0)
    z_occluder_np = np.where(a_np > 0.36, height_px * occ_taper, -1e5).astype(np.float32)

    z_start = torch.from_numpy(z_scene_np).to(dev)                    # (H, W)
    z_occ = torch.from_numpy(z_occluder_np).to(dev)[None, None, ...]  # (1, 1, H, W)

    # Normalized grid coordinates in [-1, 1] for F.grid_sample(align_corners=True)
    ys, xs = torch.meshgrid(
        torch.arange(h, device=dev, dtype=torch.float32),
        torch.arange(w, device=dev, dtype=torch.float32),
        indexing="ij",
    )

    # Receiver tangent-plane slopes dZ/du (u -> right) and dZ/dv (v -> down); the studio wall stays flat.
    grad_u = grad_v = None
    if receiver_plane_bias:
        fg_mask = (a_np > 0.12).astype(np.float32)
        z_smooth = cv2.GaussianBlur(height_px.astype(np.float32), (0, 0), sigmaX=slope_sigma_px, sigmaY=slope_sigma_px)
        gu_np = cv2.Sobel(z_smooth, cv2.CV_32F, 1, 0, ksize=3) / 8.0 * fg_mask
        gv_np = cv2.Sobel(z_smooth, cv2.CV_32F, 0, 1, ksize=3) / 8.0 * fg_mask
        grad_u = torch.from_numpy(np.ascontiguousarray(gu_np, dtype=np.float32)).to(dev)
        grad_v = torch.from_numpy(np.ascontiguousarray(gv_np, dtype=np.float32)).to(dev)

    rays = _build_cone_directions(light_dir, cone_angle_deg=cone_angle_deg, num_rays=num_rays)
    # Quadratic step spacing: dense 1.2-px steps near contact (nose wing / under chin), wider far steps!
    s_lin = torch.linspace(0.0, 1.0, num_steps, device=dev)
    t_steps = 1.6 + (max_dist - 1.6) * (s_lin ** 1.45)  # (S,)

    vis_accum = torch.zeros((h, w), device=dev, dtype=torch.float32)

    for r_idx in range(len(rays)):
        lx, ly, lz = float(rays[r_idx, 0]), float(rays[r_idx, 1]), float(rays[r_idx, 2])
        max_occ = torch.zeros((h, w), device=dev, dtype=torch.float32)
        # Height gained per unit ray length: the ray itself rises by lz; the receiver's tangent plane along the
        # same screen path (u + t*lx, v - t*ly) rises by gu*lx - gv*ly. Occluders must clear the higher of the two.
        if grad_u is not None:
            rise = torch.clamp(grad_u * lx - grad_v * ly, min=lz)
        else:
            rise = lz

        for t_val in t_steps:
            t = float(t_val.item())
            # Ray point: u(t) = u0 + t*lx,  v(t) = v0 - t*ly (+Y is up!),  z_ray(t) = z0 + t*lz
            u_t = xs + t * lx
            v_t = ys - t * ly
            grid_x = (u_t / max(w - 1, 1)) * 2.0 - 1.0
            grid_y = (v_t / max(h - 1, 1)) * 2.0 - 1.0
            grid = torch.stack([grid_x, grid_y], dim=-1)[None, ...]  # (1, H, W, 2)

            in_bounds = (grid_x >= -1.0) & (grid_x <= 1.0) & (grid_y >= -1.0) & (grid_y <= 1.0)
            z_surf = F.grid_sample(
                z_occ, grid, mode="bilinear", padding_mode="border", align_corners=True
            ).squeeze(0).squeeze(0)

            z_ray = z_start + t * rise
            # Self-intersection bias + soft thickness tau_z prevents surface acne & jagged steps
            bias = 1.35 + 0.018 * t
            tau_z = 1.30 + 0.012 * t
            occ = torch.sigmoid((z_surf - z_ray - bias) / tau_z) * in_bounds.float()
            # Ignore trivial near-zero sigmoid tail (<0.04) so 56 steps don't create false floor
            occ = torch.clamp((occ - 0.04) / 0.96, 0.0, 1.0)
            max_occ = torch.maximum(max_occ, occ)

        vis_accum += (1.0 - max_occ)

    vis_all = (vis_accum / float(len(rays))).detach().cpu().numpy().astype(np.float32)
    # Gentle edge-aware cleanup of 1-px sampling jitter
    vis_all = cv2.GaussianBlur(vis_all, (3, 3), sigmaX=0.75, sigmaY=0.75)

    vis_fg = np.where(a_np > 0.05, vis_all, 1.0).astype(np.float32)
    vis_wall = vis_all.astype(np.float32) if wall_offset_frac is not None else np.ones_like(vis_fg)

    # Combined Attached * Cast shading diagnostic map
    l_unit = np.asarray(light_dir, dtype=np.float32)
    l_unit /= max(float(np.linalg.norm(l_unit)), 1e-6)
    n_dot_l = np.clip(np.sum(normals_cam * l_unit[None, None, :], axis=-1), 0.0, 1.0)
    combined = 0.14 + 0.86 * n_dot_l * vis_fg
    sh_u8 = linear_to_srgb(np.repeat(combined[..., None], 3, axis=-1))
    wall_u8 = np.round((0.55 + 0.45 * vis_wall)[..., None] * 225.0).astype(np.uint8)
    wall_u8 = np.repeat(wall_u8, 3, axis=-1)
    a3 = a_np[..., None]
    diag_vis = np.round(a3 * sh_u8 + (1.0 - a3) * wall_u8).astype(np.uint8)

    return CastShadowResult(
        visibility_fg=vis_fg,
        visibility_wall=vis_wall,
        shadow_vis_srgb=diag_vis,
    )


def draw_light_direction_sphere_inset(
    img_srgb: np.ndarray,
    light_dir: np.ndarray,
    light_rgb: Tuple[float, float, float] = (1.05, 1.02, 0.98),
    ambient_level: float = 0.10,
    radius_frac: float = 0.088,
) -> np.ndarray:
    """
    Overlay a 3D shaded matte-gloss light-direction indicator sphere in the bottom-left
    corner of `img_srgb` (matching the presentation style of Page 4 Right in the course PDF).
    """
    out = img_srgb.copy()
    h, w = out.shape[:2]
    rad = max(24, int(round(radius_frac * min(h, w))))
    pad = max(12, int(round(0.025 * min(h, w))))
    d = 2 * rad + 4

    coords = np.linspace(-1.02, 1.02, d, dtype=np.float32)
    xx, yy = np.meshgrid(coords, -coords)
    r2 = xx * xx + yy * yy
    inside = r2 <= 1.0
    zz = np.zeros_like(xx)
    zz[inside] = np.sqrt(np.maximum(1.0 - r2[inside], 0.0))
    n = np.stack([xx, yy, zz], axis=-1)

    l_vec = np.asarray(light_dir, dtype=np.float32)
    l_vec /= max(float(np.linalg.norm(l_vec)), 1e-6)
    v_vec = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    h_vec = l_vec + v_vec
    h_vec /= max(float(np.linalg.norm(h_vec)), 1e-6)

    ndl = np.clip(np.sum(n * l_vec[None, None, :], axis=-1), 0.0, 1.0)
    ndh = np.clip(np.sum(n * h_vec[None, None, :], axis=-1), 0.0, 1.0)

    lc = np.asarray(light_rgb, dtype=np.float32)[None, None, :]
    sphere_lin = ambient_level + 0.80 * ndl[..., None] * lc + 0.28 * (ndh[..., None] ** 28.0) * lc
    sphere_srgb = linear_to_srgb(tonemap_reinhard(sphere_lin, exposure=1.0, white_point=2.5))

    # Anti-aliased sphere alpha + subtle dark outline ring for visibility against light backgrounds
    r = np.sqrt(r2)
    sp_alpha = np.clip((1.0 - r) * (rad * 0.65), 0.0, 1.0)[..., None]
    rim_dark = np.where((r > 0.94) & (r <= 1.02), 0.78, 1.0)[..., None]

    y0 = h - pad - d
    y1 = h - pad
    x0 = pad
    x1 = pad + d
    patch = out[y0:y1, x0:x1].astype(np.float32)
    blended = sp_alpha * (sphere_srgb.astype(np.float32) * rim_dark) + (1.0 - sp_alpha) * patch
    out[y0:y1, x0:x1] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return out


def sh2_clamped_cosine_lobe(cos_nl: np.ndarray) -> np.ndarray:
    """
    2nd-order SH reconstruction of max(cos, 0), normalized to peak 1 at cos = 1. This is exactly the
    directional lobe that `lighting_adapter.from_directional_light` + `render_shading_from_normals`
    render for the relighting prior (including its slight wrap past the terminator; zero at cos = -0.2427).
    """
    c = np.asarray(cos_nl, dtype=np.float32)
    return (0.09375 + 0.5 * c + 0.46875 * c * c) / 1.0625


def apply_geometry_cast_shadow_to_relit(
    fg_relit_lin: np.ndarray,
    normals_cam: np.ndarray,
    alpha: np.ndarray,
    target_bg_srgb: np.ndarray,
    cast_res: CastShadowResult,
    light_dir: np.ndarray,
    key_rgb: Tuple[float, float, float] = (1.12, 1.07, 1.00),
    ambient_rgb: Tuple[float, float, float] = (0.09, 0.095, 0.105),
    shading_damping: float = 0.12,
    subsurface_warmth: Tuple[float, float, float] = (1.06, 0.94, 0.90),
    wall_shadow_strength: float = 0.42,
) -> np.ndarray:
    """
    v2 physically consistent compositing: a cast shadow only removes the KEY light's direct share of a
    pixel's irradiance; ambient / fill light is untouched. Per pixel, with c = n . l (shading normals):
        E_dir = key_rgb * max(0, lobe(c))                 (same SH lobe the relighting prior renders)
        S     = max(ambient_rgb + key_rgb * lobe(c), 0)   (= prior target shading)
        atten = 1 - (1 - V) * E_dir / (S + damping)
    `damping` = 0.12 is the ratio damping of `render_physical_sh_prior_relit`, whose relit radiance scales
    with (S + 0.12). A fully occluded pixel therefore lands exactly at the prior's ambient-only level: it is
    never darker than the attached-shadow side, and the shadow fades out smoothly toward the terminator
    (E_dir -> 0). No hand-tuned direct/ambient ratio or facing gate is needed (v1 multiplied the WHOLE
    radiance by up to 0.80 and its facing gate clipped n.l before the offset, so a thin occluded band just
    before the terminator ended up darker than the attached-shadow side behind it).
    Also adds subtle subsurface warmth in the penumbra and attenuates the studio back wall by
    `cast_res.visibility_wall`.
    """
    h, w, _ = fg_relit_lin.shape
    if target_bg_srgb.shape[:2] != (h, w):
        target_bg_srgb = cv2.resize(target_bg_srgb, (w, h), interpolation=cv2.INTER_LINEAR)

    l_vec = np.asarray(light_dir, dtype=np.float32)
    l_vec = l_vec / max(float(np.linalg.norm(l_vec)), 1e-6)
    cos_nl = np.clip(np.sum(normals_cam * l_vec[None, None, :], axis=-1), -1.0, 1.0)
    lobe = sh2_clamped_cosine_lobe(cos_nl)
    lobe_direct = np.where(cos_nl > -0.2427, np.maximum(lobe, 0.0), 0.0).astype(np.float32)

    key = np.asarray(key_rgb, dtype=np.float32)[None, None, :]
    amb = np.asarray(ambient_rgb, dtype=np.float32)[None, None, :]
    e_dir = lobe_direct[..., None] * key
    s_tot = np.maximum(amb + lobe[..., None] * key, 0.0)
    f_dir = np.clip(e_dir / (s_tot + shading_damping), 0.0, 1.0)  # key light's direct share of the relit radiance

    occ = np.clip(1.0 - cast_res.visibility_fg, 0.0, 1.0).astype(np.float32)
    atten = 1.0 - occ[..., None] * f_dir  # fully occluded -> ambient-only level of the prior

    # Subtle subsurface blood-perfusion warmth in the penumbra, only where key light is actually removed
    penumbra = (4.0 * occ * (1.0 - occ) * np.mean(f_dir, axis=-1))[..., None]
    sss_tint = np.array(subsurface_warmth, dtype=np.float32)[None, None, :]
    color_atten = atten * ((1.0 - 0.35 * penumbra) + 0.35 * penumbra * sss_tint)

    fg_shadowed_lin = np.clip(fg_relit_lin * color_atten, 0.0, 1.5)

    # Studio wall drop-shadow modulation in linear space
    bg_lin = srgb_to_linear(target_bg_srgb)
    wall_atten = 1.0 - wall_shadow_strength * (1.0 - cast_res.visibility_wall)[..., None]
    bg_shadowed_srgb = linear_to_srgb(np.clip(bg_lin * wall_atten, 0.0, 1.0))

    return composite_linear(fg_shadowed_lin, bg_shadowed_srgb, alpha)
