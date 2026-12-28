"""
Module 2: Unified Multi-Modal Target Lighting Adapter
Supports three target lighting modalities for Portrait Relighting (DIP 2026 Project Q2):
  1. Equirectangular HDR/EXR environment maps (.exr / .hdr)
     - Solid-angle weighted 2nd-order Real Spherical Harmonics (9 basis x 3 RGB) integration
     - Arbitrary horizontal azimuth rotation (yaw_deg) for 360-degree relighting demos
     - Pinhole rectilinear background crop aligned with foreground lighting frame
     - Linear-HDR shallow-DOF bokeh defocus + ACES Filmic / Reinhard tone mapping
  2. Analytical Spherical Harmonics / Calibrated Directional Lights (e.g., POLAR OLAT +-36 deg)
  3. 2D LDR Background Images (inverse-gamma highlight expansion -> approximate directional SH)

Coordinate convention (Right-Handed Portrait Camera Space):
  +X : viewer's right (image column u increasing)
  +Y : viewer's up    (image row v decreasing)
  +Z : out of image toward camera (front nose normal = (0, 0, +1))
  Camera optical axis looks along -Z into the background wall behind the subject.
"""

from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np


# Orthonormal Real Spherical Harmonics constants (0 <= l <= 2)
_C0 = 0.5 * np.sqrt(1.0 / np.pi)          # l=0, m=0
_C1 = np.sqrt(3.0 / (4.0 * np.pi))        # l=1, m=-1,0,1
_C2_XY = 0.5 * np.sqrt(15.0 / np.pi)      # l=2, xy, yz, xz
_C2_Z2 = 0.25 * np.sqrt(5.0 / np.pi)      # l=2, 3z^2 - 1
_C2_X2Y2 = 0.25 * np.sqrt(15.0 / np.pi)   # l=2, x^2 - y^2

# Normalized Funk-Hecke Lambertian cosine-lobe multipliers (A_hat_l / pi)
# Under this convention, uniform unit radiance L(w) == 1 yields diffuse shading == 1.0.
_LAMBERT_BAND_FACTORS = np.array(
    [1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25, 0.25, 0.25],
    dtype=np.float64,
)


@dataclass
class TargetLightingCondition:
    """Unified lighting condition produced from HDR/EXR, SH/Directional, or 2D Background."""
    name: str
    source_type: Literal["hdr_env", "directional_sh", "ldr_bg"]
    radiance_sh: np.ndarray          # shape (3, 9) RGB radiance SH coefficients c_{k, i}
    irradiance_sh: np.ndarray        # shape (3, 9) RGB normalized diffuse irradiance SH (c * A_tilde)
    background_srgb: np.ndarray      # shape (H, W, 3) uint8 RGB background image
    background_bokeh_srgb: np.ndarray  # shape (H, W, 3) uint8 RGB optical-defocus background
    dominant_dir: np.ndarray         # shape (3,) unit vector (dx, dy, dz) in camera frame
    exposure_scale: float            # linear exposure calibration factor applied


def eval_sh_basis(dirs: np.ndarray) -> np.ndarray:
    """
    Evaluate 9 real orthonormal SH basis functions Y_0..Y_8 at unit directions `dirs`.
    Args:
        dirs: (..., 3) float array of unit vectors (x, y, z).
    Returns:
        basis: (..., 9) float64 array.
    """
    d = np.asarray(dirs, dtype=np.float64)
    x = d[..., 0]
    y = d[..., 1]
    z = d[..., 2]

    out = np.empty(d.shape[:-1] + (9,), dtype=np.float64)
    out[..., 0] = _C0
    out[..., 1] = _C1 * y
    out[..., 2] = _C1 * z
    out[..., 3] = _C1 * x
    out[..., 4] = _C2_XY * x * y
    out[..., 5] = _C2_XY * y * z
    out[..., 6] = _C2_Z2 * (3.0 * z * z - 1.0)
    out[..., 7] = _C2_XY * x * z
    out[..., 8] = _C2_X2Y2 * (x * x - y * y)
    return out


def equirect_grid_directions(height: int, width: int, yaw_deg: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build unit 3D direction vectors (H, W, 3) and pixel solid-angle weights dOmega (H, W)
    for an equirectangular panorama of shape (H, W).

    Mapping convention:
      - Row v in [0, H-1] -> polar zenith angle theta in (0, pi), +Y is zenith (theta=0).
      - Col u in [0, W-1] -> panorama longitude lam in (-pi, +pi).
      - At yaw_deg = 0:
          center of panorama (u = W/2, lam = 0) is (0, 0, -1), i.e., straight behind the subject
          along the camera's viewing direction (-Z);
          u = 3W/4 (lam = +pi/2) is (+1, 0, 0), right wall (+X);
          u = W/4  (lam = -pi/2) is (-1, 0, 0), left wall (-X);
          seam (lam = +-pi) is (0, 0, +1), behind the camera shining onto the front face (+Z).
    """
    dtheta = np.pi / float(height)
    dlam = (2.0 * np.pi) / float(width)

    theta = (np.arange(height, dtype=np.float64) + 0.5) * dtheta          # (H,)
    lam = (np.arange(width, dtype=np.float64) + 0.5) * dlam - np.pi        # (W,)
    phi0 = np.deg2rad(yaw_deg)

    sin_t = np.sin(theta)[:, None]   # (H, 1)
    cos_t = np.cos(theta)[:, None]   # (H, 1)
    rel_lam = (lam - phi0)[None, :]  # (1, W)

    wx = sin_t * np.sin(rel_lam)
    wy = np.broadcast_to(cos_t, (height, width))
    wz = -sin_t * np.cos(rel_lam)

    dirs = np.stack([wx, wy, wz], axis=-1)  # (H, W, 3)
    solid_angle = sin_t * dtheta * dlam     # (H, 1) broadcastable to (H, W)
    solid_angle = np.broadcast_to(solid_angle, (height, width)).copy()
    return dirs, solid_angle


def verify_sh_orthonormality(height: int = 256, width: int = 512) -> float:
    """Self-check: numerical inner product <Y_i, Y_j> on S^2 should equal Identity_9."""
    dirs, d_omega = equirect_grid_directions(height, width, yaw_deg=0.0)
    Y = eval_sh_basis(dirs)  # (H, W, 9)
    gram = np.einsum("hw,hwi,hwj->ij", d_omega, Y, Y)
    err = float(np.max(np.abs(gram - np.eye(9))))
    return err


def linear_to_srgb(img_lin: np.ndarray) -> np.ndarray:
    """Convert linear RGB [0, 1] float array to standard sRGB uint8 [0, 255]."""
    x = np.clip(img_lin, 0.0, 1.0)
    srgb = np.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def srgb_to_linear(img_srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB uint8 [0, 255] or float [0, 1] to linear RGB float32."""
    x = np.asarray(img_srgb, dtype=np.float32)
    if x.max() > 1.5 or img_srgb.dtype == np.uint8:
        x = x / 255.0
    x = np.clip(x, 0.0, 1.0)
    lin = np.where(
        x <= 0.04045,
        x / 12.92,
        np.power((x + 0.055) / 1.055, 2.4),
    )
    return lin.astype(np.float32)


def tonemap_aces(hdr_rgb: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Narkowicz ACES Filmic tone mapping curve (returns linear [0, 1] prior to sRGB encoding)."""
    x = np.maximum(hdr_rgb * exposure, 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = (x * (a * x + b)) / (x * (c * x + d) + e)
    return np.clip(mapped, 0.0, 1.0)


def tonemap_reinhard(hdr_rgb: np.ndarray, exposure: float = 1.0, white_point: float = 4.0) -> np.ndarray:
    """Extended Reinhard tone mapping operator in linear RGB."""
    x = np.maximum(hdr_rgb * exposure, 0.0)
    w2 = white_point * white_point
    mapped = (x * (1.0 + x / w2)) / (1.0 + x)
    return np.clip(mapped, 0.0, 1.0)


def load_hdr_rgb(path: str) -> np.ndarray:
    """Load .exr / .hdr equirectangular environment map as RGB float32."""
    bgr = cv2.imread(path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read HDR file: {path}")
    rgb = cv2.cvtColor(bgr.astype(np.float32), cv2.COLOR_BGR2RGB)
    return np.maximum(rgb, 0.0)


def project_equirect_to_perspective(
    hdr_rgb: np.ndarray,
    out_size: int = 768,
    fov_deg: float = 55.0,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
) -> np.ndarray:
    """
    Project equirectangular HDR environment map to a pinhole rectilinear camera view
    looking along -Z (with optional pitch_deg) consistent with `equirect_grid_directions`.
    Returns linear float32 RGB image of shape (out_size, out_size, 3).
    """
    h_pano, w_pano, _ = hdr_rgb.shape
    half_tan = np.tan(0.5 * np.deg2rad(fov_deg))

    # NDC pixel coordinates: x_ndc in [-1, 1] left->right, y_ndc in [1, -1] top->bottom
    xs = np.linspace(-1.0, 1.0, out_size, dtype=np.float64)
    ys = np.linspace(1.0, -1.0, out_size, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)

    rx = xx * half_tan
    ry = yy * half_tan
    rz = -np.ones_like(xx)

    if abs(pitch_deg) > 1e-6:
        p = np.deg2rad(pitch_deg)
        cp, sp = np.cos(p), np.sin(p)
        ry_new = cp * ry - sp * rz
        rz_new = sp * ry + cp * rz
        ry, rz = ry_new, rz_new

    norm = np.sqrt(rx * rx + ry * ry + rz * rz)
    wx, wy, wz = rx / norm, ry / norm, rz / norm

    # Inverse of equirect_grid_directions bijection:
    # wy = cos(theta), wx = sin(theta)*sin(lam - phi0), wz = -sin(theta)*cos(lam - phi0)
    theta = np.arccos(np.clip(wy, -1.0, 1.0))
    phi0 = np.deg2rad(yaw_deg)
    lam = np.arctan2(wx, -wz) + phi0
    # Wrap lam into [-pi, pi)
    lam = (lam + np.pi) % (2.0 * np.pi) - np.pi

    map_u = ((lam + np.pi) / (2.0 * np.pi)) * w_pano - 0.5
    map_v = (theta / np.pi) * h_pano - 0.5

    # Horizontal wrap-around for seamless panorama interpolation
    map_u = (map_u % w_pano).astype(np.float32)
    map_v = np.clip(map_v, 0.0, h_pano - 1.0).astype(np.float32)

    persp = cv2.remap(
        hdr_rgb,
        map_u,
        map_v,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )
    return persp


def render_shading_from_normals(
    normals: np.ndarray,
    irradiance_sh: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Evaluate linear RGB diffuse shading E(n) from camera-space surface normals `normals` (H, W, 3)
    and normalized diffuse irradiance SH coefficients `irradiance_sh` (3, 9).
    """
    basis = eval_sh_basis(normals)  # (H, W, 9)
    shading = np.einsum("hwi,ci->hwc", basis, irradiance_sh)
    shading = np.maximum(shading, 0.0).astype(np.float32)
    if valid_mask is not None:
        shading = shading * valid_mask[..., None].astype(np.float32)
    return shading


def render_diffuse_sphere_preview(
    irradiance_sh: np.ndarray,
    size: int = 256,
    bg_value: int = 245,
) -> np.ndarray:
    """
    Render a synthetic diffuse Lambertian white sphere lit by `irradiance_sh` (3, 9),
    returning an sRGB uint8 preview image of shape (size, size, 3).
    """
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float64)
    xx, yy = np.meshgrid(coords, -coords)  # +X right, +Y up
    r2 = xx * xx + yy * yy
    mask = r2 <= 1.0
    zz = np.zeros_like(xx)
    zz[mask] = np.sqrt(np.maximum(1.0 - r2[mask], 0.0))

    normals = np.stack([xx, yy, zz], axis=-1)
    shading_lin = render_shading_from_normals(normals, irradiance_sh, valid_mask=mask)
    shading_tonemapped = tonemap_reinhard(shading_lin, exposure=1.0, white_point=3.0)
    sphere_srgb = linear_to_srgb(shading_tonemapped)

    canvas = np.full((size, size, 3), bg_value, dtype=np.uint8)
    # Anti-aliased soft edge around r = 1
    r = np.sqrt(r2)
    alpha = np.clip((1.0 - r) * (size * 0.5), 0.0, 1.0)[..., None]
    canvas = np.round(alpha * sphere_srgb + (1.0 - alpha) * canvas).astype(np.uint8)
    return canvas


def _compute_dominant_direction(radiance_sh: np.ndarray) -> np.ndarray:
    """Extract dominant 3D illumination vector from l=1 SH band ( luminance-weighted )."""
    lum_weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    c_lum = lum_weights @ radiance_sh  # (9,)
    # Y_1 ~ y, Y_2 ~ z, Y_3 ~ x
    vec = np.array([c_lum[3], c_lum[1], c_lum[2]], dtype=np.float64)
    nrm = np.linalg.norm(vec)
    if nrm < 1e-8:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return vec / nrm


def from_hdr_environment(
    hdr_path: str,
    yaw_deg: float = 0.0,
    bg_size: int = 768,
    fov_deg: float = 55.0,
    target_front_mean: float = 0.62,
    soft_clamp_percentile: float = 99.8,
    tonemap: Literal["aces", "reinhard"] = "aces",
    bokeh_sigma: float = 3.0,
) -> TargetLightingCondition:
    """
    Build unified lighting condition from an equirectangular .exr / .hdr panorama.
    - Integrates 2nd-order RGB SH with gentle highlight compression only for extreme sun spikes
      to avoid 2nd-order SH Gibbs negative ringing while preserving full color & directionality.
    - Auto-calibrates linear exposure so front-facing diffuse albedo lands in natural exposure range.
    - Projects camera-aligned rectilinear background with optional linear-domain optical bokeh.
    """
    hdr_raw = load_hdr_rgb(hdr_path)
    h, w, _ = hdr_raw.shape

    # Gentle soft knee on ultra-tiny >99.8% sun/filament spikes for stable l=2 SH projection
    lum = 0.2126 * hdr_raw[..., 0] + 0.7152 * hdr_raw[..., 1] + 0.0722 * hdr_raw[..., 2]
    knee = float(np.percentile(lum, soft_clamp_percentile))
    knee = max(knee, 2.0)
    scale_map = np.where(lum > knee, (knee + np.log1p(np.maximum(lum - knee, 0.0))) / np.maximum(lum, 1e-8), 1.0)
    hdr_for_sh = hdr_raw * scale_map[..., None]

    dirs, d_omega = equirect_grid_directions(h, w, yaw_deg=yaw_deg)
    Y = eval_sh_basis(dirs)  # (H, W, 9)

    # Integrate c_{k, i} = \int_{S^2} L_k(w) Y_i(w) dOmega
    rad_sh = np.einsum("hw,hwc,hwi->ci", d_omega, hdr_for_sh.astype(np.float64), Y)
    irr_sh = rad_sh * _LAMBERT_BAND_FACTORS[None, :]

    # Exposure calibration on frontal hemisphere so portrait skin isn't blown out or pitch black
    coords = np.linspace(-1.0, 1.0, 64)
    xx, yy = np.meshgrid(coords, -coords)
    mask = (xx * xx + yy * yy) <= 1.0
    zz = np.zeros_like(xx)
    zz[mask] = np.sqrt(np.maximum(1.0 - xx[mask] ** 2 - yy[mask] ** 2, 0.0))
    front_sh = render_shading_from_normals(np.stack([xx, yy, zz], axis=-1), irr_sh, valid_mask=mask)
    front_lum = (
        0.2126 * front_sh[..., 0] + 0.7152 * front_sh[..., 1] + 0.0722 * front_sh[..., 2]
    )[mask]
    mean_val = float(np.mean(front_lum))
    exp_scale = (target_front_mean / mean_val) if mean_val > 1e-6 else 1.0

    rad_sh *= exp_scale
    irr_sh *= exp_scale

    # Perspective background crop (uses full raw HDR dynamic range so bright windows/lamps bloom properly!)
    bg_hdr = project_equirect_to_perspective(hdr_raw, out_size=bg_size, fov_deg=fov_deg, yaw_deg=yaw_deg)
    bg_lum_med = float(np.median(0.2126 * bg_hdr[..., 0] + 0.7152 * bg_hdr[..., 1] + 0.0722 * bg_hdr[..., 2]))
    bg_exp = np.clip(0.24 / max(bg_lum_med, 1e-4), 0.15, 3.5)

    # Optical bokeh computed in LINEAR HDR domain before tone mapping
    if bokeh_sigma > 0:
        ksize = int(2 * round(3 * bokeh_sigma) + 1)
        bg_hdr_bokeh = cv2.GaussianBlur(bg_hdr, (ksize, ksize), sigmaX=bokeh_sigma, sigmaY=bokeh_sigma)
    else:
        bg_hdr_bokeh = bg_hdr

    tm_fn = tonemap_aces if tonemap == "aces" else tonemap_reinhard
    bg_srgb = linear_to_srgb(tm_fn(bg_hdr, exposure=bg_exp))
    bg_bokeh_srgb = linear_to_srgb(tm_fn(bg_hdr_bokeh, exposure=bg_exp))

    name = f"{os.path.splitext(os.path.basename(hdr_path))[0]}_yaw{int(round(yaw_deg)):+04d}"
    return TargetLightingCondition(
        name=name,
        source_type="hdr_env",
        radiance_sh=rad_sh,
        irradiance_sh=irr_sh,
        background_srgb=bg_srgb,
        background_bokeh_srgb=bg_bokeh_srgb,
        dominant_dir=_compute_dominant_direction(rad_sh),
        exposure_scale=float(exp_scale),
    )


def from_directional_light(
    elevation_deg: float,
    azimuth_deg: float,
    light_rgb: Tuple[float, float, float] = (1.15, 1.12, 1.08),
    ambient_rgb: Tuple[float, float, float] = (0.10, 0.10, 0.11),
    bg_size: int = 768,
    name: Optional[str] = None,
) -> TargetLightingCondition:
    """
    Construct calibrated single directional light + subtle ambient floor in 2nd-order SH.
    Directly matches POLAR calibrated single-light captures:
      - light-000083: elevation = 0 deg, azimuth = -36 deg (left directional light)
      - light-000088: elevation = 0 deg, azimuth = +36 deg (right directional light)
    Azimuth is measured in camera frame from +Z (front) toward +X (viewer's right):
      l = (cos(elev)*sin(azim), sin(elev), cos(elev)*cos(azim)).
    """
    el = np.deg2rad(elevation_deg)
    az = np.deg2rad(azimuth_deg)
    l_dir = np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], dtype=np.float64)
    l_dir /= np.linalg.norm(l_dir)

    # A directional delta light L(w) = I_0 * delta(w - l_dir) integrated with Y_i(w) gives I_0 * pi * Y_i(l_dir)
    # when normalized so max(n . l_dir, 0) peak equals I_0!
    # Check: sum_{i=0..8} A_tilde_i * (pi * Y_i(l)) * Y_i(l) = pi * [1/(4pi) + (2/3)*(3/(4pi)) + (1/4)*(5/(4pi))]
    #      = 0.25 + 0.50 + 0.3125 = 1.0625 ~ 1.0! We normalize by 1.0625 so peak diffuse shading == light_rgb.
    y_l = eval_sh_basis(l_dir)  # (9,)
    peak_norm = np.pi / 1.0625

    rad_sh = np.zeros((3, 9), dtype=np.float64)
    for c in range(3):
        rad_sh[c, :] = light_rgb[c] * peak_norm * y_l
        # Add isotropic ambient term L_amb -> c_0 += L_amb * 2 * sqrt(pi)
        rad_sh[c, 0] += ambient_rgb[c] * (2.0 * np.sqrt(np.pi))

    irr_sh = rad_sh * _LAMBERT_BAND_FACTORS[None, :]

    # Neutral dark studio backdrop matching Light-Stage captures
    bg = np.full((bg_size, bg_size, 3), 24, dtype=np.uint8)
    tag = name or f"dir_el{elevation_deg:+.0f}_az{azimuth_deg:+.0f}"
    return TargetLightingCondition(
        name=tag,
        source_type="directional_sh",
        radiance_sh=rad_sh,
        irradiance_sh=irr_sh,
        background_srgb=bg,
        background_bokeh_srgb=bg.copy(),
        dominant_dir=l_dir,
        exposure_scale=1.0,
    )


def from_ldr_background(
    bg_rgb_uint8: np.ndarray,
    out_size: int = 768,
    highlight_gamma: float = 2.6,
    name: str = "ldr_bg",
) -> TargetLightingCondition:
    """
    Estimate approximate 2nd-order RGB SH lighting from an arbitrary 2D LDR background image.
    Uses inverse-sRGB conversion + highlight expansion to recover directional ambient balance
    across upper/lower/left/right scene quadrants plus soft frontal fill.
    """
    bg_resized = cv2.resize(bg_rgb_uint8, (out_size, out_size), interpolation=cv2.INTER_AREA)
    bg_lin = srgb_to_linear(bg_resized)

    # Highlight boost for bright sky/window/lamp pixels in LDR image
    lum = 0.2126 * bg_lin[..., 0] + 0.7152 * bg_lin[..., 1] + 0.0722 * bg_lin[..., 2]
    boost = 1.0 + 3.0 * np.power(np.clip((lum - 0.65) / 0.35, 0.0, 1.0), highlight_gamma)
    bg_hdr_est = bg_lin * boost[..., None]

    # Map 2D background onto broad hemispherical surround + soft frontal fill
    h, w = out_size, out_size
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float64)
    ys = np.linspace(1.0, -1.0, h, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)
    # Wrap horizontally to [-pi*0.75, +pi*0.75] around front/side hemisphere so left lamps light left cheek
    az = xx * (0.65 * np.pi)
    el = yy * (0.42 * np.pi)
    dirs = np.stack([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], axis=-1)
    weights = np.cos(el) * ((1.3 * np.pi / w) * (0.84 * np.pi / h))

    Y = eval_sh_basis(dirs)
    rad_sh = np.einsum("hw,hwc,hwi->ci", weights, bg_hdr_est.astype(np.float64), Y)
    # Add gentle neutral-tinted scene ambient fill from mean background color
    mean_rgb = np.mean(bg_lin, axis=(0, 1))
    rad_sh[:, 0] += (0.35 * mean_rgb + 0.15) * (2.0 * np.sqrt(np.pi))
    irr_sh = rad_sh * _LAMBERT_BAND_FACTORS[None, :]

    # Exposure normalize
    front_n = np.array([[[0.0, 0.0, 1.0]]])
    front_val = float(np.mean(render_shading_from_normals(front_n, irr_sh)))
    scale = 0.65 / max(front_val, 1e-4)
    rad_sh *= scale
    irr_sh *= scale

    bg_bokeh_lin = cv2.GaussianBlur(bg_lin, (19, 19), sigmaX=3.0, sigmaY=3.0)
    return TargetLightingCondition(
        name=name,
        source_type="ldr_bg",
        radiance_sh=rad_sh,
        irradiance_sh=irr_sh,
        background_srgb=bg_resized,
        background_bokeh_srgb=linear_to_srgb(bg_bokeh_lin),
        dominant_dir=_compute_dominant_direction(rad_sh),
        exposure_scale=float(scale),
    )
