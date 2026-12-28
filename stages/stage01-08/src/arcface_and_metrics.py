"""
Quantitative Evaluation Suite for Portrait Relighting (DIP 2026 Project Q2):
  1. ArcFaceEvaluator:
     Pure ONNXRuntime implementation of InsightFace `buffalo_l`:
       - `det_10g.onnx` (SCRFD-10G 5-point facial landmark detector)
       - `w600k_r50.onnx` (ArcFace ResNet-50 WebFace600K 512-D face recognition)
     Computes both:
       - `id_sim_independent`: re-detects landmarks on relit image (measures geometric + texture drift)
       - `id_sim_canonical`  : reuses input's canonical 5-point warp (robust even under extreme darkroom half-shadow)
  2. Paired Ground-Truth Relighting Metrics (for POLAR Light-Stage benchmark):
     Exposure-aligned foreground PSNR (dB), SSIM, and LPIPS (AlexNet perceptual distance).
"""

from __future__ import annotations
import os
from typing import Optional, Tuple
import cv2
import lpips
import numpy as np
import onnxruntime as ort
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.transform import SimilarityTransform
import torch


# Standard InsightFace 112x112 5-point canonical target landmarks
_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class ArcFaceEvaluator:
    """Offline SCRFD-10G + ArcFace-R50 facial identity similarity evaluator."""

    def __init__(
        self,
        weights_dir: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'weights', 'buffalo_l'),
    ) -> None:
        det_path = os.path.join(weights_dir, "det_10g.onnx")
        rec_path = os.path.join(weights_dir, "w600k_r50.onnx")
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        providers = ["CPUExecutionProvider"]

        self.det_sess = ort.InferenceSession(det_path, sess_options=sess_opts, providers=providers)
        self.rec_sess = ort.InferenceSession(rec_path, sess_options=sess_opts, providers=providers)
        self.det_in_name = self.det_sess.get_inputs()[0].name
        self.rec_in_name = self.rec_sess.get_inputs()[0].name
        self.det_size = 640

    def _detect_5landmarks_single(self, rgb_uint8: np.ndarray, score_thresh: float = 0.35) -> Optional[np.ndarray]:
        """Single-scale SCRFD 5-landmark pass on `rgb_uint8`."""
        orig_h, orig_w = rgb_uint8.shape[:2]
        im_ratio = float(orig_h) / float(orig_w)
        if im_ratio > 1.0:
            new_h = self.det_size
            new_w = int(round(new_h / im_ratio))
        else:
            new_w = self.det_size
            new_h = int(round(new_w * im_ratio))

        det_scale = float(new_h) / float(orig_h)
        resized = cv2.resize(rgb_uint8, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        det_img = np.zeros((self.det_size, self.det_size, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = (det_img.astype(np.float32) - 127.5) / 128.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]  # (1, 3, 640, 640)
        outs = self.det_sess.run(None, {self.det_in_name: blob})

        # SCRFD-10G has fmc=3 strides [8, 16, 32], num_anchors=2
        strides = [8, 16, 32]
        fmc = 3
        best_score = -1.0
        best_kps = None
        img_cx, img_cy = orig_w * 0.5, orig_h * 0.5

        for idx, stride in enumerate(strides):
            scores = outs[idx].reshape(-1)
            bbox_preds = outs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = outs[idx + fmc * 2].reshape(-1, 10) * stride

            fh = self.det_size // stride
            fw = self.det_size // stride
            ay, ax = np.mgrid[:fh, :fw]
            centers = np.stack([ax, ay], axis=-1).astype(np.float32) * stride
            centers = np.repeat(centers.reshape(-1, 2), 2, axis=0)  # num_anchors = 2

            keep = np.where(scores >= score_thresh)[0]
            for k in keep:
                sc = float(scores[k])
                cx, cy = centers[k]
                x1 = (cx - bbox_preds[k, 0]) / det_scale
                y1 = (cy - bbox_preds[k, 1]) / det_scale
                x2 = (cx + bbox_preds[k, 2]) / det_scale
                y2 = (cy + bbox_preds[k, 3]) / det_scale
                area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                bcx, bcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                center_dist = np.hypot(bcx - img_cx, bcy - img_cy) / max(orig_w, orig_h)
                rank_val = sc * np.sqrt(max(area, 1.0)) * (1.2 - 0.5 * center_dist)
                if rank_val > best_score:
                    best_score = rank_val
                    kp = kps_preds[k].reshape(5, 2).copy()
                    kp[:, 0] = (cx + kp[:, 0]) / det_scale
                    kp[:, 1] = (cy + kp[:, 1]) / det_scale
                    best_kps = kp

        return best_kps

    def detect_5landmarks(self, rgb_uint8: np.ndarray, score_thresh: float = 0.30) -> Optional[np.ndarray]:
        """
        Multi-scale 5-landmark detection: tries direct scale first, then context-padded scale
        so close-up FFHQ portraits filling >80% of the frame always fall cleanly inside SCRFD's
        stride-32 receptive field.
        """
        kps = self._detect_5landmarks_single(rgb_uint8, score_thresh=score_thresh)
        if kps is not None:
            return kps
        h, w = rgb_uint8.shape[:2]
        pad = int(round(max(h, w) * 0.55))
        padded = cv2.copyMakeBorder(rgb_uint8, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(127, 127, 127))
        kps_pad = self._detect_5landmarks_single(padded, score_thresh=min(score_thresh, 0.25))
        if kps_pad is not None:
            return kps_pad - np.array([pad, pad], dtype=np.float32)
        return None

    @staticmethod
    def align_face_112(rgb_uint8: np.ndarray, kps_5: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        tform = SimilarityTransform()
        tform.estimate(kps_5, _ARCFACE_DST)
        M = tform.params[0:2, :]
        aligned = cv2.warpAffine(rgb_uint8, M, (112, 112), flags=cv2.INTER_LINEAR, borderValue=0)
        return aligned, M

    def extract_embedding_from_112(self, aligned_rgb_112: np.ndarray) -> np.ndarray:
        blob = (aligned_rgb_112.astype(np.float32) - 127.5) / 127.5
        blob = np.transpose(blob, (2, 0, 1))[None, ...]  # (1, 3, 112, 112)
        emb = self.rec_sess.run(None, {self.rec_in_name: blob})[0].reshape(-1).astype(np.float64)
        nrm = np.linalg.norm(emb)
        return emb / max(nrm, 1e-8)

    def compare_identity(self, ref_rgb: np.ndarray, relit_rgb: np.ndarray) -> Tuple[float, float]:
        """
        Return `(id_sim_independent, id_sim_canonical)` in [-1, 1] between `ref_rgb` and `relit_rgb`.
        """
        if relit_rgb.shape[:2] != ref_rgb.shape[:2]:
            relit_rgb = cv2.resize(relit_rgb, (ref_rgb.shape[1], ref_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

        kps_ref = self.detect_5landmarks(ref_rgb)
        if kps_ref is None:
            raise RuntimeError("Could not detect 5 landmarks on reference portrait")

        ref_112, M_ref = self.align_face_112(ref_rgb, kps_ref)
        emb_ref = self.extract_embedding_from_112(ref_112)

        # Canonical-aligned embedding (same spatial warp M_ref)
        relit_canon_112 = cv2.warpAffine(relit_rgb, M_ref, (112, 112), flags=cv2.INTER_LINEAR, borderValue=0)
        emb_canon = self.extract_embedding_from_112(relit_canon_112)
        sim_canon = float(np.dot(emb_ref, emb_canon))

        # Independently-detected landmarks embedding (penalizes UNet landmark shift + feature drift)
        kps_relit = self.detect_5landmarks(relit_rgb, score_thresh=0.25)
        if kps_relit is not None:
            relit_ind_112, _ = self.align_face_112(relit_rgb, kps_relit)
            emb_ind = self.extract_embedding_from_112(relit_ind_112)
            sim_ind = float(np.dot(emb_ref, emb_ind))
        else:
            sim_ind = sim_canon

        return sim_ind, sim_canon


class PerceptualMetricEvaluator:
    """Foreground-masked exposure-aligned PSNR, SSIM, and LPIPS evaluator."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.lpips_fn = lpips.LPIPS(net="alex").to(self.device).float().eval()

    @torch.no_grad()
    def evaluate_against_gt(
        self,
        pred_rgb: np.ndarray,
        gt_rgb: np.ndarray,
        alpha: np.ndarray,
    ) -> Tuple[float, float, float, np.ndarray]:
        if pred_rgb.shape[:2] != gt_rgb.shape[:2]:
            pred_rgb = cv2.resize(pred_rgb, (gt_rgb.shape[1], gt_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

        p_f = pred_rgb.astype(np.float32) / 255.0
        g_f = gt_rgb.astype(np.float32) / 255.0
        fg_mask = alpha > 0.5

        # Scalar exposure alignment on portrait foreground (standard OLAT relighting protocol)
        scale = float(np.sum(p_f[fg_mask] * g_f[fg_mask]) / max(float(np.sum(p_f[fg_mask] ** 2)), 1e-6))
        scale = float(np.clip(scale, 0.35, 2.80))
        p_aligned = np.clip(p_f * scale, 0.0, 1.0)

        a3 = np.clip(alpha.astype(np.float32), 0.0, 1.0)[..., None]
        p_eval = p_aligned * a3
        g_eval = g_f * a3

        psnr = float(peak_signal_noise_ratio(g_eval, p_eval, data_range=1.0))
        ssim = float(structural_similarity(g_eval, p_eval, channel_axis=-1, data_range=1.0))

        t_p = torch.from_numpy(p_eval * 2.0 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t_g = torch.from_numpy(g_eval * 2.0 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        lp = float(self.lpips_fn(t_p, t_g).item())

        aligned_uint8 = np.clip(np.round(p_eval * 255.0), 0, 255).astype(np.uint8)
        return psnr, ssim, lp, aligned_uint8
