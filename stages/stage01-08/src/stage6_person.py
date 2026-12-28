"""Prepare one new photo for the stage-6 CLI without the ten-case test harness."""
from pathlib import Path
import sys
from PIL import Image,ImageOps
import cv2
import numpy as np
from stage6_fit import ROOT,prob_parts,recover
from stage6_refine import refine


def load_subject(path):
    # Import the stage 5 compatibility bridge before loading the local matting model.
    import run_body_generalization as v2
    from stage6_segment import build,predict
    with Image.open(path) as im:
        if im.format not in ('JPEG','WEBP','PNG') or im.width*im.height>40_000_000:
            raise ValueError('Use a JPEG/PNG/WebP portrait up to 40 MP')
        im=ImageOps.exif_transpose(im).convert('RGB')
        h,w=im.height,im.width;s=768/max(h,w)
        if min(h,w)*s<200: raise ValueError('Extreme aspect ratio: crop loosely around the person first')
        rgb=np.array(im.resize((round(w*s),round(h*s)),Image.Resampling.LANCZOS))
    # TF Lite only: hide accelerators from TensorFlow before model creation, keeping PyTorch CUDA visible.
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    seg=predict(build(),rgb).astype(np.float16).astype(np.float32)
    matte=v2.PortraitMattingExtractor(weights_root=str(ROOT/'weights'))
    dec=v2.decontaminate_foreground(rgb,matte.extract_alpha(rgb)); a=dec.alpha
    del matte
    v2.release()
    if (a>.8).sum()<1000: raise ValueError('No reliable person found')
    normals=v2.PortraitNormalEstimator(torch_home=str(ROOT/'cache/torch'))
    n,_=normals.predict_normals(rgb,a)
    del normals
    v2.release()
    depth=v2.MonocularDepthExtractor(weights_dir=str(ROOT/'weights/Depth-Anything-V2-Base-hf'))
    z=v2.build_fused_portrait_heightfield(n,depth.predict_relative_relief(rgb),a)
    del depth
    v2.release()
    alb=recover(dec.fg_decontaminated_lin,a,n,seg)[0]
    skin,cloth=prob_parts(seg,a)
    return dict(rgb=rgb,a=a,n=n,z=z.height_px,seed=20260,alb=alb,skin=skin,cloth=cloth,face=seg[...,3],
                fine=refine(alb,seg,a,dec.fg_decontaminated_lin))
