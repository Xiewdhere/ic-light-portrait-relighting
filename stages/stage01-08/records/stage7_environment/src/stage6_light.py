"""Real 2nd order SH. Channels RGB; terms [1,y,z,x,xy,yz,3z²-1,xz,x²-y²], normalized as lighting_adapter.
Inputs are alternatives. A separate backdrop may override the displayed background without changing SH.
"""
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageOps
from lighting_adapter import (TargetLightingCondition,from_hdr_environment,from_ldr_background,
    _compute_dominant_direction,_LAMBERT_BAND_FACTORS)


def fit(im,h,w):
    return np.array(ImageOps.fit(Image.fromarray(im),(w,h),method=Image.Resampling.LANCZOS))


def read_photo(path,h,w):
    with Image.open(path) as im:
        if im.format not in ('JPEG','PNG','WEBP') or im.width*im.height>40_000_000:
            raise ValueError('Use a JPG/PNG/WebP up to 40 MP')
        return fit(np.asarray(ImageOps.exif_transpose(im).convert('RGB')),h,w)


def read_sh(path,key=None):
    if Path(path).suffix.lower()=='.npy':
        if key not in ('radiance_sh','irradiance_sh'):
            raise ValueError('For NPY specify --sh-key radiance_sh or irradiance_sh')
        sh=np.load(path,allow_pickle=False)
    else:
        with np.load(path,allow_pickle=False) as pack:
            if key is None:
                key=next((k for k in ('radiance_sh','irradiance_sh') if k in pack),None)
            if not key or key not in pack or (not key.endswith('radiance_sh')):
                raise ValueError('Select --sh-key from '+str(pack.files))
            sh=pack[key]
    if sh.shape==(9,3): sh=sh.T
    if sh.shape!=(3,9) or sh.dtype.kind not in 'fiu' or not np.all(np.isfinite(sh)) or np.any(sh[:,0]<0):
        raise ValueError('Expected finite linear RGB SH, shape 3x9 or 9x3, nonnegative DC')
    sh=sh.astype(np.float64)
    if key.endswith('irradiance_sh'):
        return sh/_LAMBERT_BAND_FACTORS,sh
    return sh,sh*_LAMBERT_BAND_FACTORS


def light(h,w,*,photo=None,hdr=None,sh=None,sh_key=None,background=None,yaw=0.):
    if sum(x is not None for x in (photo,hdr,sh))!=1:
        raise ValueError('Specify exactly one of --photo, --hdr, --sh')
    if hdr is not None:
        c=from_hdr_environment(str(hdr),yaw_deg=yaw,bg_size=max(h,w),fov_deg=55.)
        bg=fit(c.background_bokeh_srgb,h,w)
    elif photo is not None:
        bg=read_photo(photo,h,w)
        # Integrate only the final field of view. Use its aspect for display, not the square estimate.
        c=from_ldr_background(bg,out_size=384,name=Path(photo).stem)
    else:
        rad,irr=read_sh(sh,sh_key)
        bg=np.full((h,w,3),185,np.uint8)
        c=TargetLightingCondition(Path(sh).stem,'directional_sh',rad,irr,bg,bg,_compute_dominant_direction(rad),1.)
    if background is not None: bg=read_photo(background,h,w)
    c.background_srgb=c.background_bokeh_srgb=bg
    return c


def key_fraction(c):
    # The first moment estimates how concentrated an environment is; uniform SH has no key.
    lum=np.array([.2126,.7152,.0722])@c.radiance_sh
    return float(np.clip(np.linalg.norm(lum[1:4])/(np.sqrt(3.)*max(lum[0],1.e-8)),0.,1.))


def examples(root):
    stage1=root/'outputs/stage1_lighting_preview'; hdr=root/'data/portrait-relighting-indoor-hdr'
    return {'photo':dict(photo=stage1/'pav_studio_03_2k_bg_bokeh_yaw0.png'),
            'hdr':dict(hdr=hdr/'blocky_photo_studio_2k.exr'),
            'sh':dict(sh=stage1/'poly_haven_studio_2k_sh_yaw0.npz',background=stage1/'poly_haven_studio_2k_bg_bokeh_yaw0.png')}
