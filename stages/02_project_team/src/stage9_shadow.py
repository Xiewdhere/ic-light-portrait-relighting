"""Compact-support shadow filter for front-facing 2.5D portrait heightfields."""
import numpy as np
import cv2
import torch
from torch.nn import functional as F
from geometry_cast_shadow import _build_cone_directions
from lighting_adapter import render_shading_from_normals, linear_to_srgb, srgb_to_linear
from stage6_fit import LUMA, ramp, normblur
from stage7_render import separate


def cone(k):
    # Low-order SH does not identify emitter size. Use a finite key for a
    # concentrated field and the original broad cone for diffuse environments.
    return float(7. - 4.5*ramp(k, .55, .95))


@torch.no_grad()
def visibility(z, a, direction, angle, device, rays=20, steps=56):
    """Return 1 for unblocked samples. Only a positive clearance can cast.

    Retain receiver-plane bias while the ray grazes its own surface. Release
    that bias when there is evidence of a free gap, not merely a long ray:
    a separate blocker beyond a gap need not rise above the tangent plane.
    Take maximum clearance response along each ray, then integrate the key.
    """
    h, w = a.shape
    if z.shape != a.shape or not (np.isfinite(z).all() and np.isfinite(a).all()):
        raise ValueError('Invalid geometry')
    if direction[2] < .08:
        return np.ones_like(a, dtype=np.float32)
    u = max(.5, min(h,w)/640.)
    foreground = (a > .35).astype('float32')
    sm = normblur(z.astype('float32'), foreground, 1.6*u)
    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)
    gx = tensor(cv2.Sobel(sm, cv2.CV_32F, 1, 0, scale=.125))
    gy = tensor(cv2.Sobel(sm, cv2.CV_32F, 0, 1, scale=.125))
    z0 = tensor(z)
    occ = tensor(np.where(a > .38, z*ramp(a,.28,.53), -1.e5))[None,None]
    ys, xs = torch.meshgrid(torch.arange(h,device=device,dtype=torch.float32),
                            torch.arange(w,device=device,dtype=torch.float32), indexing='ij')
    pts = torch.linspace(0,1,steps,device=device)**1.45
    distances = (1.6*u + (.36*min(h,w)-1.6*u)*pts).view(-1,1,1)
    directions = _build_cone_directions(direction, angle, rays)
    total = torch.zeros_like(z0)
    # Small batches keep the memory bounded even on 768 px square images.
    for dx,dy,dz in directions.tolist():
        steep = (gx*dx-gy*dy-dz).clamp_min(0.)
        air = torch.zeros_like(z0)
        deepest = torch.zeros_like(z0)
        for t in distances.split(8):
            x = (xs+t*dx)*(2./(w-1))-1.
            y = (ys-t*dy)*(2./(h-1))-1.
            valid = (x.abs() <= 1.) & (y.abs() <= 1.)
            grid = torch.stack([x,y], dim=-1).reshape(1,-1,w,2)
            surf = F.grid_sample(occ, grid, align_corners=True, padding_mode='border').view(-1,h,w)
            height = surf-z0-t*dz
            # Prefix evidence of free space between this receiver and a blocker.
            # No distance-only decay: it creates a dark stripe on convex cheeks.
            gap = ((-height-.20*u)/(.80*u)).clamp_(0.,1.)
            opened = torch.maximum(air, torch.cumsum(gap,dim=0).clamp_max_(1.))
            air = opened[-1].clone()
            clearance = height-steep*t*(1.-opened)-(.38*u+.006*t)
            # Unlike sigmoid, smoothstep is identically zero on a planar
            # unobstructed receiver. Width is in height-field pixels.
            response = (clearance/(1.20*u+.012*t)).clamp_(0.,1.)
            response = response*response*(3.-2.*response)
            deepest = torch.maximum(deepest, (response*valid).amax(0))
        total += deepest
    blocked = (total/len(directions)).cpu().numpy()
    mask = ramp(a,.34,.95)
    blocked = normblur(blocked,mask,max(.65,1.15*u))*mask
    return np.clip(1.-blocked,0.,1.).astype(np.float32)


def apply_shadow(nocast, bg, b, irr, direction, k, vis):
    # Apply once, after identity filtering. Smooth the direct-light fraction
    # without smearing the shadow itself back into unoccluded regions.
    a, n = b['a'], b['n']
    ndl = np.maximum(n @ direction.astype(np.float32), 0.)
    s = render_shading_from_normals(n,irr) @ LUMA
    share = np.minimum(.80, 1.40*k*ndl/(s+.16))
    share = normblur(share, a, 1.8)*ramp(ndl,0.,.18)
    # Skin can transmit light. Keep soft fill in a fully occluded region.
    share *= (1.-.16*b['skin'])
    shade = (1.-vis)*share
    fg = separate(nocast,bg,a)
    image = linear_to_srgb(srgb_to_linear(nocast)-fg*shade[...,None])
    image[shade==0] = nocast[shade==0]
    return image
