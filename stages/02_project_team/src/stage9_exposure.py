"""Exposure compensation on linear, premultiplied S7 foregrounds. No GT or IDs."""
import numpy as np
from stage6_fit import LUMA, ramp
from stage7_render import geometry, separate
from lighting_adapter import render_shading_from_normals, srgb_to_linear, linear_to_srgb


def light_meter(rad):
    c = LUMA @ rad
    dc = float(c[0] / np.sqrt(4*np.pi))
    k = float(np.clip(np.linalg.norm(c[1:4]) / max(np.sqrt(3)*c[0], 1e-8), 0, 1))
    # For one directional source plus uniform fill this moment recovers the fill.
    # For many sources use it only as a conservative confidence indicator.
    return dc, k, dc*(1-k)


def meter(b, rad, irr):
    dc, k, ambient = light_meter(rad)
    alpha = b['a']
    face = (alpha > .98) & (b['face'] > .65)
    bg = alpha < .05
    info = dict(dc=dc, concentration=k, ambient_estimate=ambient, input_lift_ev=0.,
                incident_ev=0., fill=0.12, fill_weight=0.)
    if dc < 1.e-6:
        return np.zeros_like(alpha), info
    # Do not meter a new backdrop. Only the original image can indicate that
    # the portrait was taken against a much brighter area. Use upper midtones
    # rather than median skin brightness alone; no per-person whitening target.
    lift = 0.
    if face.sum() >= 400 and bg.sum() >= max(400, .03*bg.size):
        y = srgb_to_linear(b['rgb']) @ LUMA
        f = float(np.percentile(y[face], 80))
        back = float(np.percentile(y[bg], 65))
        gap = np.log2((back+.01)/(f+.01))
        lift = float(np.clip(.58*(gap-.50), 0., 1.25) * (1-ramp(f,.075,.26))
                     * ramp(back,.10,.32) * (1-ramp(k,.72,.90)) * ramp(dc,.12,.32))
        info.update(input_face_p80=f, input_background_p65=back, source_gap_ev=float(gap))
    # Match the energy scale of the HDR adapter, without dividing away the
    # strength of a dim, concentrated light. Keep diffuse HDR and LDR neutral.
    sparse = float(ramp(k, .60, .96) * (1-ramp(ambient, .045, .17)))
    incident = sparse * float(np.clip(np.log2(dc/.62), -1.5, 0.))
    info.update(input_lift_ev=lift, incident_ev=incident, fill_weight=sparse)
    ev = np.full_like(alpha, incident+lift, dtype=np.float32)
    if sparse > 0:
        normals, _ = geometry(b)
        s = render_shading_from_normals(normals, irr) @ LUMA
        # Change the relative fill in the broad envelope only. Cancel the
        # common exposure at a half-lit orientation; keep eye/lip texture.
        fill = max(.025, min(.12, ambient))
        pivot = ambient + 2*dc*k
        ratio = ((s+fill)/(s+.12))*((pivot+.12)/(pivot+fill))
        envelope = np.log2((s+fill)/(pivot+fill))
        ev += sparse*np.clip(np.log2(ratio)+.58*envelope, -1.60, .65)
        info['fill'] = float(fill)
    return ev, info


def apply_exposure(image, background, a, ev):
    if not np.isfinite(ev).all():
        raise ValueError('Non-finite exposure field')
    if not np.any(ev):
        return image.copy()
    premul = separate(image, background, a)
    inc = np.exp2(ev) - 1.
    # Roll off only positive gains; one scalar per pixel preserves hue even
    # next to saturated highlights. Do not move the displayed background.
    peak = premul.max(axis=2)
    room = np.maximum(.98*a-peak, 0.)
    pos = np.maximum(inc, 0.)
    delta = np.minimum(inc, 0.) + pos*room / np.maximum(room+pos*peak, 1.e-7)
    delta *= ramp(a, .08, .94)
    out = linear_to_srgb(srgb_to_linear(image) + premul*delta[..., None])
    out[a <= .08] = image[a <= .08]
    return out
