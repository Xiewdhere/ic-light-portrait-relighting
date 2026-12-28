"""Semantic diffuse recovery. Does not use any target image, test region or target direction."""
from pathlib import Path
import sys
import json
import cv2
import numpy as np
from PIL import Image
SRC=Path(__file__).resolve().parent
ROOT=SRC.parent
sys.path.insert(0,str(SRC))
from lighting_adapter import linear_to_srgb

CACHE=ROOT/'cache/stage6'
OUT=ROOT/'outputs/stage6_semantic'
LUMA=np.array([.2126,.7152,.0722],np.float32)


def ramp(t,lo,hi):
    s=np.clip((t-lo)/(hi-lo),0.,1.)
    return s*s*(3-2*s)


def blur(x,sigma):
    return cv2.GaussianBlur(x,(0,0),sigma)


def normblur(x,w,sigma):
    return blur(x*w,sigma)/np.maximum(blur(w,sigma),1e-5)


def prob_parts(sem,alpha):
    # Retain the high-resolution portrait silhouette, never substitute the coarse parser matte.
    sem=sem.astype(np.float32)
    skin=sem[...,2]+sem[...,3]
    inside=ramp(alpha,.12,.85)
    skin_weight=blur(ramp(skin,.19,.85)*(1-ramp(sem[...,4],.16,.72)),1.8)*inside
    cloth_weight=blur(ramp(sem[...,4],.18,.79),1.8)*inside*(1-skin_weight)
    return skin_weight,cloth_weight


def restore_skin(raw,alpha,sem):
    skin,_=prob_parts(sem,alpha)
    y=raw@LUMA
    # The donor and the receiver must both be semantic skin. Keep non-skin pixels exact.
    donor=(skin>.91)&(alpha>.97)&(y>.065)&(y<.54)&(raw[...,0]>1.04*raw[...,1])&(raw[...,1]>.8*raw[...,2])
    if donor.sum()<160:
        return raw.copy(),np.zeros_like(y)
    chroma=raw/np.maximum(y[...,None],.001)
    ref=np.median(chroma[donor],axis=0)
    ref/=ref@LUMA
    if ref[0]<1.04:
        return raw.copy(),np.zeros_like(y)
    dest=skin*ramp(sem[...,2]+sem[...,3],.6,.93)*(sem[...,4]<.12)
    desat=ramp((ref[0]-chroma[...,0])/max(ref[0]-1,.06),.12,.89)
    mask=dest*blur(desat*ramp(y,.52,.88),1.6)
    # Chromaticity only. Illumination is handled once, downstream.
    corrected=raw+(.72*mask)[...,None]*(ref*y[...,None]-raw)
    return corrected.astype(np.float32),mask


def robust_field(log_y,n,groups):
    """Remove group-wise intercepts before fitting shared old-light direction with Huber IRLS.
    This prevents 'white sleeve next to dark skin' from becoming a directional source.
    Coordinates regularize the wide gradients that normals alone cannot represent.
    """
    h,w=log_y.shape
    u=np.linspace(-1,1,w,dtype=np.float32)[None,:]+np.zeros_like(log_y)
    v=np.linspace(1,-1,h,dtype=np.float32)[:,None]+np.zeros_like(log_y)
    x,y,z=n.transpose(2,0,1)
    X=np.stack([x,y,x*z,y*z,x*y,u,v],axis=-1)
    features=[]; values=[]; weights=[]; centers=[]
    for mask in groups:
        m=(mask>.20)
        if m.sum()<160:
            centers.append(None); continue
        ii=np.flatnonzero(m)[::4]
        a=X.reshape(-1,7)[ii]; b=log_y.ravel()[ii]; wt=mask.ravel()[ii]
        # Trim dark facial features and specular outliers, but keep broad shaded regions.
        lo,hi=np.percentile(b,[6,96]); wt=wt*np.where((b<lo)|(b>hi),.10,1.)
        center=np.average(a,axis=0,weights=wt); centers.append(center)
        features.append(a-center); values.append(b-np.average(b,weights=wt))
        weights.append(wt/(wt.sum()**.55))
    if not values:
        return np.zeros_like(log_y),centers,np.zeros(7)
    A=np.concatenate(features); b=np.concatenate(values); weight=np.concatenate(weights)
    penalty=np.diag([.024,.06,.13,.15,.1,.045,.20])*weight.sum()
    beta=np.zeros(7)
    for _ in range(5):
        diff=A@beta-b
        robust=weight*np.minimum(1.,.33/np.maximum(np.abs(diff),1e-5))
        atw=A.T*robust
        beta=np.linalg.solve(atw@A+penalty,atw@b)
    return (X@beta.astype(np.float32)),centers,beta


def cloth_materials(rgb,cloth):
    # Hue/chroma separate printing, denim and exposed trim; luminance has lower weight.
    s=linear_to_srgb(rgb).astype(np.float32)/255.
    # A sunlit fold and a shadowed fold of a saturated dress can have very different Lab
    # lightness and chroma magnitude but similar hue. Use a soft circular hue embedding.
    hue,sat,val=cv2.split(cv2.cvtColor(s,cv2.COLOR_RGB2HSV))
    hue=np.deg2rad(hue)
    vivid=ramp(sat,.07,.59)*ramp(val,.06,.32)
    lab=np.stack([val*(43.-25.*vivid),30*vivid*np.cos(hue),30*vivid*np.sin(hue)],axis=-1)
    sel=np.flatnonzero(cloth>.65)[::6]
    if len(sel)<120: return [cloth]
    data=lab.reshape(-1,3)[sel]
    cv2.setRNGSeed(674)
    _,_,cs=cv2.kmeans(data,3,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,18,.2),2,cv2.KMEANS_PP_CENTERS)
    # Merge neighboring samples of the same material rather than calling light and dark folds different cloth.
    clusters=[]
    for c in cs:
        if all(np.linalg.norm(c-d)>18. for d in clusters): clusters.append(c)
    if len(clusters)==1: return [cloth]
    sq=np.stack([np.sum((lab-c)**2,axis=2) for c in clusters])
    prob=np.exp(-(sq-sq.min(axis=0))/(2*7.5**2)); prob/=prob.sum(axis=0)
    return [cloth*blur(r,2.) for r in prob]


def recover(raw,alpha,n,sem):
    restored,repair=restore_skin(raw,alpha,sem)
    skin,cloth=prob_parts(sem,alpha)
    face=ramp(sem[...,3],.14,.76)*skin
    body=skin-face
    y=restored@LUMA
    log_y=np.log(y+.007)
    basic=[face,body]+cloth_materials(restored,cloth)
    field,centers,beta=robust_field(log_y,n,basic)
    # A material's albedo is estimated separately from its lighting. Correct the broad bias
    # first; a second, bounded intra-material filter handles residual old hard shadows.
    total=np.zeros_like(y); support=np.zeros_like(y)
    for i,(part,center) in enumerate(zip(basic,centers)):
        if center is None: continue
        core=part>.45
        if core.sum()<120: continue
        directional=blur(field-float(center@beta),2.5)
        directional=np.clip(directional,-1.12,1.12)
        weight=part*ramp(y,.004,.052)
        if weight.sum()<80: continue
        residual=log_y-.85*directional
        pivot=np.median(residual[core])
        deviation=residual-pivot
        # Suppress contamination of local illumination by pupils, mouth, logos and seams.
        trust=weight*np.clip(1.05/np.maximum(abs(deviation),.01),.04,1.)**2
        coarse=normblur(deviation,trust,13.)
        fine=normblur(deviation,trust,3.)
        if i<2:
            # Re-estimate sharp low-frequency boundaries without reproducing local albedo edges.
            local=.52*coarse+.48*fine if i==1 else .8*coarse+.2*fine
            strength=.72 if i==0 else .78
            change=.85*directional+strength*np.clip(local,-.98,.98)
        else:
            # Cloth weave/prints must survive. Correct primarily broad, not seam-scale, variations.
            smooth=.78*coarse+.22*fine
            change=.80*directional+.65*np.clip(smooth,-1.15,1.15)
        limit=1.26 if i<2 else 1.10
        total+=part*np.clip(change,-limit,limit)
        support+=part
    mean=blur(total,2.2)/np.maximum(blur(support,2.2),.16)
    total=mean*blur(np.clip(support,0,1),2.2)
    # Keep a small fraction of fitted directional correction at material interfaces and on hair.
    total+=.35*np.clip(field,-.9,.9)*(1.-blur(np.clip(support,0,1),2.2))*alpha
    # Neutral illumination should not alter global exposure by more than a small fraction of a stop.
    if (alpha>.9).sum()>200:
        total-=np.clip(np.median(total[alpha>.9]),-.18,.18)
    total=np.clip(total,-1.28,1.28)
    albedo=restored*np.exp(-total[...,None])
    # Correct the low-frequency *colour* of strongly lifted/cut skin, not eyes, lip detail,
    # white clothes or hair. A pure scalar gain leaves warm shadow vs cool sunlight intact.
    clean=(skin>.91)&(y>.055)&(y<.72)&(restored[...,0]>restored[...,1])
    if clean.sum()>200:
        chroma=restored/np.maximum(y[...,None],.005)
        ref=np.median(chroma[clean],axis=0); ref/=ref@LUMA
        wt=skin*ramp(y,.02,.095)
        broad=np.stack([normblur(chroma[...,c],wt,8.) for c in range(3)],-1)
        blend=.70*ramp(np.abs(total),.06,.65)*ramp(wt,.45,.90)
        adj=np.clip(ref/np.maximum(broad,.16),.62,1.65)
        balanced=albedo*(1+blend[...,None]*(adj-1))
        albedo=balanced*((albedo@LUMA)/np.maximum(balanced@LUMA,1e-7))[...,None]
    # Compress in a hue-preserving way only above the display range.
    top=albedo.max(2,keepdims=True)
    albedo/=np.maximum(top,1.)
    assert np.isfinite(albedo).all()
    return albedo,restored,repair,total,beta


def main():
    cv2.setNumThreads(2); previews=[];stats={}
    for i in range(1,11):
        pid=f'B{i:02}'; d=OUT/pid
        with np.load(CACHE/f'{pid}_geo.npz',allow_pickle=False) as pack:
            raw,a,n=pack['raw'],pack['a'],pack['n']
        sem=np.load(CACHE/f'{pid}_sem.npy',allow_pickle=False).astype(np.float32)
        alb,restored,repair,field,beta=recover(raw,a,n,sem)
        np.save(CACHE/f'{pid}_alb.npy',alb)
        Image.fromarray(linear_to_srgb(restored)).save(d/'restored.png')
        Image.fromarray((repair*255).round().astype('uint8')).save(d/'repair_mask.png')
        def view(im): return linear_to_srgb(a[...,None]*im+(1-a[...,None])*.36)
        Image.fromarray(view(alb)).save(d/'neutral.png')
        preview=np.hstack([view(raw),view(alb)])
        crop=cv2.resize(preview,(384,288),interpolation=cv2.INTER_AREA)
        previews.append(crop)
        cl=(sem[...,4]>.65)&(a>.98)
        stats[pid]=dict(fit=beta.tolist(),max_cloth_tint=float(abs(restored-raw)[cl].max()) if cl.any() else None,
                        repair_count=int((repair>.03).sum()),ev_p10_p90=(np.percentile(-field[a>.95],[10,90])/np.log(2)).round(3).tolist())
        print(pid,stats[pid]['ev_p10_p90'],'cloth tint',stats[pid]['max_cloth_tint'])
    overview=np.vstack([np.hstack(previews[k:k+2]) for k in range(0,10,2)])
    Image.fromarray(overview).save(OUT/'neutral_preview.jpg',quality=94)
    (OUT/'fit.json').write_text(json.dumps(stats,indent=2,allow_nan=False))


if __name__=='__main__': main()
