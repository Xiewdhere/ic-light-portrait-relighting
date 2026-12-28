"""Evaluation windows fixed on the input, before looking at S10 outputs.
These are diagnostics, not ground truth. They are never imported by rendering.
"""
import numpy as np
from stage7_check import lum

# Masks in 576x768 image space: within-material samples on the two sides
# of the old highlight. No logos/eyebrows in the measured strips.
WINDOWS={'069':{'forehead':((225,245,250,260),(225,216,250,229)),
                'cheek':((244,331,279,344),(244,362,279,375)),
                'chest':((347,635,368,648),(347,604,368,617))},
         '068':{'apron_upper':((213,483,230,505),(345,483,362,505)),
                'apron_lower':((387,750,426,763),(387,717,426,730))}}


def boxes(rgb,key):
    result={}; y=lum(rgb)
    def log(box):
        l,t,r,b=box;return np.log2(float(np.median(y[t:b,l:r]))+.005)
    for area,(lit,shade) in WINDOWS.get(key[:3],{}).items():result[area]=float(log(lit)-log(shade))
    return result
