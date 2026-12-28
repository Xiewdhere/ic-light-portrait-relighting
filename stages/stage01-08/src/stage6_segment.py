"""MediaPipe selfie_multiclass_256x256 (float32 v1), CPU-only, no downloads.
https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite
"""
from pathlib import Path
import hashlib
import zipfile
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'weights/mp_selfie_multiclass_v1/selfie.tflite'
SHA='c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0'
COLORS=np.array([[243,243,242],[66,57,78],[227,149,91],[253,211,157],[45,134,135],[125,149,191]],np.uint8)


def build():
    from tensorflow import lite
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest()==SHA
    with zipfile.ZipFile(MODEL) as f:
        assert f.read('labels.txt').decode().split()==['background','hair','body-skin','face-skin','clothes','others']
    model=lite.Interpreter(model_path=str(MODEL),num_threads=2)
    model.allocate_tensors()
    return model


def predict(model,rgb):
    h,w=rgb.shape[:2]
    side=max(h,w); x=(side-w)//2; y=(side-h)//2
    canvas=np.full((side,side,3),127,np.uint8); canvas[y:y+h,x:x+w]=rgb
    tx=cv2.resize(canvas,(256,256),interpolation=cv2.INTER_AREA).astype('float32')/127.5-1.
    predictions=[]
    for t in (tx,tx[:,::-1]):
        model.set_tensor(model.get_input_details()[0]['index'],np.ascontiguousarray(t[None]))
        model.invoke()
        p=model.get_tensor(model.get_output_details()[0]['index'])[0]
        if np.min(p)<0 or np.max(p)>1 or not np.allclose(p.sum(-1),1,atol=.002):
            p=np.exp(p-p.max(axis=-1,keepdims=True)); p/=p.sum(axis=-1,keepdims=True)
        predictions.append(p)
    mean=.5*(predictions[0]+predictions[1][:,::-1])
    return cv2.resize(mean,(side,side),interpolation=cv2.INTER_LINEAR)[y:y+h,x:x+w].copy()


def main():
    cv2.setNumThreads(2)
    model=build(); panels=[]
    for i in range(1,11):
        pid=f'B{i:02}'; d=ROOT/'outputs/stage5_body_generalization'/pid
        rgb=np.array(Image.open(d/'input.png')); a=np.array(Image.open(d/'alpha.png'))/255.
        p=predict(model,rgb)
        np.save(ROOT/'cache/stage6'/f'{pid}_sem.npy',p.astype(np.float16))
        lab=np.where(a>.5,p.argmax(2),0)
        vis=COLORS[lab]
        out=ROOT/'outputs/stage6_semantic'/pid;out.mkdir(exist_ok=True)
        Image.fromarray(vis).save(out/'parts.png')
        print(pid,'label pixels',np.bincount(lab.ravel(),minlength=6),'mean max',round(float(p.max(2)[a>.9].mean()),3))
        im=np.hstack([rgb,vis]); panels.append(cv2.resize(im,(352,264),interpolation=cv2.INTER_AREA))
    overview=np.vstack([np.hstack(panels[i:i+2]) for i in range(0,10,2)])
    Image.fromarray(overview).save(ROOT/'outputs/stage6_semantic/parts_preview.jpg',quality=93)


if __name__=='__main__': main()
