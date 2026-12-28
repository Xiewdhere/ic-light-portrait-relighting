"""Independent integrity audit and an explicit comparison against prior aggregate metrics."""
from pathlib import Path
import csv,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage8_common import *


def csv_rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def main():
    cv2.setNumThreads(2)
    hashes=json.loads((OUT/'prediction_hashes.json').read_text());hashes.update(json.loads((OUT/'extra_hashes.json').read_text()))
    assert len(hashes)==126
    rows=csv_rows(OUT/'per_image.csv');summary={r['method']:r for r in csv_rows(OUT/'by_method.csv')}
    assert len(rows)==len(hashes) and len({(r['pair'],r['method']) for r in rows})==len(rows)
    assert set(summary)==set(LABELS)|set(EXTRAS)
    for row in rows:
        v=row['method'];s=row['subject'];t=row['side'];tag=row['pair']
        root=(OUT/'extra'/tag if v in EXTRAS else folder(s,t))
        pred=root/(v+'.png');assert hashes[str(pred.relative_to(OUT))]==digest(pred)
        im=load(pred);assert im.shape==(750 if v in BASES else 768,)*2+(3,)
        assert row['gt_code']==SIDES[t][1] and str(tag)==f'{s}_{t}'
        if v in ('S7','S6'):
            name='custom_new.png' if v=='S7' else 'custom_old.png'
            assert np.array_equal(im,load(CACHE/'ref'/tag/name))
        for k in ('hist_psnr','hist_lpips','hist_ssim','raw_fg_psnr','arc_fixed','face_log_rms_ev','lr_error_ev'):
            assert np.isfinite(float(row[k]))
        assert abs(abs(float(row['gt_lr_ev'])-float(row['pred_lr_ev']))-float(row['lr_error_ev']))<1e-7
    for v,rec in summary.items():
        sub=[r for r in rows if r['method']==v];assert len(sub)==6
        for k in ('hist_psnr','hist_lpips','hist_ssim','arc_fixed','lr_error_ev','raw_fg_psnr'):
            assert abs(float(rec[k])-sum(float(r[k]) for r in sub)/6)<1e-6
    hist=csv_rows(ROOT/'outputs/stage3_final_ablation/stage3_ablation_table.csv')
    v2=csv_rows(ROOT/'outputs/stage4_bonus_cast_shadows_v2/bonus_metrics_table.csv')
    delta={}
    for i,r in enumerate(hist+[v2[-1]]):
        v=r.get('method_id','M5v2');ref=summary[v]
        fields={'hist_psnr':'polar_psnr_db','hist_ssim':'polar_ssim','hist_lpips':'polar_lpips','arc_fixed':'polar_arcface_canon' if i<4 else 'polar_arcface'}
        delta[v]={k:round(float(ref[k])-float(r[fields[k]]),7) for k in fields}
    print('DIFF_TO_ROUNDED_HISTORY',delta)
    paired=[]
    for s in SUBJECTS:
        for t in SIDES:
            img=resize(load(folder(s,t)/'S7.png')).astype(float)
            fg=load(OUT/'masks'/f'{s}_eval_alpha.png')[:,:,0]>127
            for v in ABLATIONS:
                other=resize(load(folder(s,t)/(v+'.png'))).astype(float)
                diff=abs(img-other)[fg]
                paired.append(dict(pair=f'{s}_{t}',removed=v,mean_abs_rgb8=round(float(diff.mean()),6),
                    p95_abs_rgb8=float(np.percentile(diff,95)),max_abs_rgb8=float(diff.max()),
                    changed_pixel_pct=round(float(100*np.mean(diff.max(axis=-1)>0)),4)))
    with (OUT/'pixel_effects.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(paired[0].keys()));w.writeheader();w.writerows(paired)
    write_json(OUT/'audit.json',dict(n_predictions=len(rows),n_methods=len(summary),subjects=SUBJECTS,
               six_pair_means_checked=True,stage6_stage7_pixel_equal_to_unmodified_reference=True,
               historical_difference_from_published_rounding=delta,
               zero_pixel_effect=[r for r in paired if r['max_abs_rgb8']==0]))
    print('AUDIT_OK',len(rows),'predictions',len(paired),'paired interventions')


if __name__=='__main__':main()
