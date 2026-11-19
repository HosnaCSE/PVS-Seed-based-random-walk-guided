#!/usr/bin/env python3
"""Independent, restartable stages for GitHub Actions. GT is never used in segmentation."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from segmentation_methods import frangi_in_bg, randomseed_pvs, improve_pvs, draw_slice, dice
import niftiio

ROOT=Path(__file__).resolve().parents[1]
IN=ROOT/'input'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
NAMES={'bg':'T2_HSRM_Bg_Refined_v1.nii.gz','frangi':'T2_Frangi_MeanStd_v1.nii.gz','randomseed':'T2_RandomSeed_PVS_v1.nii.gz','s3':'T2_PVS_S3_v1.nii.gz'}

def read(path,ref=None):
    im=niftiio.load(str(path))
    if ref is not None and not niftiio.same_grid(ref,im):
        raise ValueError(f'Grid mismatch: {path}')
    return im

def mask(path,ref): return read(path,ref)['data']>0

def save(key,arr,ref):
    niftiio.save_mask(str(OUT/NAMES[key]),arr,ref)
    print(f'Saved {NAMES[key]}: {int(arr.sum())} voxels',flush=True)

def run(stage,frangi_mode,slice_index):
    T=read(IN/'T2.nii.gz'); H=read(IN/'T2_HSRM_Bg_Refine_V1.nii.gz',T)
    t2=np.asarray(T['data'],np.float64); bg=H['data']>0
    if not 0<=slice_index<t2.shape[1]: raise ValueError('Slice index outside second dimension')
    if not bg.any(): raise ValueError('Empty BG mask')
    print('Stage:',stage,'MRI shape:',t2.shape,'slice:',slice_index,flush=True)
    if stage=='validate':
        for p in ('T2_Frangi_MeanStd.nii.gz','T2_PvsGT.nii.gz'):
            if (IN/p).exists(): read(IN/p,T)
        save('bg',bg,H)
    elif stage=='frangi':
        if frangi_mode=='reuse':
            f=IN/'T2_Frangi_MeanStd.nii.gz'
            if not f.exists(): raise FileNotFoundError(f)
            fr=mask(f,T)&bg
            print('Reusing uploaded Frangi mask (not recomputing filter)',flush=True)
        else:
            print('Computing full-volume 3D Frangi; can be slow and memory-intensive',flush=True)
            fr=frangi_in_bg(t2,bg.astype(np.float64))>0
        save('frangi',fr,T)
    elif stage=='randomseed':
        fr=mask(OUT/NAMES['frangi'],T)
        save('randomseed',randomseed_pvs(t2,bg,fr.astype(np.float64)),T)
    elif stage=='s3':
        fr=mask(OUT/NAMES['frangi'],T); rs=mask(OUT/NAMES['randomseed'],T)
        save('s3',improve_pvs(t2,bg,fr,rs),T)
    elif stage=='visualize':
        fr=mask(OUT/NAMES['frangi'],T); rs=mask(OUT/NAMES['randomseed'],T); s3=mask(OUT/NAMES['s3'],T)
        gtpath=IN/'T2_PvsGT.nii.gz'
        gt=mask(gtpath,T) if gtpath.exists() else None
        png=OUT/f'Slice_{slice_index}_Upright_Comparison.png'
        draw_slice(str(png),t2,bg,bg,fr,rs,s3,slice_index,gt)
        stats={'slice':slice_index,'axis':1,'frangi_voxels':int(fr[:,slice_index,:].sum()),'randomseed_voxels':int(rs[:,slice_index,:].sum()),'s3_voxels':int(s3[:,slice_index,:].sum())}
        if gt is not None:
            g=gt[:,slice_index,:]; p=s3[:,slice_index,:]
            stats.update(gt_voxels=int(g.sum()),overlap=int((g&p).sum()),dice=dice(g,p))
        (OUT/'slice_metrics.json').write_text(json.dumps(stats,indent=2)+'\n')
        print(stats,flush=True)
        print('Saved',png,flush=True)
    else: raise ValueError(stage)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['validate','frangi','randomseed','s3','visualize'])
    ap.add_argument('--frangi-mode',choices=['reuse','compute'],default='reuse')
    ap.add_argument('--slice',type=int,default=147)
    args=ap.parse_args()
    run(args.stage,args.frangi_mode,args.slice)
