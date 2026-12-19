"""
pipeline_model_2d3d.py | 2D public version of the BG-guided PVS pipeline + export from the 3D run

The methods are in pipeline_model.py (3D, unchanged) and are imported from there, so 2D and 3D use the same code.

Why this file exists: the MRI come from the Baby Connectome Project (BCP). We may use BCP for this research but may
not redistribute the 3D MRI (T2, BG, Frangi volumes). So:

  1. PRIVATE (with BCP access, 3D files in input/Month/<case>/):
         python pipeline_model_2d3d.py --export-2d
     runs the full 3D pipeline and writes input/Month/<case>/2d/: the figure slice of the T2, refined BG v1 and
     Frangi, and the 3D result on that slice for every stage (Ref3D_*). Only this 2d/ folder is made public.

  2. PUBLIC (only the 2d/ folders):
         python pipeline_model_2d3d.py                     # all cases
         python pipeline_model_2d3d.py --cases 03mon       # one case
     runs the same methods on the 2D slice alone and compares every stage with the prepared 3D result.
     The sample_1..4 notebooks show this step by step (2D run on top, 3D result below).

  3D run itself (BCP access): python pipeline_model.py   or   python pipeline_model_2d3d.py --mode 3d
"""
import io, sys, contextlib
from pathlib import Path

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

import pipeline_model as _pm
from pipeline_model import *                       # all methods, CASES, loaders, figure helpers (3D version)


# ---------- figure savers with a file-name label (the 2D arrays are X x 1 x Z, so the index is 0) ----------
def save_bg_crop_panels(t2, bg, pvs, S, zooms, out_dir, adj=None, show_bg_line=False, label=None, tag='',
                        panels=('T2', 'PVS')):
    """Slice_<label>_BGcrop_T2<tag>.png and Slice_<label>_BGcrop_PVS<tag>.png (no title, no border, 300 dpi).
    S indexes the 2nd dimension of the arrays; label (default S) is the slice number used in the file name."""
    label = S if label is None else label
    gray, pv, bgm, _ = bg_crop_arrays(t2, bg, pvs, S, adj)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    h_in = CROP_PNG_WIDTH_IN * gray.shape[0] * zooms[0] / (gray.shape[1] * zooms[2])
    paths = []
    for name, kw in (('T2', {}), ('PVS', dict(pvs=pv, bgm=bgm if show_bg_line else None))):
        if name not in panels:
            continue
        fig = plt.figure(figsize=(CROP_PNG_WIDTH_IN, h_in))
        ax = fig.add_axes([0, 0, 1, 1]); draw_crop(ax, gray, **kw)
        p = out_dir / f'Slice_{label}_BGcrop_{name}{tag}.png'
        fig.savefig(p, dpi=CROP_DPI, facecolor='black'); plt.close(fig)
        paths.append(p)
    return gray.shape, paths


def save_full_slice(t2, bg, pvs, S, out_dir, margin=4, label=None, tag=''):
    """Full slice, background outside the head black, final PVS red + BG boundary yellow."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    tmp = _pm.save_full_slice(t2, bg, pvs, S, out_dir, margin)
    p = out_dir / f'Slice_{S if label is None else label}_Final_FullSlice{tag}.png'
    if tmp != p:
        tmp.replace(p)
    return p


# =====================================================================================
# ALL STAGES (shared by the 3D and the 2D run)
# =====================================================================================
STAGES = ('bg', 'fr', 'rs1', 'rs2', 'rs', 's3_rules', 's3')
STAGE_NAMES = dict(bg='BG_corrected', fr='Frangi', rs1='RandomSeed_step1', rs2='RandomSeed_step2',
                   rs='RandomSeed_step3', s3_rules='S3_rules', s3='S3_final')


def run_stages(t2, bg_v1, fr_in, zooms, bg_boundary_fix=True, frangi_mode='reuse'):
    """Runs every stage on a 3D volume (or on one slice stored as X x 1 x Z) and returns all of them.
    fr_in = input Frangi mask (used when frangi_mode = 'reuse')."""
    if bg_boundary_fix:
        bg, n_rm, n_add = correct_bg_boundary(t2, bg_v1, zooms)
    else:
        bg, n_rm, n_add = bg_v1.copy(), 0, 0
    if frangi_mode == 'reuse':
        fr = (np.asarray(fr_in) > 0) & bg
    else:
        fr = frangi_in_bg(t2, bg.astype(np.float64)) > 0
    mask = binarize(bg.astype(np.float64))
    seed = binarize(fr.astype(np.float64)) & mask
    out = sys.stdout if _pm.VERBOSE_RANDOMSEED else io.StringIO()
    with contextlib.redirect_stdout(out):
        print('Step 1: false-positive removal'); rs1 = remove_fp(seed, t2, mask)
        print('Step 2: neighbourhood recovery'); rs2 = recover_tp_neighborhood(rs1, t2, mask, search_radius=3)
        print('Step 3: boundary dot-like recovery')
        rs = recover_boundary_dotlike(rs2, t2, mask, rs1, boundary_depth=3, search_radius=5, max_component_size=6)
    case = S3Case(t2, bg, fr, rs)
    s3_rules = run_s3_rules(case)
    s3 = grow_bright(case, s3_rules) & case.bg
    return dict(bg_v1=bg_v1, bg=bg, n_rm=n_rm, n_add=n_add, fr=fr, seed=seed, rs1=rs1, rs2=rs2, rs=rs,
                s3_rules=s3_rules, s3=s3, s3_p99=float(case.p99), csf=case.csf)


# =====================================================================================
# 2D: the public data. One slice per case, stored as X x 1 x Z NIfTI (same voxel grid and world
# coordinates as the 3D volume), plus the 3D pipeline's result on that slice for every stage.
# =====================================================================================
SLICE_DIR = '2d'


def slice_paths(case):
    d = INPUT_ROOT / case / SLICE_DIR
    return dict(dir=d, t2=d / 'T2_slice.nii.gz', bg=d / 'T2_HSRM_Bg_Refine_V1_slice.nii.gz',
                frangi=d / 'T2_Frangi_MeanStd_slice.nii.gz', pvs_gt=d / 'T2_PvsGT_slice.nii.gz',
                bg_gt=d / 'T2_BgGT_slice.nii.gz', info=d / 'slice_info.json',
                ref={k: d / f'Ref3D_{v}_slice.nii.gz' for k, v in STAGE_NAMES.items()},
                results=RESULTS_ROOT / case)


def _slice_nifti(data3d, img, S, dtype=None):
    """[:, S:S+1, :] of a volume as a NIfTI with the same voxel size and world position."""
    d = np.asarray(data3d)[:, S:S + 1, :]
    if dtype is not None:
        d = d.astype(dtype)
    aff = img.affine.copy(); aff[:3, 3] = img.affine[:3, :3] @ np.array([0, S, 0]) + img.affine[:3, 3]
    h = img.header.copy(); h.set_data_dtype(d.dtype)
    return nib.Nifti1Image(d, aff, h)


def export_2d(case, slice_=None):
    """Runs the 3D pipeline on the full BCP volumes and writes input/Month/<case>/2d/:
    the 2D slice of every input file and the 3D result on that slice for every stage. Needs the 3D files."""
    import json
    res = run_case(case, slice_=slice_, save=False)              # 3D run of pipeline_model.py (final PVS etc.)
    T_img, t2, bg_v1, zooms = load_case(case)
    p = case_paths(case)
    fr_in = load(p['frangi'])[1]
    st = run_stages(t2, bg_v1, fr_in, zooms)                         # same 3D run, every stage kept
    assert all((st[k] == res[k]).all() for k in ('bg', 'fr', 'rs', 's3')), 'stage run differs from run_case'
    res.update(st)
    S, q = res['slice'], slice_paths(case)
    q['dir'].mkdir(parents=True, exist_ok=True)
    for key in ('t2', 'bg', 'frangi', 'pvs_gt', 'bg_gt'):
        if p[key].exists():
            img = nib.load(str(p[key]))
            nib.save(_slice_nifti(np.asanyarray(img.dataobj), img, S), str(q[key]))
    for k in STAGES:
        nib.save(_slice_nifti(res[k], res['T_img'], S, np.uint8), str(q['ref'][k]))
    info = dict(case=case, slice=S, slice_axis='2nd dimension [:, slice, :]', volume_shape=list(res['t2'].shape),
                voxel_mm=list(res['zooms']), source='BCP T2; 3D pipeline results on this slice saved as Ref3D_*',
                ref3d_voxels_on_slice={STAGE_NAMES[k]: int(res[k][:, S, :].sum()) for k in STAGES})
    q['info'].write_text(json.dumps(info, indent=2))
    print(f'[{case}] exported slice {S} -> {q["dir"]}')
    return q['dir']


def load_case_2d(case):
    """2D inputs (X x 1 x Z), the 3D reference for every stage and the optional GT, all on the figure slice."""
    import json
    q = slice_paths(case)
    for f in (q['t2'], q['bg'], q['frangi'], q['info']):
        assert f.exists(), f'missing 2D input file: {f}'
    info = json.loads(q['info'].read_text())
    T_img, t2 = load(q['t2']); t2 = np.asarray(t2, np.float64)
    bg_v1 = load(q['bg'])[1] > 0
    fr_in = load(q['frangi'])[1]
    zooms = tuple(float(z) for z in T_img.header.get_zooms()[:3])
    ref = {k: load(f)[1] > 0 for k, f in q['ref'].items() if f.exists()}
    gt = load(q['pvs_gt'])[1] > 0 if q['pvs_gt'].exists() else None
    bgt = load(q['bg_gt'])[1] > 0 if q['bg_gt'].exists() else None
    return dict(case=case, slice=int(info['slice']), info=info, T_img=T_img, t2=t2, bg_v1=bg_v1, fr_in=fr_in,
                zooms=zooms, ref=ref, gt=gt, bgt=bgt)


def run_case_2d(case, bg_boundary_fix=True, save=True):
    """Runs the pipeline on the 2D slice alone (Frangi = the input Frangi slice) and compares every stage
    with the 3D result on the same slice. Saves the masks, the full-slice figures and the BG-crop panels:
    3D result (the paper figure, no suffix) and 2D run (suffix _2Drun)."""
    cfg = CASES.get(case, {})
    d = load_case_2d(case)
    S, t2, zooms, ref = d['slice'], d['t2'], d['zooms'], d['ref']
    st = run_stages(t2, d['bg_v1'], d['fr_in'], zooms, bg_boundary_fix, 'reuse')
    print(f'[{case}] 2D | slice {S} | T2 slice {t2.shape} | voxel (mm) {zooms}')
    rows = []
    for k in STAGES:
        a, b = st[k], ref.get(k)
        rows.append((STAGE_NAMES[k], int(a.sum()), None if b is None else int(b.sum()),
                     None if b is None else dice(a, b)))
        print(f'[{case}]   {STAGE_NAMES[k]:18s} 2D run {int(a.sum()):5d} | 3D result {int(b.sum()) if b is not None else "-":>5} '
              f'| Dice 2D vs 3D {dice(a, b) if b is not None else float("nan"):.3f}')
    if d['gt'] is not None:
        g = d['gt']
        print(f'[{case}]   PVS Dice vs GT on this slice: 2D run {dice(g, st["s3"]):.3f} | 3D result {dice(g, ref["s3"]):.3f}')
    res = dict(d, stages=st, table=rows)
    if save:
        out = RESULTS_ROOT / case; out.mkdir(parents=True, exist_ok=True)
        for k in ('bg', 'fr', 'rs', 's3'):
            save_mask(st[k], f'2Drun_{STAGE_NAMES[k]}_slice.nii.gz', d['T_img'], out)
        adj = cfg.get('crop_adj')
        save_full_slice(t2, ref['bg'], ref['s3'], 0, out, label=S)                       # 3D result (paper)
        save_full_slice(t2, st['bg'], st['s3'], 0, out, label=S, tag='_2Drun')
        shape, _ = save_bg_crop_panels(t2, ref['bg'], ref['s3'], 0, zooms, out, adj, label=S)   # paper panels
        save_bg_crop_panels(t2, ref['bg'], st['s3'], 0, zooms, out, adj, label=S, tag='_2Drun', panels=('PVS',))
        print(f'[{case}]   BG crop {shape[0]} x {shape[1]} voxels -> saved to {out}')
    return res


# =====================================================================================
# DISPLAY (notebooks): 2D run next to the 3D result, same slice, same crop
# =====================================================================================
def show_rows(t2, rows, crop_mask, title=None, margin=12, row_labels=None):
    """t2 and masks are X x 1 x Z. rows = [[(title, [(mask, colour, 'fill'|'line'), ...]), ...], ...]."""
    m2 = np.asarray(crop_mask)[:, 0, :]
    r, c = np.where(m2)
    rs_ = slice(max(r.min() - margin, 0), r.max() + margin + 1)
    cs_ = slice(max(c.min() - margin, 0), c.max() + margin + 1)
    img = t2[:, 0, :]
    lo, hi = np.percentile(img, [1, 99.5])
    ncol = max(len(rw) for rw in rows)
    fig, axs = plt.subplots(len(rows), ncol, figsize=(5.0 * ncol, 5.0 * len(rows) + 0.4), squeeze=False)
    for i, rw in enumerate(rows):
        for j in range(ncol):
            ax = axs[i, j]; ax.axis('off')
            if j >= len(rw):
                continue
            t, layers = rw[j]
            ax.imshow(img[rs_, cs_], cmap='gray', vmin=lo, vmax=hi, origin='upper', interpolation='nearest')
            for m, col, kind in layers:
                mm = np.asarray(m[:, 0, :], bool)[rs_, cs_]
                if kind == 'line':
                    if mm.any():
                        ax.contour(mm.astype(float), [0.5], colors=[col], linewidths=1.4)
                else:
                    ov = np.zeros(mm.shape + (4,)); ov[mm] = (*plt.matplotlib.colors.to_rgb(col), 0.95)
                    ax.imshow(ov, origin='upper', interpolation='nearest')
            lab = (row_labels[i] + ' | ') if row_labels else ''
            ax.set_title(lab + t, fontsize=10)
    if title:
        fig.suptitle(title, fontsize=12)
    plt.tight_layout(); plt.show()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='BG-guided PVS segmentation for all cases')
    ap.add_argument('--cases', nargs='*', default=list(CASES), help='case folders in input/Month/')
    ap.add_argument('--mode', choices=['2d', '3d'], default='2d',
                    help='2d = public slice data (default); 3d = full BCP volumes (not public)')
    ap.add_argument('--export-2d', action='store_true',
                    help='run 3D and write input/Month/<case>/2d/ (needs the BCP volumes)')
    ap.add_argument('--frangi', choices=['reuse', 'compute'], default='reuse', help='3D mode only')
    ap.add_argument('--no-bg-fix', action='store_true')
    a = ap.parse_args(argv)
    for case in a.cases:
        if a.export_2d:
            export_2d(case)
        elif a.mode == '3d':
            run_case(case, bg_boundary_fix=not a.no_bg_fix, frangi_mode=a.frangi)   # 3D run of pipeline_model.py
        else:
            run_case_2d(case, bg_boundary_fix=not a.no_bg_fix)
        print()


if __name__ == '__main__':
    main()
