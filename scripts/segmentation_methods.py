#!/usr/bin/env python3
"""T2 + HSRM BG -> Frangi -> RandomSeed -> S3 PVS -> upright slice 147 PNG.

Original RandomSeed/S3 functions are preserved from the supplied pipeline.
Uses supplied HSRM as the BG ROI. If already refined, preserves that mask.
The uploaded package lacks trained classifier files, so learned BG refinement is not included.
GT is optional and is used only for evaluation, never segmentation.
"""
import argparse
import contextlib
import io
import os
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import binary_erosion, label as cc_label
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS = np.finfo(np.float32).eps
VERBOSE_RANDOMSEED = False
WIN = 7
CSF_T = 1.19
CSF_MIN = 150
V3 = dict(CAND_T=0.8, CAND_DIST=2, THR=0.5, KEEP_P=0.8, PAD=12)
GROW = dict(T=1.05, MARGIN=0, ITERS=3)
K26 = np.ones((3, 3, 3))

def frangi_in_bg(m_data, mk_data):
    """Frangi filter (bright ridges), response masked to the BG, threshold mean + 1*STD inside the BG,
    morphological opening with ball(1). Returns uint8 0/1."""
    import warnings
    from skimage.filters import frangi
    import skimage.morphology as mp
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:                                                   # your original call
            frangi_3d = frangi(m_data, scale_range=(1, 2), scale_step=1, black_ridges=False)
        except TypeError:                                      # newer scikit-image without scale_range: same scale
            frangi_3d = frangi(m_data, sigmas=np.arange(1, 2, 1), black_ridges=False)
        frangi_3d[mk_data == 0] = 0
        roi_values = frangi_3d[mk_data > 0]
        if len(roi_values) == 0:
            return np.zeros_like(m_data, dtype=np.uint8)
        threshold = np.mean(roi_values) + (1 * np.std(roi_values))
        det_3d = (frangi_3d > threshold).astype(np.uint8)
        if hasattr(mp, "binary_opening"):
            det_3d = mp.binary_opening(det_3d, mp.ball(1)).astype(np.uint8)
        else:
            det_3d = mp.opening(det_3d.astype(bool), mp.ball(1)).astype(np.uint8)
    return det_3d

def binarize(data):
    return np.isfinite(data) & (data != 0)

def norm01(arr):
    lo, hi = arr.min(), arr.max()
    if hi - lo < EPS:
        return np.full_like(arr, 0.5, dtype=np.float32)
    return (arr - lo) / (hi - lo + EPS)

def get_local_features(voxels, t2, brain_mask, radius=1):
    dims = t2.shape
    ranks, zscores, diffs = [], [], []
    for x, y, z in voxels:
        x0,x1 = max(x-radius,0), min(x+radius+1,dims[0])
        y0,y1 = max(y-radius,0), min(y+radius+1,dims[1])
        z0,z1 = max(z-radius,0), min(z+radius+1,dims[2])
        pvals = t2[x0:x1,y0:y1,z0:z1][brain_mask[x0:x1,y0:y1,z0:z1]]
        v = t2[x,y,z]
        if pvals.size < 2:
            ranks.append(0.5); zscores.append(0.0); diffs.append(0.0)
            continue
        mu, sigma = pvals.mean(), pvals.std()
        ranks.append(np.mean(pvals <= v))
        zscores.append((v - mu) / (sigma + EPS))
        diffs.append(v - mu)
    return np.array(ranks), np.array(zscores), np.array(diffs)

def remove_fp(seed_mask, t2, brain_mask,
              thresh_quantile=0.25,
              max_iterations=10,
              convergence_fraction=0.05,
              phase2_zscore_trigger=1.2):
    mask = seed_mask.copy()
    print("  Phase 1 — AND logic:")
    for it in range(max_iterations):
        voxels = np.array(np.where(mask & brain_mask)).T
        n = len(voxels)
        if n < 3: break
        ranks, zscores, diffs = get_local_features(voxels, t2, brain_mask, radius=1)
        q1_rank = np.quantile(ranks,   thresh_quantile)
        q1_z    = np.quantile(zscores, thresh_quantile)
        q1_diff = np.quantile(diffs,   thresh_quantile)
        removed = 0
        for i, (x, y, z) in enumerate(voxels):
            if ranks[i] < q1_rank and zscores[i] < q1_z and diffs[i] < q1_diff:
                mask[x, y, z] = False
                removed += 1
        frac = removed / n
        print(f"    Iter {it+1}: {n} → removed {removed} ({100*frac:.1f}%)")
        if frac < convergence_fraction:
            print(f"    Converged.")
            break

    voxels = np.array(np.where(mask & brain_mask)).T
    if len(voxels) >= 3:
        _, zscores_check, _ = get_local_features(voxels, t2, brain_mask, radius=1)
        mean_z = np.mean(zscores_check)
        print(f"  Mean z-score: {mean_z:.4f}")
        if mean_z < phase2_zscore_trigger:
            print("  Phase 2 — Composite cleanup:")
            ranks, zscores, diffs = get_local_features(voxels, t2, brain_mask, radius=1)
            composite = (norm01(ranks) + norm01(zscores) + norm01(diffs)) / 3.0
            protect_thresh = np.quantile(composite, 0.75)
            remove_thresh  = np.quantile(composite, 0.25)
            removed = 0
            n = len(voxels)
            for i, (x, y, z) in enumerate(voxels):
                if composite[i] >= protect_thresh: continue
                if composite[i] < remove_thresh:
                    mask[x, y, z] = False
                    removed += 1
            print(f"    {n} → removed {removed} ({100*removed/n:.1f}%)")
    return mask

def recover_tp_neighborhood(cleaned_mask, t2, brain_mask, search_radius=3):
    dims = t2.shape
    all_coords = np.array(np.where(cleaned_mask & brain_mask)).T
    n = len(all_coords)
    if n == 0: return cleaned_mask
    ranks, zscores, _ = get_local_features(all_coords, t2, brain_mask, radius=1)
    t2_vals = np.array([t2[x,y,z] for x,y,z in all_coords])
    rank_thresh = np.quantile(ranks,   0.75)
    z_thresh    = np.quantile(zscores, 0.75)
    val_thresh  = np.quantile(t2_vals, 0.75)
    print(f"  {n} cleaned voxels | T2>={val_thresh:.2f} rank>={rank_thresh:.4f} z>={z_thresh:.4f}")
    recovered = cleaned_mask.copy()
    added = 0
    for tx, ty, tz in all_coords:
        for dx in range(-search_radius, search_radius+1):
            for dy in range(-search_radius, search_radius+1):
                for dz in range(-search_radius, search_radius+1):
                    nx,ny,nz = tx+dx, ty+dy, tz+dz
                    if not (0<=nx<dims[0] and 0<=ny<dims[1] and 0<=nz<dims[2]): continue
                    if not brain_mask[nx,ny,nz]: continue
                    if recovered[nx,ny,nz]: continue
                    v = t2[nx,ny,nz]
                    if v < val_thresh: continue
                    x0,x1 = max(nx-1,0), min(nx+2,dims[0])
                    y0,y1 = max(ny-1,0), min(ny+2,dims[1])
                    z0,z1 = max(nz-1,0), min(nz+2,dims[2])
                    pvals = t2[x0:x1,y0:y1,z0:z1][brain_mask[x0:x1,y0:y1,z0:z1]]
                    if pvals.size < 2: continue
                    rank = np.mean(pvals <= v)
                    z    = (v - pvals.mean()) / (pvals.std() + EPS)
                    if rank >= rank_thresh and z >= z_thresh:
                        recovered[nx,ny,nz] = True
                        added += 1
    print(f"  Neighborhood recovery added: {added} voxels")
    return recovered

def recover_boundary_dotlike(current_mask, t2, brain_mask, cleaned_mask,
                              boundary_depth=3, search_radius=5,
                              max_component_size=6):
    dims = t2.shape
    eroded = brain_mask.copy()
    for _ in range(boundary_depth):
        eroded = binary_erosion(eroded)
    boundary_zone = brain_mask & ~eroded

    cleaned_coords = np.array(np.where(cleaned_mask & brain_mask)).T
    if len(cleaned_coords) == 0: return current_mask

    ranks_c, zscores_c, _ = get_local_features(cleaned_coords, t2, brain_mask, radius=1)
    t2_c = np.array([t2[x,y,z] for x,y,z in cleaned_coords])

    val_thresh  = np.quantile(t2_c,      0.75)  # strict T2
    rank_thresh = np.quantile(ranks_c,   0.25)  # relaxed rank for boundary
    z_thresh    = 0.0

    near_cleaned = np.zeros(dims, dtype=bool)
    for tx, ty, tz in cleaned_coords:
        x0,x1 = max(tx-search_radius,0), min(tx+search_radius+1,dims[0])
        y0,y1 = max(ty-search_radius,0), min(ty+search_radius+1,dims[1])
        z0,z1 = max(tz-search_radius,0), min(tz+search_radius+1,dims[2])
        near_cleaned[x0:x1, y0:y1, z0:z1] = True

    search_zone = boundary_zone & near_cleaned & ~current_mask
    print(f"  Boundary dot detector | T2>={val_thresh:.2f} rank>={rank_thresh:.4f} "
          f"z>={z_thresh:.1f} size<={max_component_size}")

    candidate_mask = np.zeros(dims, dtype=bool)
    for x, y, z in np.array(np.where(search_zone)).T:
        v = t2[x,y,z]
        if v < val_thresh: continue
        x0,x1 = max(x-1,0), min(x+2,dims[0])
        y0,y1 = max(y-1,0), min(y+2,dims[1])
        z0,z1 = max(z-1,0), min(z+2,dims[2])
        pvals = t2[x0:x1,y0:y1,z0:z1][brain_mask[x0:x1,y0:y1,z0:z1]]
        if pvals.size < 2: continue
        rank = np.mean(pvals <= v)
        z_s  = (v - pvals.mean()) / (pvals.std() + EPS)
        if rank >= rank_thresh and z_s >= z_thresh:
            candidate_mask[x,y,z] = True

    labeled, n_comp = cc_label(candidate_mask)
    recovered = current_mask.copy()
    kept_voxels = 0
    kept_comps  = 0
    for i in range(1, n_comp+1):
        comp_size = int(np.sum(labeled == i))
        if comp_size <= max_component_size:
            recovered[labeled == i] = True
            kept_comps  += 1
            kept_voxels += comp_size

    print(f"  Candidates: {candidate_mask.sum()}  Components: {n_comp}  "
          f"Kept dots (<= {max_component_size}): {kept_comps} / {kept_voxels} voxels")
    return recovered

def randomseed_pvs(t2, bg, frangi_seed):
    """Your RandomSeed steps 1-3 with `bg` as the mask and `frangi_seed` as the seed. Returns bool array."""
    mask_data = binarize(bg.astype(np.float64))
    seed_data = binarize(frangi_seed.astype(np.float64)) & mask_data
    out = sys.stdout if VERBOSE_RANDOMSEED else io.StringIO()
    with contextlib.redirect_stdout(out):
        cleaned = remove_fp(seed_data, t2, mask_data)
        recovered = recover_tp_neighborhood(cleaned, t2, mask_data, search_radius=3)
        final = recover_boundary_dotlike(recovered, t2, mask_data, cleaned,
                                         boundary_depth=3, search_radius=5, max_component_size=6)
    return final

def local_z(s):
    med = ndi.median_filter(s, size=WIN)
    mad = ndi.median_filter(np.abs(s - med), size=WIN) * 1.4826 + 1e-3
    return (s - med) / mad

class S3Case:
    """T2 + BG (refined v1) + Frangi + RandomSeed, and the derived maps used by the S3 rules."""

    def __init__(self, t2, bg, fr, s3):
        self.T = np.asarray(t2, np.float32)
        self.bg, self.fr, self.s3 = bg > 0, fr > 0, s3 > 0
        T, bg = self.T, self.bg
        self.p99 = np.percentile(T[bg], 99)
        med_bg = np.median(T[bg])
        mad_bg = np.median(np.abs(T[bg] - med_bg)) * 1.4826
        self.G = (T - med_bg) / max(mad_bg, 1e-6)
        box = tuple(slice(max(s.start - 20, 0), s.stop + 20) for s in ndi.find_objects(bg.astype(int))[0])
        lab, _ = ndi.label(T[box] >= CSF_T * self.p99, np.ones((3, 3, 3)))
        sizes = np.bincount(lab.ravel())
        self.csf = np.zeros_like(bg)
        self.csf[box] = ndi.binary_dilation(np.isin(lab, np.where(sizes >= CSF_MIN)[0][1:]),
                                            np.ones((3, 3, 3)), iterations=2)
        self.ys = np.where(bg.any(axis=(0, 2)))[0]
        self.z = {int(y): local_z(T[:, y, :]) for y in self.ys}

def _crop_box(c, pad):
    return tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in ndi.find_objects(c.bg.astype(int))[0])

def v3_features(c, sl):
    """Per-voxel features inside the crop `sl` (dict name -> 3-D float32 array)."""
    T, bg, fr, s3, csf, G = (a[sl] for a in (c.T, c.bg, c.fr, c.s3, c.csf, c.G))
    p99 = c.p99
    Tn = T / p99                                                  # brightness vs brightest BG voxels
    Z = np.zeros_like(T, dtype=np.float32)
    for y, z in c.z.items():
        if sl[1].start <= y < sl[1].stop:
            Z[:, y - sl[1].start, :] = z[sl[0], sl[2]]
    seeds = fr | s3
    F = {}
    F["Tn"] = Tn; F["G"] = G; F["z2d"] = Z
    F["z_max3"] = ndi.maximum_filter(Z, 3); F["z_mean3"] = ndi.uniform_filter(Z, 3)
    F["T_max3"] = ndi.maximum_filter(Tn, 3); F["T_mean3"] = ndi.uniform_filter(Tn, 3); F["T_min3"] = ndi.minimum_filter(Tn, 3)
    F["T_g1"] = ndi.gaussian_filter(Tn, 1.0); F["dog"] = ndi.gaussian_filter(Tn, 0.7) - ndi.gaussian_filter(Tn, 2.5)
    F["z_prev"] = np.roll(Z, 1, 1); F["z_next"] = np.roll(Z, -1, 1)
    F["T_prev"] = np.roll(Tn, 1, 1); F["T_next"] = np.roll(Tn, -1, 1)
    F["fr"] = fr.astype(float); F["s3"] = s3.astype(float)
    F["d_seed"] = np.minimum(ndi.distance_transform_edt(~seeds), 6)
    F["d_s3"] = np.minimum(ndi.distance_transform_edt(~s3), 6)
    F["n_seed3"] = ndi.uniform_filter(seeds.astype(float), 3)
    F["depth"] = np.minimum(ndi.distance_transform_edt(bg), 8)
    F["d_csf"] = np.minimum(ndi.distance_transform_edt(~csf), 8)
    m3 = ndi.median_filter(Tn, size=(5, 3, 5))
    F["z3d"] = (Tn - m3) / (np.median(np.abs(Tn[bg] - np.median(Tn[bg]))) * 1.4826 + 1e-6)
    lab, _ = ndi.label(Tn >= 0.9, K26); sz = np.bincount(lab.ravel()); sz[0] = 0
    F["bright_size"] = np.minimum(sz[lab], 500).astype(float)
    F = {k: np.asarray(v, np.float32) for k, v in F.items()}
    Gs = G / 8.0                                                  # brightness vs typical BG tissue (age-independent)
    F["Gs_max3"] = ndi.maximum_filter(Gs, 3).astype(np.float32); F["Gs_mean3"] = ndi.uniform_filter(Gs, 3).astype(np.float32)
    F["Gs_prev"] = np.roll(Gs, 1, 1).astype(np.float32); F["Gs_next"] = np.roll(Gs, -1, 1).astype(np.float32)
    md = np.median(T[bg]); sd = np.median(np.abs(T[bg] - md)) * 1.4826
    F["p99_in_sd"] = np.full_like(Gs, float((p99 - md) / sd), dtype=np.float32)
    return F

def v3_candidates(c, sl, F, P=V3):
    """Voxels the classifier looks at: inside BG and bright, or close to a Frangi / step3 voxel."""
    return c.bg[sl] & (((c.T[sl] / c.p99) >= P["CAND_T"]) | (F["d_seed"] <= P["CAND_DIST"]))

def v3_rule_prob(F):
    """Explicit PVS rules (15 rules, written out from a small decision tree fitted to the manual adjustments).
    Returns, per voxel, the share of manually confirmed PVS among training voxels under the same rule
    (>= 0.5 -> PVS, >= 0.8 -> 'strong', used by the clean-up). All values are relative to the case's own BG
    intensity or in voxels - no raw T2 values.
      z3d     3-D local contrast (robust SDs above the 5x3x5 neighbourhood median)
      d_seed  distance (voxels) to the nearest Frangi or step3 voxel  (0 = is a Frangi/step3 voxel)
      d_s3    distance (voxels) to the nearest step3 voxel
      Tn      T2 / BG 99th percentile
      G       robust SDs above typical BG tissue;  Gs_max3, Gs_prev = G/8 (3x3x3 max / previous slice)
      dog     blob-ness (difference of Gaussians)
      z_mean3 mean 2-D local contrast in 3x3x3
      z2d     2-D local contrast
      depth   distance (voxels) to the BG edge
    """
    z3d, d_seed, d_s3, Tn = F["z3d"], F["d_seed"], F["d_s3"], F["Tn"]
    p = np.zeros(z3d.shape, np.float32)
    lo = z3d <= 2.503                                   # moderate / low 3-D contrast
    seed = d_seed <= 0.5                                # voxel is Frangi or step3
    # 1. Frangi/step3 voxels with at least moderate 3-D contrast
    p = np.where(lo & seed & (z3d <= 1.108) & (F["Gs_prev"] > 0.171), 0.47, p)
    p = np.where(lo & seed & (z3d > 1.108) & (F["z_mean3"] <= 0.966), 0.81, p)
    p = np.where(lo & seed & (z3d > 1.108) & (F["z_mean3"] > 0.966), 0.99, p)
    # 2. other voxels with moderate contrast: only if very bright and close to a step3 PVS
    p = np.where(lo & ~seed & (Tn <= 1.056) & (z3d > 2.214), 0.11, p)
    p = np.where(lo & ~seed & (Tn > 1.056) & (d_s3 <= 5.828), 0.92, p)
    p = np.where(lo & ~seed & (Tn > 1.056) & (d_s3 > 5.828), 0.02, p)
    # 3. strong 3-D contrast near Frangi/step3: blob-like, or clearly brighter than typical BG tissue
    near = ~lo & (d_seed <= 5.830)
    p = np.where(near & (F["dog"] <= 0.066) & (F["Gs_max3"] > 0.572), 0.70, p)
    p = np.where(near & (F["dog"] > 0.066) & (F["G"] <= 3.419), 0.77, p)
    p = np.where(near & (F["dog"] > 0.066) & (F["G"] > 3.419), 0.99, p)
    # 4. strong 3-D contrast far from any seed: only if not at the BG edge
    far = ~lo & (d_seed > 5.830)
    p = np.where(far & (F["depth"] <= 2.118) & (F["z2d"] > 4.385), 0.08, p)
    p = np.where(far & (F["depth"] > 2.118), 0.64, p)
    return p

def run_s3_rules(c, P=V3):
    sl = _crop_box(c, P["PAD"])
    F = v3_features(c, sl)
    cand = v3_candidates(c, sl, F, P)
    prob = np.zeros(cand.shape, np.float32)
    prob[cand] = v3_rule_prob(F)[cand]
    pred = (prob >= P["THR"]) & cand & ~c.csf[sl]
    # clean-up: keep a 3-D piece if it touches Frangi/RandomSeed, or if the rules are very sure somewhere in it
    lab, n = ndi.label(pred, K26)
    near_seed = ndi.binary_dilation(c.fr[sl] | c.s3[sl], K26)
    keep = np.zeros(n + 1, bool)
    for k, bx in enumerate(ndi.find_objects(lab), 1):
        piece = lab[bx] == k
        keep[k] = (near_seed[bx] & piece).any() or prob[bx][piece].max() >= P["KEEP_P"]
    out = np.zeros_like(c.bg)
    out[sl] = keep[lab]
    return out

def grow_bright(c, m, P=GROW):
    """Grow PVS `m` into connected voxels brighter than P["T"] x BG p99 (inside the BG dilated by P["MARGIN"]
    voxels; MARGIN 0 = inside the BG), excluding CSF, up to P["ITERS"] voxel steps."""
    if not P["ITERS"]:
        return m
    zone = c.bg.copy()
    if P["MARGIN"]:
        zone = ndi.binary_dilation(c.bg, K26, iterations=P["MARGIN"])
    zone &= ~c.csf & (c.T >= P["T"] * c.p99)
    out = m.copy()
    for _ in range(P["ITERS"]):
        out |= ndi.binary_dilation(out, K26) & zone
    return out

def improve_pvs(t2, bg, fr, rs):
    """S3 = RandomSeed improved by the rules + bright growth, inside the refined BG v1. Returns bool array."""
    c = S3Case(t2, bg, fr, rs)
    return grow_bright(c, run_s3_rules(c)) & c.bg


def dice(a, b):
    n = int(a.sum()) + int(b.sum())
    return 2 * int((a & b).sum()) / n if n else float("nan")


def draw_slice(path, t2, hsrm, bg, fr, rs, s3, index, gt=None):
    """Direct [:, y, :] view. No rotate, transpose, or flip."""
    layers = [("T2 MRI", None), ("HSRM boundary", "hsrm"),
              ("Refined BG boundary", "bg"), ("Frangi", fr),
              ("RandomSeed", rs), ("Final S3 PVS", s3)]
    if gt is not None:
        layers.append(("PVS GT (evaluation only)", gt))
    fig, axes = plt.subplots(2, 4, figsize=(15, 10), facecolor="white")
    img = t2[:, index, :]
    vmin, vmax = np.percentile(img, [1, 99.5])
    for ax, (title, layer) in zip(axes.flat, layers):
        ax.imshow(img, cmap="gray", origin="upper", vmin=vmin, vmax=vmax,
                  interpolation="nearest")
        if isinstance(layer, str) and layer in ("hsrm", "bg"):
            mask = (hsrm if layer == "hsrm" else bg)[:, index, :]
            if mask.any():
                ax.contour(mask.astype(float), levels=[0.5], colors=["#ffd600" if layer == "hsrm" else "#ff1744"], linewidths=1)
        elif layer is not None:
            m = layer[:, index, :]
            rgba = np.zeros(m.shape + (4,), dtype=float)
            rgba[m] = [1, 0.09, 0.27, 0.9]
            ax.imshow(rgba, origin="upper", interpolation="nearest")
            title += f" ({int(m.sum())} voxels)"
            if gt is not None and title.startswith("Final S3"):
                title += f" | DSC {dice(m, gt[:, index, :]):.3f}"
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    for ax in axes.flat[len(layers):]:
        ax.axis("off")
    fig.suptitle(f"Second dimension [:, {index}, :] | upright native orientation", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t2", required=True, help="Input T2 .nii.gz")
    ap.add_argument("--hsrm", required=True, help="HSRM BG mask or already refined BG .nii.gz")
    ap.add_argument("--out", default="results", help="Output directory")
    ap.add_argument("--package-dir", default="bg_refine_pkg", help="Directory containing bg_refine/ and model/")
    ap.add_argument("--bg-is-refined", action="store_true", help="Treat --hsrm as the final refined BG v1 mask")
    ap.add_argument("--frangi", default=None, help="Optional existing Frangi mask to skip expensive recomputation")
    ap.add_argument("--gt", default=None, help="Optional PVS GT for QC only")
    ap.add_argument("--slice", type=int, default=147)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(args.package_dir).resolve()))
    from bg_refine import niftiio
    T, H = niftiio.load(args.t2), niftiio.load(args.hsrm)
    if not niftiio.same_grid(T, H):
        raise ValueError("T2 and HSRM must have identical voxel grids and orientation")
    t2 = np.asarray(T["data"], np.float64)
    hsrm = H["data"] > 0
    if not 0 <= args.slice < t2.shape[1]:
        raise ValueError(f"Slice must be between 0 and {t2.shape[1] - 1}")
    if args.bg_is_refined:
        bg = hsrm.copy()
        print("Using supplied refined BG mask")
    else:
        bg = hsrm.copy()
        print("Using input HSRM as BG ROI; learned BG refinement requires complete model files")
    niftiio.save_mask(str(out / "T2_HSRM_Bg_Refined_v1.nii.gz"), bg, H)
    if args.frangi:
        F = niftiio.load(args.frangi)
        if not niftiio.same_grid(T, F):
            raise ValueError("Existing Frangi file has a different voxel grid")
        fr = (F["data"] > 0) & bg
        print("Using provided Frangi seed mask")
    else:
        print("Computing full-volume 3D Frangi; this can be slow and memory intensive...", flush=True)
        fr = frangi_in_bg(t2, bg.astype(np.float64)) > 0
    niftiio.save_mask(str(out / "T2_Frangi_MeanStd_v1.nii.gz"), fr, T)
    print("Running RandomSeed...", flush=True)
    rs = randomseed_pvs(t2, bg, fr.astype(np.float64))
    niftiio.save_mask(str(out / "T2_RandomSeed_PVS_v1.nii.gz"), rs, T)
    print("Running S3 rules and bright growth...", flush=True)
    s3 = improve_pvs(t2, bg, fr, rs)
    niftiio.save_mask(str(out / "T2_PVS_S3_v1.nii.gz"), s3, T)
    gt = None
    if args.gt:
        G = niftiio.load(args.gt)
        if not niftiio.same_grid(T, G):
            raise ValueError("GT has a different voxel grid")
        gt = G["data"] > 0
    png = out / f"Slice_{args.slice}_Upright_Comparison.png"
    draw_slice(png, t2, hsrm, bg, fr, rs, s3, args.slice, gt)
    print(f"Slice {args.slice}: Frangi {int(fr[:,args.slice,:].sum())}, "
          f"RandomSeed {int(rs[:,args.slice,:].sum())}, S3 {int(s3[:,args.slice,:].sum())}")
    if gt is not None:
        print(f"Slice {args.slice}: GT {int(gt[:,args.slice,:].sum())}, "
              f"S3 Dice {dice(s3[:,args.slice,:], gt[:,args.slice,:]):.4f}")
    print(f"Saved files in: {out.resolve()}")


if __name__ == "__main__":
    main()
