"""
pipeline_model.py | Basal ganglia-guided PVS segmentation (all methods + batch execution)

Runs every case in input/Month/<case>/ end to end and writes the results to results/<case>/:
  T2 + refined BG v1  ->  BG high-intensity boundary correction  ->  Frangi  ->  RandomSeed (steps 1-3)
  ->  S3 rules + bright growth (final PVS)  ->  NIfTI masks, full-slice figure, BG-focused crop panels.

Usage (from the repository root):
    python pipeline_model.py                      # all cases in CASES
    python pipeline_model.py --cases 03mon 24mon  # selected cases

The sample_1..4 notebooks import the same functions from this file and show every step on the
figure slice of one case. GT files (T2_PvsGT / T2_BgGT) are optional and used for evaluation only.
"""
from pathlib import Path

VERBOSE_RANDOMSEED = False   # print RandomSeed step messages (the notebooks switch this on)

import io, sys, contextlib, warnings
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion, label as cc_label

# =====================================================================================
# FRANGI  (your Frangi code; only the mask is the refined BG v1)
# =====================================================================================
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


# =====================================================================================
# RANDOMSEED  (your step1-step3 code, unchanged)
# =====================================================================================
EPS = np.finfo(np.float32).eps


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



# =====================================================================================
# PVS IMPROVEMENT (S3)  - after RandomSeed, inside the refined BG v1 (same code as pvs_v3_only.py, rules method)
#   keeps the RandomSeed / Frangi PVS that pass a contrast rule, adds the rest of each PVS around them
#   (15 explicit rules, no training file, CPU), then grows into directly connected clearly-bright voxels.
#   All thresholds are relative to the case's own BG intensity. Everything stays inside the refined BG v1.
# =====================================================================================
from scipy import ndimage as ndi  # noqa: E402

WIN = 7            # local window (px) for the 2-D local contrast
CSF_T = 1.19       # CSF = connected regions brighter than this x BG 99th percentile ...
CSF_MIN = 150      # ... with at least this many voxels (3-D); never counted as PVS
V3 = dict(CAND_T=0.8, CAND_DIST=2, THR=0.5, KEEP_P=0.8, PAD=12)
GROW = dict(T=1.05, MARGIN=0, ITERS=3)   # bright growth: T x BG p99, MARGIN 0 = stays inside the refined BG v1
K26 = np.ones((3, 3, 3))


def robust_p99(T, bg, k=2.8):
    """Brightness reference of the S3 rules: median + 2.8 robust SD of the BG tissue (= 99.7th percentile of the
    tissue's own normal model). The plain 99th percentile of the BG depends on how many bright CSF / PVS voxels the
    mask happens to contain on its rim (124 -> 120 on the sample case when the CSF rim is removed), which shifted
    every S3 rule (Tn, CSF_T, GROW.T). Median and MAD do not move with a few hundred rim voxels."""
    v = T[bg]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    return float(med + k * mad)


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
        self.p99 = robust_p99(T, bg)       # was np.percentile(T[bg], 99): moved with bright CSF on the BG rim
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

# =====================================================================================
# BG BOUNDARY: high-intensity correction of the refined BG v1 (no GT, no fixed T2 values)
#   For normal-intensity voxels BG and its surroundings have almost the same T2 contrast, so the learned
#   boundary is kept. Only bright voxels are corrected. "Bright" = above the 99.9th percentile of this case's
#   own BG core; CSF = bright 3-D structure larger than any PVS (mm^3, from the voxel size).
# =====================================================================================
BGC = dict(CORE_ERODE=2, BRIGHT_Q=0.999, MAX_PVS_MM3=100.0, DENT_MM=4.0, AXIS=1)   # AXIS 1 = slices [:, y, :]


def _bgc_box(mask, pad):
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, mask.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def _closing_inplane(m, r, axis):
    from skimage.morphology import disk
    out = np.zeros_like(m)
    fp = disk(r)
    for i in range(m.shape[axis]):
        s2 = np.take(m, i, axis=axis)
        if not s2.any():
            continue
        c2 = ndi.binary_closing(np.pad(s2, r + 1), fp)[r + 1:-r - 1, r + 1:-r - 1]
        idx = [slice(None)] * 3
        idx[axis] = i
        out[tuple(idx)] = c2
    return out


def correct_bg_boundary(t2, bg0, zooms, P=BGC):
    """1. bright CSF on the outer BG layers -> removed
       2. outline notches that contain small bright (PVS-like) voxels -> filled (PVS on the BG edge kept)
       Returns (bool mask, n_removed, n_added)."""
    bg0 = np.asarray(bg0) > 0
    ax = P["AXIS"]
    inpl = [float(z) for i, z in enumerate(zooms[:3]) if i != ax]
    r = max(1, int(round(P["DENT_MM"] / float(np.mean(inpl)))))
    box = _bgc_box(bg0, r + 6)
    T = np.asarray(t2[box], np.float32)
    m = bg0[box].copy()
    core = ndi.binary_erosion(m, K26, iterations=P["CORE_ERODE"])
    if core.sum() < 50:
        core = m
    bright = T > np.quantile(T[core], P["BRIGHT_Q"])
    lab, _ = ndi.label(bright, K26)
    sz = np.bincount(lab.ravel()); sz[0] = 0
    big = sz[lab] * float(np.prod(zooms[:3])) > P["MAX_PVS_MM3"]
    csf_shell = ndi.binary_dilation(big, K26) & ~core
    removed = m & ~core & big
    m &= ~removed
    dent = _closing_inplane(m, r, ax) & ~m
    lab, _ = ndi.label(dent, K26)
    ids = np.unique(lab[dent & bright & ~big & ~csf_shell]); ids = ids[ids > 0]
    added = np.isin(lab, ids) & ~big & ~csf_shell
    m |= added
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m, K26)
    if n > 2:
        sz = np.bincount(lab.ravel()); sz[0] = 0
        top = np.argsort(sz)[::-1][:2]
        m = np.isin(lab, top[sz[top] > 0.2 * sz.max()])
    out = np.zeros_like(bg0)
    out[box] = m
    return out, int(removed.sum()), int(added.sum())





# =====================================================================================
# CASES: input folders, figure slice and BG-crop size (finalised for the paper figure)
# =====================================================================================
ROOT = Path(__file__).resolve().parent
INPUT_ROOT = ROOT / 'input' / 'Month'
RESULTS_ROOT = ROOT / 'results'

T2_NAME = 'T2.nii.gz'
BG_NAME = 'T2_HSRM_Bg_Refine_V1.nii.gz'        # refined BG v1 (from the learned model)
FRANGI_NAME = 'T2_Frangi_MeanStd.nii.gz'       # used when frangi_mode = 'reuse'
PVS_GT_NAME = 'T2_PvsGT.nii.gz'                # optional, evaluation only
BG_GT_NAME = 'T2_BgGT.nii.gz'                  # optional, evaluation only

# slice = figure slice along the 2nd dimension [:, slice, :]
# crop_adj = per-case fine tuning of the BG crop in voxels (+ = more tissue); crop_size = resulting (height, width)
CASES = {
    '03mon': dict(slice=164, crop_adj=dict(top=3, bottom=4, left=6, right=7), crop_size=(95, 90)),
    '06mon': dict(slice=159, crop_adj=dict(top=8, bottom=8, left=4, right=4), crop_size=(95, 90)),
    '24mon': dict(slice=147, crop_adj=dict(top=10, bottom=9, left=4, right=4), crop_size=(95, 90)),
    '34mon': dict(slice=136, crop_adj=dict(top=0, bottom=0, left=0, right=0), crop_size=(95, 82)),
}

# BG crop framing, fixed on the 34-month case (slice 136: BG 41 x 70 voxels -> crop 95 x 82 voxels).
# Margins are fractions of each case's own BG box, so every case is framed the same way around its BG.
CROP_FRAC = dict(top=19 / 41, bottom=35 / 41, side=6 / 70)
CROP_PNG_WIDTH_IN, CROP_DPI = 4, 300          # saved crop panels are 1200 px wide

RED, YEL, GRN, BLU, CYN = '#ff1744', '#ffd600', '#00e676', '#2979ff', '#00e5ff'


def case_paths(case):
    d = INPUT_ROOT / case
    return dict(dir=d, t2=d / T2_NAME, bg=d / BG_NAME, frangi=d / FRANGI_NAME,
                pvs_gt=d / PVS_GT_NAME, bg_gt=d / BG_GT_NAME, results=RESULTS_ROOT / case)


def load(p):
    img = nib.load(str(p))
    return img, np.asanyarray(img.dataobj)


def load_case(case):
    """Returns (T2 NIfTI image, T2 array float64, refined BG v1 bool array, voxel size in mm)."""
    p = case_paths(case)
    for f in (p['t2'], p['bg']):
        assert f.exists(), f'missing input file: {f}'
    T_img, t2 = load(p['t2']); t2 = np.asarray(t2, np.float64)
    B_img, bg_v1 = load(p['bg']); bg_v1 = bg_v1 > 0
    assert t2.shape == bg_v1.shape and np.allclose(T_img.affine, B_img.affine, atol=1e-3), \
        'T2 and BG are not on the same grid'
    zooms = tuple(float(z) for z in T_img.header.get_zooms()[:3])
    return T_img, t2, bg_v1, zooms


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return 2.0 * int((a & b).sum()) / s if s else float('nan')


# ---------- figure helpers ----------
def head_mask_2d(img, mode='head'):
    """Head (or brain) mask of one slice, data-driven threshold; removes the noise outside the head."""
    from skimage.filters import threshold_otsu, threshold_triangle
    v = img[img > 0]
    thr = threshold_triangle(v) if mode == 'head' else threshold_otsu(v)
    m = ndi.binary_opening(img > thr, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return np.ones_like(img, bool)
    m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3))


def bg_crop_box(mask2d, adj=None, frac=CROP_FRAC):
    """BG-focused crop box on one slice: BG box of both hemispheres + margins (fractions of the BG size)
    + per-case adjustment in voxels. Rows = anterior (top) -> posterior (bottom), columns = image left -> right."""
    adj = {**dict(top=0, bottom=0, left=0, right=0), **(adj or {})}
    r, c = np.where(mask2d)
    h, w = r.max() - r.min() + 1, c.max() - c.min() + 1
    r0 = r.min() - int(round(frac['top'] * h)) - adj['top']
    r1 = r.max() + 1 + int(round(frac['bottom'] * h)) + adj['bottom']
    c0 = c.min() - int(round(frac['side'] * w)) - adj['left']
    c1 = c.max() + 1 + int(round(frac['side'] * w)) + adj['right']
    H, W = mask2d.shape
    return slice(max(r0, 0), min(r1, H)), slice(max(c0, 0), min(c1, W))


def bg_crop_arrays(t2, bg, pvs, S, adj=None):
    """Grey image (0-1, same windowing as the full-slice figure), PVS and BG masks inside the crop box."""
    img = t2[:, S, :]
    hm = head_mask_2d(img)
    lo, hi = np.percentile(img[hm], [1, 99.5])
    crs, ccs = bg_crop_box(bg[:, S, :], adj)
    gray = np.clip((img - lo) / (hi - lo), 0, 1)[crs, ccs]
    return gray, np.asarray(pvs[:, S, :], bool)[crs, ccs], bg[:, S, :][crs, ccs], (crs, ccs)


def draw_crop(ax, gray, pvs=None, bgm=None):
    ax.imshow(gray, cmap='gray', vmin=0, vmax=1, origin='upper', interpolation='nearest')
    if bgm is not None and bgm.any():
        ax.contour(bgm.astype(float), [0.5], colors=[YEL], linewidths=1.0)
    if pvs is not None:
        ov = np.zeros(pvs.shape + (4,)); ov[pvs] = (*plt.matplotlib.colors.to_rgb(RED), 1.0)
        ax.imshow(ov, origin='upper', interpolation='nearest')
    ax.axis('off')


def save_bg_crop_panels(t2, bg, pvs, S, zooms, out_dir, adj=None, show_bg_line=False):
    """Saves Slice_<S>_BGcrop_T2.png and Slice_<S>_BGcrop_PVS.png (no title, no border, 300 dpi)."""
    gray, pv, bgm, _ = bg_crop_arrays(t2, bg, pvs, S, adj)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    h_in = CROP_PNG_WIDTH_IN * gray.shape[0] * zooms[0] / (gray.shape[1] * zooms[2])
    paths = []
    for tag, kw in (('T2', {}), ('PVS', dict(pvs=pv, bgm=bgm if show_bg_line else None))):
        fig = plt.figure(figsize=(CROP_PNG_WIDTH_IN, h_in))
        ax = fig.add_axes([0, 0, 1, 1]); draw_crop(ax, gray, **kw)
        p = out_dir / f'Slice_{S}_BGcrop_{tag}.png'
        fig.savefig(p, dpi=CROP_DPI, facecolor='black'); plt.close(fig)
        paths.append(p)
    return gray.shape, paths


def save_full_slice(t2, bg, pvs, S, out_dir, margin=4):
    """Full slice, background outside the head set to black, final PVS red + BG boundary yellow."""
    img = t2[:, S, :]
    hm = head_mask_2d(img)
    r, c = np.where(hm)
    frs = slice(max(r.min() - margin, 0), r.max() + margin + 1)
    fcs = slice(max(c.min() - margin, 0), c.max() + margin + 1)
    lo, hi = np.percentile(img[hm], [1, 99.5])
    gray = np.where(hm, np.clip((img - lo) / (hi - lo), 0, 1), 0)[frs, fcs]
    h_in = 6.0; w_in = h_in * (fcs.stop - fcs.start) / (frs.stop - frs.start)
    fig, ax = plt.subplots(figsize=(w_in + 0.4, h_in + 0.6))
    ax.imshow(gray, cmap='gray', vmin=0, vmax=1, origin='upper', interpolation='nearest')
    b2 = bg[:, S, :][frs, fcs]
    if b2.any():
        ax.contour(b2.astype(float), [0.5], colors=[YEL], linewidths=0.8)
    p2 = np.asarray(pvs[:, S, :], bool)[frs, fcs]
    ov = np.zeros(p2.shape + (4,)); ov[p2] = (*plt.matplotlib.colors.to_rgb(RED), 1.0)
    ax.imshow(ov, origin='upper', interpolation='nearest')
    ax.set_title('Final PVS (red) | BG boundary (yellow)', fontsize=10); ax.axis('off'); plt.tight_layout()
    p = Path(out_dir) / f'Slice_{S}_Final_FullSlice.png'
    fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='black'); plt.close(fig)
    return p


def save_mask(m, name, T_img, out_dir):
    h = T_img.header.copy(); h.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(m.astype(np.uint8), T_img.affine, h), str(Path(out_dir) / name))


# =====================================================================================
# ONE CASE, END TO END
# =====================================================================================
def run_case(case, slice_=None, bg_boundary_fix=True, frangi_mode='reuse', save=True):
    cfg = CASES.get(case, {})
    p = case_paths(case)
    T_img, t2, bg_v1, zooms = load_case(case)
    print(f'[{case}] T2 {t2.shape} | voxel (mm) {zooms} | refined BG v1 {int(bg_v1.sum())} voxels')

    if bg_boundary_fix:
        bg, n_rm, n_add = correct_bg_boundary(t2, bg_v1, zooms)
    else:
        bg, n_rm, n_add = bg_v1.copy(), 0, 0
    print(f'[{case}] BG correction: removed {n_rm}, added {n_add} -> {int(bg.sum())} voxels')

    if frangi_mode == 'reuse':
        _, fr = load(p['frangi']); fr = (fr > 0) & bg
    else:
        fr = frangi_in_bg(t2, bg.astype(np.float64)) > 0
    rs = randomseed_pvs(t2, bg, fr)
    s3 = improve_pvs(t2, bg, fr, rs)
    print(f'[{case}] Frangi {int(fr.sum())} | RandomSeed {int(rs.sum())} | S3 final {int(s3.sum())} voxels')

    S = slice_ if slice_ is not None else cfg.get('slice', 'auto')
    S = int(np.argmax(s3.sum(axis=(0, 2)))) if S == 'auto' else int(S)

    res = dict(case=case, slice=S, bg_v1=bg_v1, bg=bg, fr=fr, rs=rs, s3=s3, t2=t2, zooms=zooms, T_img=T_img)
    if p['bg_gt'].exists():
        _, bgt = load(p['bg_gt']); bgt = bgt > 0
        res['bg_dsc'] = dice(bgt, bg)
        print(f'[{case}] BG DSC vs GT: corrected {dice(bgt, bg):.4f} | refined v1 {dice(bgt, bg_v1):.4f}')
    if p['pvs_gt'].exists():
        _, gt = load(p['pvs_gt']); gt = gt > 0
        res['pvs_dsc'] = dice(gt, s3)
        print(f'[{case}] PVS DSC (volume): Frangi {dice(gt, fr):.3f} | RandomSeed {dice(gt, rs):.3f} | S3 {dice(gt, s3):.3f}')

    if save:
        out = p['results']; out.mkdir(parents=True, exist_ok=True)
        for m, n in ((bg, 'T2_HSRM_Bg_Refine_V1_HiInt.nii.gz'), (fr, 'T2_Frangi_MeanStd_v1.nii.gz'),
                     (rs, 'T2_RandomSeed_PVS_v1.nii.gz'), (s3, 'T2_PVS_S3_v1.nii.gz')):
            save_mask(m, n, T_img, out)
        save_full_slice(t2, bg, s3, S, out)
        shape, _ = save_bg_crop_panels(t2, bg, s3, S, zooms, out, cfg.get('crop_adj'))
        want = cfg.get('crop_size')
        note = '' if want is None or tuple(shape) == tuple(want) else f'  (expected {want[0]} x {want[1]})'
        print(f'[{case}] slice {S}: BG crop {shape[0]} x {shape[1]} voxels{note} -> saved to {out}')
    return res


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='BG-guided PVS segmentation for all cases')
    ap.add_argument('--cases', nargs='*', default=list(CASES), help='case folders in input/Month/')
    ap.add_argument('--frangi', choices=['reuse', 'compute'], default='reuse')
    ap.add_argument('--no-bg-fix', action='store_true')
    a = ap.parse_args(argv)
    for case in a.cases:
        run_case(case, bg_boundary_fix=not a.no_bg_fix, frangi_mode=a.frangi)
        print()


if __name__ == '__main__':
    main()
