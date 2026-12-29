# Algorithm 1. Basal Ganglia-Guided Perivascular Space (PVS) Segmentation

## Overview

The proposed framework performs automated PVS segmentation from T2-weighted MRI using a refined basal ganglia (BG) mask. The pipeline integrates intensity-based boundary correction, Frangi vessel enhancement, iterative RandomSeed refinement, rule-based classification (S3), and constrained bright-structure recovery.

### Inputs
- \(T_2\): T2-weighted MRI volume.
- \(M_{BG}^{(0)}\): Initial refined BG mask.
- \(M_F\): Precomputed Frangi response mask (or computed during execution).

### Output
- \(M_{PVS}\): Final three-dimensional PVS segmentation mask.

## Algorithmic Steps

**Step 1. BG Boundary Correction**

Refine the initial BG mask by identifying unusually bright structures and correcting boundary irregularities.

The robust intensity reference is calculated from the eroded BG core:

\[
\tau_{BG}=Q_{0.999}(T_2\mid M_{core})
\]

Large connected bright structures exceeding the predefined physical volume threshold are identified as potential CSF contamination and removed. Small bright structures associated with boundary notches are recovered through morphological closing.

The resulting mask is:

\[
M_{BG}=\mathcal{C}_{BG}(M_{BG}^{(0)},T_2)
\]

**Step 2. Frangi-Based Candidate Detection**

Apply multiscale Frangi filtering within the corrected BG region:

\[
R_F=\operatorname{Frangi}(T_2;\sigma\in\{1,2\})
\]

Determine the detection threshold from the BG response distribution:

\[
\tau_F=\mu(R_F\mid M_{BG})+
\sigma(R_F\mid M_{BG})
\]

The initial Frangi candidate mask is:

\[
M_F=\mathbb{1}(R_F>\tau_F)\cap M_{BG}
\]

Apply morphological opening to suppress isolated responses.

**Step 3. RandomSeed Refinement**

Refine the initial candidates using three complementary operations:

1. Iterative false-positive removal using local intensity rank, z-score, and intensity difference.
2. Neighborhood recovery using local contrast and intensity criteria.
3. Boundary recovery of small dot-like structures near the BG boundary.

For each candidate voxel \(v\), local contrast is characterized by:

\[
z(v)=\frac{T_2(v)-\mu_{\mathcal N(v)}}
{\sigma_{\mathcal N(v)}+\epsilon}
\]

where \(\mathcal N(v)\) denotes the local 3D neighborhood.

The refined RandomSeed mask is:

\[
M_{RS}=
\mathcal{R}(M_F,T_2,M_{BG})
\]

**Step 4. S3 Rule-Based PVS Classification**

Extract complementary voxel-level features, including:

- Normalized T2 intensity.
- Robust 2D and 3D local contrast.
- Gaussian difference (blob response).
- Spatial distance to Frangi and RandomSeed candidates.
- Local neighborhood intensity statistics.
- Distance from the BG boundary and CSF regions.

The robust BG intensity reference is:

\[
P_{99}^{rob}=
\operatorname{median}(T_2^{BG})
+2.8(1.4826)\operatorname{MAD}(T_2^{BG})
\]

Normalized intensity is:

\[
T_n(v)=\frac{T_2(v)}{P_{99}^{rob}}
\]

An explicit set of 15 decision rules assigns a rule-based confidence score:

\[
P_{S3}(v)=\mathcal{F}_{15}
\left(\mathbf{f}(v)\right)
\]

where \(\mathbf{f}(v)\) represents the extracted feature vector.

Candidate voxels are classified using:

\[
M_{S3}=
\mathbb{1}(P_{S3}\geq0.5)
\cap M_{candidate}
\cap \overline{M_{CSF}}
\]

Connected-component refinement retains structures that are connected to Frangi/RandomSeed candidates or contain sufficiently high rule confidence.

**Step 5. Constrained Bright-Structure Recovery**

Recover directly connected bright voxels to improve segmentation completeness.

The growth region is defined as:

\[
G=\{v\in M_{BG}:T_2(v)\geq1.05P_{99}^{rob}\}
\cap\overline{M_{CSF}}
\]

Iterative 26-connected neighborhood growth is performed:

\[
M^{(t+1)}=
M^{(t)}\cup
\left[\mathcal{D}_{26}(M^{(t)})\cap G\right]
\]

where \(M^{(0)}=M_{S3}\) and growth is performed for three iterations.

**Step 6. Final Segmentation**

The final PVS mask is constrained to the corrected BG region:

\[
\boxed{
M_{PVS}=M^{(3)}\cap M_{BG}
}
\]

The final mask and intermediate segmentation results are exported in NIfTI format.

## Summary

The proposed framework combines structural enhancement, iterative candidate refinement, interpretable rule-based classification, and constrained intensity-guided recovery. Its principal design objective is to improve PVS detection while limiting false-positive structures and maintaining spatial consistency within the basal ganglia.
