# Sentinel2L2A RGB Change Detection Report

## Abstract
This project investigates land-cover change between two Sentinel2L2A acquisition dates using only the RGB (Red, Green, and Blue) bands. Given the absence of both additional multispectral bands and ground-truth labels, the approach is intentionally focused on image processing and unsupervised analysis rather than supervised machine learning. The workflow aims to normalize each image, align both dates onto a comparable radiometric scale, extract meaningful features, identify likely change regions, and spatially refine the results. Each stage produces interpretable intermediate outputs, making it easier to understand how change candidates are generated and where uncertainty may remain.

Since only visible bands are available, the feature extraction process emphasizes morphological and appearance-based characteristics derived from the imagery itself. These include pixel-level features, neighborhood statistics, texture measures, and other spatial descriptors that can capture changes in structure, surface appearance, and land-cover patterns. The resulting feature space is then analyzed using unsupervised techniques to separate likely changed and unchanged regions without requiring labeled training data.

Finally, the most significant detected change regions are examined and interpreted using domain knowledge, supported by RGB-derived indices and visual characteristics. While RGB imagery lacks the rich spectral information available from NIR, Red Edge, and SWIR bands, this approach seeks to maximize the information that can be extracted from visible imagery alone while maintaining transparency and interpretability throughout the change detection process.

## 1. Study Area and Data

### 1.1 Study Area
The AOI corresponds to an open-pit mining site in Zambia (as specified in the assessment instructions), provided via `aoi.geojson` and already clipped in the supplied Sentinel-2 image folders. This context is important for interpretation because mining landscapes typically show abrupt, localized surface changes (new excavation faces, haul-road expansion, spoil movement, and exposed soil), which are suitable targets for object-based change detection.

### 1.2 Study Period
The bitemporal comparison uses two Sentinel-2 acquisitions:
- Date before (t1): 2023-08-12 (`sentinel2_20230812`)
- Date after (t2): 2023-09-02 (`sentinel2_20230902`)

The interval is 21 days. For Zambia (Southern Hemisphere), both dates are generally within the late dry season / transition toward early spring. Because this is a short interval in the same broad seasonal regime, we would not expect strong, basin-wide seasonal vegetation shifts to dominate the signal. Some mild seasonal effects are still possible (e.g., subtle vegetation stress/recovery differences, illumination/atmospheric variability), but large coherent detections are more likely to represent localized land-surface disturbance than pure seasonal change.

### 1.3 Data quality checks
Before running change detection, the pipeline checks raster size, CRS, and affine transform consistency across all six inputs.
A quick visual inspection showed clear mosaic artifacts, including seamlines and contrast/tint variation on both sides of seamlines.


## 2. Experimental Setup

### 2.1 Pipeline structure
The workflow has 11 stages. Stages 1 to 9 are core detection stages and export GeoTIFFs, so intermediate results can be inspected later.

### 2.2 Configuration used
- Intra-image normalization: homomorphic + MAD
- Inter-image normalization: reference MAD matching (reference = t1) + scaling
- Decision stage: `isolation_forest` and `example_change_detection` only
- Postprocess: opening + closing + minimum object filtering

### 2.3 Reproducibility assets
- Final overview figure: [../outputs/change_detection_overview.png](../outputs/change_detection_overview.png)
- Continuous change map: [../outputs/change_map.tif](../outputs/change_map.tif)
- Final binary mask: [../outputs/change_binary.tif](../outputs/change_binary.tif)
- Stage outputs: [../outputs/stage_tiffs](../outputs/stage_tiffs)

### 2.4 Requirement coverage checklist

| instructions.pdf requirement | Status | Evidence artifact(s) |
|---|---|---|
| Part 1: Load B2/B3/B4 for both dates, validate CRS/transform/dimensions, and stack | Done | Stage 1 outputs: [../outputs/stage_tiffs/stage_01_preprocess/t1_rgb.tif](../outputs/stage_tiffs/stage_01_preprocess/t1_rgb.tif), [../outputs/stage_tiffs/stage_01_preprocess/t2_rgb.tif](../outputs/stage_tiffs/stage_01_preprocess/t2_rgb.tif); code: [../src/stage01_preprocess.py](../src/stage01_preprocess.py), [../src/utils.py](../src/utils.py) |
| Part 2: Implement change detection and export change rasters (`change_map.tif`, binary map) | Done | [../outputs/change_map.tif](../outputs/change_map.tif), [../outputs/change_binary.tif](../outputs/change_binary.tif); decision code: [../src/stage08_decision.py](../src/stage08_decision.py) |
| Part 2: Apply provided example algorithm and your algorithm | Done | Example algorithm binary output: [../outputs/method_benchmark/example_change_detection/change_binary.tif](../outputs/method_benchmark/example_change_detection/change_binary.tif); Isolation Forest binary output: [../outputs/method_benchmark/isolation_forest/change_binary.tif](../outputs/method_benchmark/isolation_forest/change_binary.tif) |
| Part 3: Convert changes to vector features and store in database | Done | [../outputs/change_features.sqlite](../outputs/change_features.sqlite); vectorization/storage code: [../src/stage10_vectorization.py](../src/stage10_vectorization.py) |
| Part 4: Visualize AOI/change results | Done | Final visualization: [../outputs/change_detection_overview.png](../outputs/change_detection_overview.png); stage previews: [../outputs/previews/stages](../outputs/previews/stages) |
| Part 5: Method, results, and interpretation in report | Done | This document (Sections 3 to 5): [report.md](report.md) |
| Deliverables: code, README, report, database, relevant artifacts | Done | Code: [../src](../src); README: [../README.md](../README.md); report: [report.md](report.md); DB: [../outputs/change_features.sqlite](../outputs/change_features.sqlite) |

## 3. Methodology

### 3.1 Why this approach
This is an unsupervised, feature-based approach designed for situations where labeled data is unavailable. The idea is to make temporal differences as fair as possible first (normalization), then detect change using spectral, spatial-context, and texture evidence together.

### 3.2 Stage-by-stage summary

#### Stage 1: Preprocess
Why was this needed?
- Ensure both dates have consistent raster shape, CRS, and transform before downstream differencing.

What is the implementation choice?
- Read B04/B03/B02 for each date and stack into two 3-band tensors (`t1_rgb`, `t2_rgb`) after geometry validation.

Why was the implementation choice selected?
- RGB stacking is the minimal common representation for all later spectral and texture features.

Outputs (with original TIFF paths):
- t1_rgb: [../outputs/stage_tiffs/stage_01_preprocess/t1_rgb.tif](../outputs/stage_tiffs/stage_01_preprocess/t1_rgb.tif)

![Stage 1 t1_rgb](../outputs/previews/stages/stage_01_preprocess/t1_rgb.png)

- t2_rgb: [../outputs/stage_tiffs/stage_01_preprocess/t2_rgb.tif](../outputs/stage_tiffs/stage_01_preprocess/t2_rgb.tif)

![Stage 1 t2_rgb](../outputs/previews/stages/stage_01_preprocess/t2_rgb.png)

#### Stage 2: Intra-image normalization
Why was this needed?
- Suppress within-image illumination gradients and dynamic-range imbalance that can create false temporal change.

What is the implementation choice?
- Homomorphic filtering followed by robust MAD-based per-image normalization.

Why was the implementation choice selected?
- This combination attenuates low-frequency lighting effects while preserving local structure and edge content.

Outputs (with original TIFF paths):
- t1_intra_norm: [../outputs/stage_tiffs/stage_02_intra_image_normalization/t1_intra_norm.tif](../outputs/stage_tiffs/stage_02_intra_image_normalization/t1_intra_norm.tif)

![Stage 2 t1_intra_norm](../outputs/previews/stages/stage_02_intra_image_normalization/t1_intra_norm.png)

- t2_intra_norm: [../outputs/stage_tiffs/stage_02_intra_image_normalization/t2_intra_norm.tif](../outputs/stage_tiffs/stage_02_intra_image_normalization/t2_intra_norm.tif)

![Stage 2 t2_intra_norm](../outputs/previews/stages/stage_02_intra_image_normalization/t2_intra_norm.png)

#### Stage 3: Inter-image normalization
Why was this needed?
- Align both dates to a comparable radiometric space so residual illumination shifts are not mistaken as land change.

What is the implementation choice?
- Reference-based robust median/MAD matching (to t1) followed by shared robust normalization.

Why was the implementation choice selected?
- Reference anchoring preserves temporal directionality while robust statistics reduce sensitivity to outliers.

Outputs (with original TIFF paths):
- t1_norm: [../outputs/stage_tiffs/stage_03_inter_image_normalization/t1_norm.tif](../outputs/stage_tiffs/stage_03_inter_image_normalization/t1_norm.tif)

![Stage 3 t1_norm](../outputs/previews/stages/stage_03_inter_image_normalization/t1_norm.png)

- t2_norm: [../outputs/stage_tiffs/stage_03_inter_image_normalization/t2_norm.tif](../outputs/stage_tiffs/stage_03_inter_image_normalization/t2_norm.tif)

![Stage 3 t2_norm](../outputs/previews/stages/stage_03_inter_image_normalization/t2_norm.png)

#### Stage 4: Pixel features
Why was this needed?
- Convert normalized imagery into explicit per-pixel evidence of spectral and temporal change.

What is the implementation choice?
- Build channel/intensity/ratio/chromaticity and delta features.

Why was the implementation choice selected?
- Combining absolute and relative descriptors improves robustness to brightness differences and color shifts.

Dimension size (rows x cols x features):
- 1597 x 1673 x 27

Outputs (with original TIFF paths):
- pixel_features (representative first-band preview): [../outputs/stage_tiffs/stage_04_pixel_features/pixel_features.tif](../outputs/stage_tiffs/stage_04_pixel_features/pixel_features.tif)

![Stage 4 all-feature heatmap](../outputs/previews/stages/feature_heatmaps/stage_04_all_features_heatmap.png)

#### Stage 5: Neighborhood features
Why was this needed?
- Encode local spatial context so coherent regions are favored over isolated pixel noise.

What is the implementation choice?
- Multi-scale Gaussian neighborhood descriptors and local variance statistics.

Why was the implementation choice selected?
- True scene change is typically spatially contiguous; context features improve separability.

Dimension size (rows x cols x features):
- 1597 x 1673 x 18

Outputs (with original TIFF paths):
- neighborhood_features: [../outputs/stage_tiffs/stage_05_neighborhood_features/neighborhood_features.tif](../outputs/stage_tiffs/stage_05_neighborhood_features/neighborhood_features.tif)

![Stage 5 all-feature heatmap](../outputs/previews/stages/feature_heatmaps/stage_05_all_features_heatmap.png)

#### Stage 6: Texture features
Why was this needed?
- Capture structural surface changes that are weak in raw color space.

What is the implementation choice?
- LBP plus tile-wise GLCM contrast/homogeneity and temporal texture deltas.

Why was the implementation choice selected?
- Texture metrics are sensitive to pattern changes from construction, clearing, and roughness variation.

Dimension size (rows x cols x features):
- 1597 x 1673 x 9

Outputs (with original TIFF paths):
- texture_features: [../outputs/stage_tiffs/stage_06_texture_features/texture_features.tif](../outputs/stage_tiffs/stage_06_texture_features/texture_features.tif)

![Stage 6 all-feature heatmap](../outputs/previews/stages/feature_heatmaps/stage_06_all_features_heatmap.png)

#### Stage 7: Feature aggregation
Why was this needed?
- Unify heterogeneous features into one analysis-ready feature space.

What is the implementation choice?
- Concatenate features, impute missing values, and apply robust scaling.

Why was the implementation choice selected?
- Robustly scaled aggregation stabilizes downstream unsupervised decision boundaries.

Dimension size (rows x cols x features):
- 1597 x 1673 x 54

Outputs (with original TIFF paths):
- feature_stack: [../outputs/stage_tiffs/stage_07_feature_aggregation/feature_stack.tif](../outputs/stage_tiffs/stage_07_feature_aggregation/feature_stack.tif)

#### Stage 8: Decision
Why was this needed?
- Convert continuous feature evidence into an explicit binary change/no-change hypothesis.

What is the implementation choice?
- Two supported decision methods are used:
- `isolation_forest`: anomaly detection on the Stage 7 feature stack.
- `example_change_detection`: provided baseline distance/probability method from the assignment.

Why was the implementation choice selected?
- `isolation_forest` captures feature-space outliers that align with changed surface patterns.
- `example_change_detection` provides a transparent baseline for side-by-side comparison.
- Restricting to these two methods keeps the workflow focused on one baseline and one custom unsupervised detector.

Decision process:
1. Flatten Stage 7 feature cube (`rows x cols x 54`) into per-pixel vectors.
2. Run either `isolation_forest` or `example_change_detection` according to configured mode.
3. Generate Stage 8 classification mask (`raw_change_mask.tif`).
4. Apply Stage 9 cleanup and export final binary map (`change_binary.tif`).

Outputs (with original TIFF paths):
- raw_change_mask: [../outputs/stage_tiffs/stage_08_decision/raw_change_mask.tif](../outputs/stage_tiffs/stage_08_decision/raw_change_mask.tif)

![Stage 8 preview](../outputs/previews/stages/stage_08_decision/raw_change_mask.png)

#### Stage 9: Postprocess
Why was this needed?
- Remove speckle artifacts and enforce object-level spatial coherence.

What is the implementation choice?
- Morphological opening/closing, minimum-object filtering, and connected-component labeling.

Why was the implementation choice selected?
- This preserves major regions while suppressing isolated false detections.

Outputs (with original TIFF paths):
- clean_change_mask: [../outputs/stage_tiffs/stage_09_postprocess/clean_change_mask.tif](../outputs/stage_tiffs/stage_09_postprocess/clean_change_mask.tif)

![Stage 9 clean preview](../outputs/previews/stages/stage_09_postprocess/clean_change_mask.png)

- component_labels: [../outputs/stage_tiffs/stage_09_postprocess/component_labels.tif](../outputs/stage_tiffs/stage_09_postprocess/component_labels.tif)

![Stage 9 labels preview](../outputs/previews/stages/stage_09_postprocess/component_labels.png)

#### Stage 10: Vectorization
Why was this needed?
- Translate raster detections into GIS-ready objects for downstream analytics.

What is the implementation choice?
- Polygonize connected components and store object attributes in SQLite.

Why was the implementation choice selected?
- Object outputs are easier to query, filter, and integrate into geospatial workflows.

Outputs (with original paths):
- change_features.sqlite: [../outputs/change_features.sqlite](../outputs/change_features.sqlite)

#### Stage 11: Visualization
Why was this needed?
- Provide a compact visual QA artifact for human interpretation and reporting.

What is the implementation choice?
- Composite figure with both dates and change overlay.

Why was the implementation choice selected?
- Side-by-side context plus overlay allows rapid sanity checking of detected regions.

Outputs (with original paths):
- change_detection_overview: [../outputs/change_detection_overview.png](../outputs/change_detection_overview.png)

![Stage 11 preview](../outputs/previews/stages/stage_11_visualization/change_detection_overview.png)

## 4. Results

### 4.1 Spatial pattern summary
The detections are not spread uniformly. They appear mostly as localized clusters and edge-following structures, which is consistent with actual surface disturbance patterns. There are also smaller scattered detections that are more likely to be mixed-pixel effects or residual radiometric noise.

### 4.2 Method-specific Classification And Binary Maps

#### 4.2.1 Isolation Forest
- Classification map (Stage 8 raw mask): [../outputs/method_benchmark/isolation_forest/stage_tiffs/stage_08_decision/raw_change_mask.tif](../outputs/method_benchmark/isolation_forest/stage_tiffs/stage_08_decision/raw_change_mask.tif)
- Binary threshold map (postprocessed): [../outputs/method_benchmark/isolation_forest/change_binary.tif](../outputs/method_benchmark/isolation_forest/change_binary.tif)

#### 4.2.2 Example Change Detection
- Classification map (Stage 8 raw mask): [../outputs/method_benchmark/example_change_detection/stage_tiffs/stage_08_decision/raw_change_mask.tif](../outputs/method_benchmark/example_change_detection/stage_tiffs/stage_08_decision/raw_change_mask.tif)
- Binary threshold map (postprocessed): [../outputs/method_benchmark/example_change_detection/change_binary.tif](../outputs/method_benchmark/example_change_detection/change_binary.tif)

## 5. Discussion and Interpretation

### 5.1 Classification Audit
Since there is no external ground truth here, this section is an evidence-based interpretation, not a formal accuracy test.

#### 5.1.1 Likely wrong classifications
- The most obvious misclassification is seamline leakage, which creates linear change features (for example, polygon ID 5).
- Most small polygons in the result are likely noise.

#### 5.1.2 Top 10 high confidence polygon interpretation
Since noise-induced detections tend to occur as small, fragmented patches, polygon area can be used as a proxy for confidence. Larger polygons are more likely to represent genuine changes, whereas very small polygons are more likely to be false positives caused by noise or residual radiometric inconsistencies.
Selection source: [../outputs/change_features.sqlite](../outputs/change_features.sqlite), ranked by area descending (top 10 polygons).

Since we do not have the required spectral bands (e.g., NIR or SWIR) to compute standard indices such as NDVI or NDWI, we will focus on indices that can be derived solely from the RGB bands.

**Excess Green (ExG)**

Highlights vegetation by emphasizing the green component relative to red and blue.

\[
ExG = 2G - R - B
\]

**Visible Atmospherically Resistant Index (VARI)**

Useful vegetation index when only RGB is available and is less sensitive to illumination differences.

\[
VARI = \frac{G - R}{G + R - B}
\]

**Green-Red Vegetation Index (GRVI)**

Measures the relative dominance of green over red and can be useful for vegetation discrimination.

\[
GRVI = \frac{G - R}{G + R}
\]

**Red-Green Ratio (RG)**

Can help distinguish vegetation from bare soil and other land-cover types.

\[
RG = \frac{R}{G}
\]

**Normalized Red-Blue Index (NRBI)**

Useful for separating some impervious surfaces and built-up features.

\[
NRBI = \frac{R - B}{R + B}
\]

**Normalized Green-Blue Difference Index (NGBDI)**

Can help highlight water bodies and shadowed areas due to differences in green and blue reflectance.

\[
NGBDI = \frac{G - B}{G + B}
\]

These indices can be used to provide additional semantic context for the detected polygons and help characterize the type of change observed.

| polygon id (from db) | area_m2 | observation | interpretation |
|---|---:|---|---|
| 19 | 5,830,900 | ExG down (-8.83), VARI down (-0.0189), GRVI down (-0.0125); RG up (+0.0278), NRBI up (+0.0251), NGBDI up (+0.0129). | Vegetation-related indices weaken while red-dominance and red-blue contrast rise; consistent with vegetation loss and transition toward bare or disturbed surface. |
| 10 | 4,429,800 | ExG down strongly (-38.82), but VARI up (+0.0085), GRVI up (+0.0085); RG down (-0.0223), NRBI down (-0.0291), NGBDI down (-0.0213). | Mixed signal: relative greenness ratios improve while ExG drops; likely combined brightness or tonal shift with partial vegetation response, needs local visual verification. |
| 109 | 1,864,800 | ExG down (-11.19), VARI down (-0.0068), GRVI down (-0.0043); RG up (+0.0091), NRBI up (+0.0063), NGBDI up (+0.0020). | Coherent vegetation decline with higher red-dominance and slight impervious or exposed-soil tendency. |
| 21 | 1,697,400 | ExG down strongly (-89.72), VARI down (-0.0165), GRVI down (-0.0087); RG up (+0.0162), NGBDI down (-0.0116), NRBI slightly down (-0.0027). | Strong reduction in vegetation indices and higher red-over-green ratio; consistent with substantial disturbance or vegetation removal. |
| 86 | 1,532,400 | ExG down (-11.27), VARI down (-0.0108), GRVI down (-0.0062); RG up (+0.0122), NRBI up (+0.0096), NGBDI up (+0.0034). | Vegetation-related indices decrease and red-focused indices increase; suggests shift toward bare ground or disturbed cover. |
| 177 | 1,222,500 | ExG down (-30.84), VARI down (-0.0205), GRVI down (-0.0076); RG up (+0.0124), NRBI up (+0.0095), NGBDI up (+0.0017). | Clear vegetation weakening with stronger red-dominance; plausible excavation or soil exposure signal. |
| 145 | 1,218,500 | ExG up (+12.43), VARI up (+0.0023), GRVI up (+0.0018); RG down (-0.0050), NRBI down (-0.0017), NGBDI near stable (-0.0001). | Greening signal with reduced red-dominance; more consistent with vegetation increase or recovery than degradation. |
| 75 | 745,700 | ExG up strongly (+97.97), VARI up strongly (+0.1047), GRVI up strongly (+0.0573); RG down (-0.1189), NRBI down (-0.0858), NGBDI down (-0.0286). | Strong vegetation gain signature and reduced red-dominance or impervious tendency; likely vegetation expansion or recovery area. |
| 73 | 737,800 | ExG down (-29.03), VARI down (-0.0105), GRVI down (-0.0064); RG up (+0.0142), NRBI up (+0.0082), NGBDI up (+0.0019). | Consistent vegetation decline with increased red influence; indicative of disturbed or more exposed surface. |
| 48 | 573,300 | ExG down strongly (-120.35), VARI down (-0.0178), GRVI down (-0.0100); RG up (+0.0221), NRBI slightly up (+0.0010), NGBDI down (-0.0090). | Very strong vegetation-loss pattern with higher red-over-green ratio; likely pronounced bare-ground or disturbance transition. |

### 5.2 Limitations
The project is significantly constrained by the fact that only visible RGB bands are available for feature extraction and change detection. Many of the most informative remote sensing indices used to characterize land-cover changes - such as vegetation, moisture, burn severity, and soil disturbance - rely on spectral bands that are not available in RGB imagery, including NIR, Red Edge, and SWIR. Examples include indices such as NDVI, NDWI, NBR, and numerous Red Edge–based vegetation metrics.

This limitation also affects the effectiveness of learned feature representations. Most state-of-the-art remote sensing foundation and embedding models, such as SatMAE, are trained using richer multispectral inputs and derive a substantial portion of their discriminative power from spectral information beyond the visible range. When restricted to RGB-only imagery, both handcrafted features and learned embeddings have less information available to distinguish between different land-cover types and change processes, making it more challenging to separate genuine semantic changes from variations caused by illumination, seasonality, atmospheric conditions, and image-processing artifacts.

As a result, the change detection pipeline must rely primarily on spatial patterns, texture, color relationships, and geometric characteristics, which inherently limits the level of semantic understanding and change attribution that can be achieved compared to a workflow based on the full Sentinel-2 multispectral dataset.