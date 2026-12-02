# PCA-Based Feature Compression of Medium-Resolution Satellite Imagery

An unsupervised learning pipeline that compresses spectral-spatial features with PCA, then clusters image patches by land-cover similarity so each group can be sent to super-resolution mapping.

CSE 396 Unsupervised Learning · Problem statement SIH26142 · Gopikrishna S · RK3P24TGA23

Patch size: **4×4 px** Variance to keep: **95%** Clusters (k): **5** Sensor noise: **0.015**

## Imagery and results

### Medium-resolution scene (false colour: NIR, Red, Green)

96×96 pixels, 6 bands, blurred to mimic mixed pixels.

### Ground-truth land cover

### Patch clusters from PCA scores

Each cell is one patch, coloured by cluster.

### Explained variance by principal component

Bars show each component; the line shows cumulative variance. The dashed line marks your target.

### Patches in PC1 vs PC2 space

Patches of the same land cover sit close together after compression.

## Cluster summary

## How it meets the requirements

### 1. Spectral-spatial features

Every patch gets its raw pixel values in six bands (Blue, Green, Red, NIR, SWIR1, SWIR2), band means and standard deviations, NDVI, NDWI, NDBI and edge energy. A 4×4 patch yields 112 features; an 8×8 patch yields 400.

### 2. PCA compression

Features are standardised, then principal components are found from the covariance matrix by power iteration with deflation. The smallest number of components reaching your variance target is kept, so detail that super-resolution needs is preserved.

### 3. Clustering by land cover

K-means++ groups patches in the reduced space. Purity against the known land-cover map and the silhouette score show how well the clusters separate before super-resolution runs per group.

All computation runs in your browser on a synthetic scene with spectral signatures modelled on water, forest, cropland, urban and bare soil. To use real imagery (Sentinel-2, Landsat), replace the scene generator with your own band arrays; the feature, PCA and clustering code stays the same.