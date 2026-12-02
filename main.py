"""PCA-Based Feature Compression of Medium-Resolution Satellite Imagery
CSE 396 Unsupervised Learning | Problem statement SIH26142

Pipeline: 1) extract spectral-spatial patch features
          2) compress with PCA (keep a target share of variance)
          3) cluster the reduced features by land-cover similarity
Run:  python main.py [--patch 4] [--variance 0.95] [--k 5] [--noise 0.015] [--seed 7]
"""
import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

N = 96
BANDS = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]
CLASSES = ["Water", "Forest", "Cropland", "Urban", "Bare soil"]
SIGNATURES = np.array([
    [.06, .07, .05, .03, .02, .01],
    [.03, .06, .04, .40, .18, .08],
    [.05, .10, .07, .50, .29, .15],
    [.18, .20, .22, .26, .30, .28],
    [.20, .26, .32, .38, .45, .40],
])


def make_scene(seed, noise):
    """Synthetic 6-band scene: warped Voronoi land-cover regions, texture, noise, 3x3 blur."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, N, (18, 2))
    cls = np.r_[np.arange(5), rng.integers(0, 5, 13)]
    yy, xx = np.mgrid[0:N, 0:N].astype(float)
    warp = lambda: uniform_filter(rng.random((N, N)), 18, mode="reflect") * 22 * 4 - 22 * 2
    px, py = xx + warp(), yy + warp()
    d = (px[..., None] - pts[:, 0]) ** 2 + (py[..., None] - pts[:, 1]) ** 2
    gt = cls[d.argmin(-1)]
    texture = 1 + (uniform_filter(rng.random((N, N)), 6) - .5) * .6
    img = SIGNATURES[gt] * texture[..., None] + rng.normal(0, noise, (N, N, 6))
    img = np.clip(uniform_filter(img, size=(3, 3, 1)), 0, None)  # mixed pixels
    return img, gt


def extract_features(img, gt, p):
    """Raw pixels + band mean/std + NDVI/NDWI/NDBI + edge energy for each p x p patch."""
    g = N // p
    feats, labels, ndvi = [], [], []
    for i in range(g):
        for j in range(g):
            patch = img[i * p:(i + 1) * p, j * p:(j + 1) * p]
            B, G, R, NIR, S1, S2 = np.moveaxis(patch, -1, 0)
            nd = (NIR - R) / (NIR + R + 1e-6)
            nw = (G - NIR) / (G + NIR + 1e-6)
            nb = (S1 - NIR) / (S1 + NIR + 1e-6)
            edge = np.abs(np.diff(patch, axis=1)).mean()
            f = np.r_[patch.ravel(), patch.mean((0, 1)), patch.std((0, 1)),
                      nd.mean(), nw.mean(), nb.mean(), edge]
            feats.append(f)
            ndvi.append(nd.mean())
            labels.append(np.bincount(gt[i * p:(i + 1) * p, j * p:(j + 1) * p].ravel(),
                                      minlength=5).argmax())
    return np.array(feats), np.array(labels), np.array(ndvi), g


def purity(pred, truth):
    return sum(np.bincount(truth[pred == c]).max() for c in np.unique(pred)) / len(truth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=int, default=4, choices=[4, 6, 8])
    ap.add_argument("--variance", type=float, default=0.95)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--noise", type=float, default=0.015)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    img, gt = make_scene(a.seed, a.noise)
    X, y, ndvi, g = extract_features(img, gt, a.patch)
    Xs = StandardScaler().fit_transform(X)
    print(f"Patches: {len(X)} | features per patch: {X.shape[1]}")

    pca = PCA(n_components=a.variance, svd_solver="full").fit(Xs)
    Z = pca.transform(Xs)
    print(f"PCA: {X.shape[1]} -> {Z.shape[1]} dims "
          f"({X.shape[1] / Z.shape[1]:.1f}x), variance kept {pca.explained_variance_ratio_.sum():.1%}")

    t = time.perf_counter()
    lab = KMeans(a.k, n_init=10, random_state=a.seed).fit_predict(Z)
    t_pca = time.perf_counter() - t
    t = time.perf_counter()
    lab_raw = KMeans(a.k, n_init=10, random_state=a.seed).fit_predict(Xs)
    t_raw = time.perf_counter() - t

    print(f"Silhouette (PCA space): {silhouette_score(Z, lab):.3f}")
    print(f"Purity   PCA: {purity(lab, y):.1%} | raw: {purity(lab_raw, y):.1%}")
    print(f"ARI      PCA: {adjusted_rand_score(y, lab):.3f} | raw: {adjusted_rand_score(y, lab_raw):.3f}")
    print(f"K-means time  PCA: {t_pca * 1000:.0f} ms | raw: {t_raw * 1000:.0f} ms")
    print("\nCluster summary")
    for c in range(a.k):
        m = lab == c
        if m.any():
            dom = np.bincount(y[m]).argmax()
            print(f"  Cluster {c + 1}: {m.sum():4d} patches | {CLASSES[dom]:9s} "
                  f"| purity {np.bincount(y[m]).max() / m.sum():.0%} | mean NDVI {ndvi[m].mean():.2f}")

    # ---- figures ----
    fig, ax = plt.subplots(2, 3, figsize=(14, 8.5))
    ax[0, 0].imshow(np.clip(img[..., [3, 2, 1]] * 2.2, 0, 1)); ax[0, 0].set_title("False colour (NIR, R, G)")
    ax[0, 1].imshow(gt, cmap="tab10", vmin=0, vmax=9, interpolation="nearest"); ax[0, 1].set_title("Ground truth")
    ax[0, 2].imshow(lab.reshape(g, g), cmap="tab10", interpolation="nearest"); ax[0, 2].set_title("PCA + K-means clusters")
    for s in ax[0]: s.axis("off")
    r = pca.explained_variance_ratio_
    ax[1, 0].bar(range(1, len(r) + 1), r, label="per component")
    ax[1, 0].plot(range(1, len(r) + 1), np.cumsum(r), "o-", color="C1", label="cumulative")
    ax[1, 0].axhline(a.variance, ls="--", color="gray"); ax[1, 0].set_title("Explained variance")
    ax[1, 0].set_xlabel("Principal component"); ax[1, 0].legend()
    ax[1, 1].scatter(Z[:, 0], Z[:, 1], c=lab, cmap="tab10", s=12, alpha=.8)
    ax[1, 1].set_title("PC1 vs PC2 (coloured by cluster)")
    ax[1, 2].scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", vmin=0, vmax=9, s=12, alpha=.8)
    ax[1, 2].set_title("PC1 vs PC2 (coloured by true class)")
    plt.tight_layout(); plt.savefig("results.png", dpi=150)
    print("\nSaved results.png")
    plt.show()


if __name__ == "__main__":
    main()
