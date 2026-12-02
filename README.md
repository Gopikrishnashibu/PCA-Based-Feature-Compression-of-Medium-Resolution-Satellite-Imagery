# PCA-Based Feature Compression of Medium-Resolution Satellite Imagery
CSE 396 Unsupervised Learning | SIH26142

Two ways to run the same pipeline (features -> PCA -> clustering):

## 1. Interactive web demo (`index.html`)
Open the folder in VS Code, install the **Live Server** extension, right-click `index.html` -> *Open with Live Server*.
(Double-clicking the file also works; no install or internet needed.)

## 2. Python / scikit-learn version (`main.py`)
```
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py                # options: --patch 8 --variance 0.9 --k 6 --noise 0.03
```
Prints the metrics and saves `results.png`.

## Using real imagery
Replace `make_scene()` in `main.py` with code that returns an `(H, W, 6)` array (e.g. read Sentinel-2 bands with `rasterio`) and a label map for evaluation (or drop the evaluation lines).
