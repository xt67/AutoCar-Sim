# Vercel 3D Research Dashboard

Deploy on Vercel with Root Directory `.` (using the root `vercel.json`) or Root Directory `web` (using `web/vercel.json`) and framework `Other`. No build command or secrets are needed.

Serve locally with:

```sh
python -m http.server 8080 --directory web
```

## Included 3D Views & Data
- **3D Neural Network (`web/cnn3d.js`)**: Interactive Three.js visualizer for `NVIDIA End-to-End` (`src/model.py`) and `Light CNN` showing real camera frames (`data/collected/images/000000.png`–`000002.png`) passing through `src/preprocess.py` cropping (`640×480 → 66×200×3`), convolutional feature maps, dense layers, and a live steering wheel output.
- **3D CARLA Run & DQN Views (`web/carla3d.js`)**: Interactive Three.js closed-loop replay across all 6 recorded runs in `docs/validation/carla-20261111.json` (`web/runs.json`) plus the 9-action DQN steering landscape (`src/rl_baseline.py`, `src/visualize_3d.py`).
- **Charts & Metrics (`web/charts.js`)**: Interactive Chart.js visualizations of `logs/baseline/*`, `logs/augmented/*`, `docs/validation/carla-20261111.json`, and `data/collected/telemetry.csv`.

The local Python simulator, TensorFlow training pipeline (`src/`), tests (`tests/`), and Streamlit app (`app/dashboard.py`) remain unchanged.
