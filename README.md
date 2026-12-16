<h1 align="center">AutoCar-Sim</h1>
<p align="center"><strong>CARLA · Behavioral cloning · 3D CNN · Vercel Dashboard</strong></p>
<p align="center"><a href="https://autocar-sim.vercel.app"><b>Explore the 3D dashboard ↗</b></a></p>

See how a convolutional network learns steering from CARLA driving demonstrations. Watch camera frames flow through the interactive 3D CNN pipeline, explore 3D CARLA runs, and inspect training curves in the [Vercel dashboard](https://autocar-sim.vercel.app).

![Driving experiment dashboard](docs/images/screenshot_dashboard.png)

The hosted dashboard displays saved runs. Legacy runs without a saved test split cannot establish performance on unseen data.

## Follow a driving experiment

| Step | What to inspect |
| --- | --- |
| Collect | Record camera frames and steering commands from manual driving or CARLA autopilot. |
| Train | Fit a convolutional network to predict steering from the images. |
| Compare | Follow validation loss and mean absolute error across epochs. |
| Drive | Run a checkpoint in CARLA to see how small steering errors compound over time. |

**Try the dashboard first** · Choose a saved experiment and compare the training and validation curves. A widening gap can indicate overfitting. Use the [simulation recording](docs/images/demo.gif) to see the driving view.

The dashboard runs independently of the simulator. Collecting new drives requires a running CARLA instance and a matching Python client.

## Run locally

Serve the 3D web dashboard locally (`web/`):

```sh
python -m http.server 8080 --directory web
```

Or run the legacy local Streamlit dashboard and Python pipeline:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app/dashboard.py
```

For data collection and driving, use the full CARLA setup. [Training view](docs/images/screenshot_training.png) · [Simulation](docs/images/demo.gif) ·
[Detailed setup and technical notes](https://github.com/xt67/AutoCar-Sim/blob/a4c7e649223c63e467ce8efa03a513652b6b2862/README.md)

