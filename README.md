<h1 align="center">AutoCar-Sim</h1>
<p align="center"><a href="https://xt67-autocar-sim.streamlit.app/"><b>Explore the dashboard ↗</b></a></p>

See how a convolutional network learns steering from CARLA driving demonstrations. Compare training curves and inspect recorded experiments in the browser.

![Driving experiment dashboard](docs/images/screenshot_dashboard.png)

The hosted dashboard displays saved runs. Legacy runs without a saved test split cannot establish performance on unseen data.

### Run locally

```sh
python -m pip install -r requirements.txt
python -m streamlit run app/dashboard.py
```

For data collection and driving, use the full CARLA setup. [Training view](docs/images/screenshot_training.png) · [Simulation](docs/images/demo.gif) ·
[Detailed setup and technical notes](https://github.com/xt67/AutoCar-Sim/blob/a4c7e649223c63e467ce8efa03a513652b6b2862/README.md)
