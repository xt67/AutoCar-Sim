import { initCnn3D } from './cnn3d.js';
import { initCarla3D, initDqn3D } from './carla3d.js';
import { renderExperimentCharts, renderDatasetHistogram } from './charts.js';

const fmt = (v, n = 4) => Number(v).toFixed(n);

function renderKPIs({ histories, metrics, runs, mode }) {
  const host = document.getElementById('kpi-grid');
  if (!host) return;

  let cards = [];
  if (mode === 'both') {
    const baseClean = runs.filter((r) => r.model.includes('/baseline/') && r.metrics.collisions === 0).length;
    const augClean = runs.filter((r) => r.model.includes('/augmented/') && r.metrics.collisions === 0).length;
    cards = [
      ['Baseline Best Val Loss', fmt(metrics.baseline.best_val_loss), `Test MAE ${fmt(metrics.baseline.test.mae)} · 210 train`, 'accent-cyan'],
      ['Augmented Best Val Loss', fmt(metrics.augmented.best_val_loss), `Test MAE ${fmt(metrics.augmented.test.mae)} · 512 train`, 'accent-amber'],
      ['Baseline CARLA Clean Runs', `${baseClean} / 3`, 'Avg 93.0 m · 22.38 km/h · 0 collisions', 'accent-green'],
      ['Augmented CARLA Clean Runs', `${augClean} / 3`, '130–183 collision flags · 30–47 m', 'accent-red'],
    ];
  } else {
    const m = metrics[mode];
    const h = histories[mode];
    const sel = runs.filter((r) => r.model.includes(`/${mode}/`));
    const clean = sel.filter((r) => r.metrics.collisions === 0).length;
    const avgDist = sel.reduce((a, r) => a + r.metrics.distance_m, 0) / sel.length;
    cards = [
      ['Best Validation Loss (MSE)', fmt(Math.min(...h.val_loss)), `Final Val Loss ${fmt(h.val_loss.at(-1))}`, 'accent-cyan'],
      ['Test MAE / MSE', `${fmt(m.test.mae)} / ${fmt(m.test.mse)}`, `Evaluated on ${m.test.n} samples`, 'accent-amber'],
      ['Train / Val / Test Samples', `${m.train_samples} / ${m.val_samples} / ${m.test_samples}`, `${m.epochs_run} epochs · ${m.elapsed_seconds.toFixed(2)}s`, ''],
      ['CARLA Collision-Free Runs', `${clean} / ${sel.length}`, `Avg distance ${avgDist.toFixed(1)} m`, clean === sel.length ? 'accent-green' : 'accent-red'],
    ];
  }

  host.innerHTML = cards.map(([title, val, sub, cls]) => `
    <div class="kpi-card">
      <span>${title}</span>
      <strong class="${cls}">${val}</strong>
      <small>${sub}</small>
    </div>
  `).join('');
}

function renderRunsTable(runs, mode) {
  const tbody = document.getElementById('runs-tbody');
  if (!tbody) return;
  const filtered = mode === 'both' ? runs : runs.filter((r) => r.model.includes(`/${mode}/`));

  tbody.innerHTML = filtered.map((r) => {
    const isBase = r.model.includes('/baseline/');
    const m = r.metrics;
    const collCls = m.collisions === 0 ? 'status-pass' : 'status-warn';
    return `
      <tr>
        <td><strong class="${isBase ? 'accent-cyan' : 'accent-amber'}">${isBase ? 'Baseline' : 'Augmented'}</strong></td>
        <td>${r.seed}</td>
        <td>${r.spawn_index}</td>
        <td>${m.frames}</td>
        <td>${fmt(m.avg_speed_kmh, 2)} km/h</td>
        <td>${fmt(m.max_speed_kmh, 2)} km/h</td>
        <td>${fmt(m.distance_m, 2)} m</td>
        <td>${fmt(m.steering_smoothness_mad, 4)}</td>
        <td><span class="status-chip ${collCls}">${m.collisions}</span></td>
        <td>${m.lane_invasions}</td>
      </tr>
    `;
  }).join('');
}

function renderDatasetKPIs(summary) {
  const host = document.getElementById('dataset-kpis');
  if (!host || !summary) return;
  const items = [
    ['Samples', `${summary.total_samples}`],
    ['Steer Range', `${summary.steering.min.toFixed(2)} to ${summary.steering.max.toFixed(2)}`],
    ['Steer Mean / Std', `${summary.steering.mean.toFixed(3)} / ${summary.steering.std.toFixed(3)}`],
    ['Speed / Flags', `${summary.speed_kmh.mean.toFixed(0)} km/h · 0 flags`],
  ];
  host.innerHTML = items.map(([k, v]) => `<div class="hud-item"><span>${k}</span><strong>${v}</strong></div>`).join('');
}

async function fetchJson(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`Failed to fetch ${path}`);
  return res.json();
}

async function boot() {
  initCnn3D({ onLayerSelect: () => {} });
  initDqn3D();

  try {
    const [baseHist, augHist, runs, baseMetrics, augMetrics, telemetrySummary] = await Promise.all([
      fetchJson('baseline.json'),
      fetchJson('augmented.json'),
      fetchJson('runs.json'),
      fetchJson('metrics/baseline_metrics.json'),
      fetchJson('metrics/augmented_metrics.json'),
      fetchJson('metrics/telemetry_summary.json'),
    ]);

    const bundle = {
      histories: { baseline: baseHist, augmented: augHist },
      metrics: { baseline: baseMetrics, augmented: augMetrics },
      runs,
    };

    initCarla3D(runs);
    renderDatasetKPIs(telemetrySummary);
    renderDatasetHistogram(telemetrySummary);

    const expSelect = document.getElementById('experiment-select');
    const updateAll = () => {
      const mode = expSelect?.value || 'both';
      renderKPIs({ ...bundle, mode });
      renderExperimentCharts({ ...bundle, mode });
      renderRunsTable(runs, mode);
    };

    expSelect?.addEventListener('change', updateAll);
    updateAll();
  } catch (err) {
    console.error(err);
  }
}

boot();
