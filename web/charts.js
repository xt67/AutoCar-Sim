const BASE_OPTIONS = {
  responsive: true,
  maintainAspectRatio: false,
  interaction: { mode: 'index', intersect: false },
  plugins: {
    legend: {
      labels: {
        color: '#cbd5e1',
        font: { family: "'Inter', sans-serif", size: 12 },
        boxWidth: 12,
        padding: 14,
      },
    },
    tooltip: {
      backgroundColor: '#0a1019',
      titleColor: '#f8fafc',
      bodyColor: '#cbd5e1',
      borderColor: 'rgba(148,163,184,0.35)',
      borderWidth: 1,
      padding: 10,
      titleFont: { family: "'Space Grotesk', sans-serif", size: 13 },
      bodyFont: { family: "'JetBrains Mono', monospace", size: 12 },
    },
  },
  scales: {
    x: {
      grid: { color: 'rgba(148, 163, 184, 0.1)' },
      ticks: { color: '#94a3b8', font: { family: "'JetBrains Mono', monospace", size: 11 } },
      title: { display: true, color: '#94a3b8', font: { size: 11.5 } },
    },
    y: {
      grid: { color: 'rgba(148, 163, 184, 0.12)' },
      ticks: { color: '#94a3b8', font: { family: "'JetBrains Mono', monospace", size: 11 } },
      title: { display: true, color: '#94a3b8', font: { size: 11.5 } },
    },
  },
};

function mergeOpts(xTitle, yTitle, extra = {}) {
  return {
    ...BASE_OPTIONS,
    ...extra,
    scales: {
      x: { ...BASE_OPTIONS.scales.x, title: { ...BASE_OPTIONS.scales.x.title, text: xTitle }, ...(extra.scales?.x || {}) },
      y: { ...BASE_OPTIONS.scales.y, title: { ...BASE_OPTIONS.scales.y.title, text: yTitle }, ...(extra.scales?.y || {}) },
      ...(extra.scales?.y1 ? { y1: extra.scales.y1 } : {}),
    },
  };
}

let chartRefs = {};

function destroyChart(key) {
  if (chartRefs[key]) {
    chartRefs[key].destroy();
    chartRefs[key] = null;
  }
}

export function renderExperimentCharts({ histories, metrics, runs, mode }) {
  if (typeof Chart === 'undefined') return;

  const epochs = histories.baseline.loss.map((_, i) => `Epoch ${i + 1}`);

  // 1. Loss (MSE)
  destroyChart('loss');
  const lossDatasets = [];
  if (mode === 'both' || mode === 'baseline') {
    lossDatasets.push(
      { label: 'Baseline Train MSE', data: histories.baseline.loss, borderColor: '#38bdf8', backgroundColor: 'rgba(56,189,248,0.15)', tension: 0.25, borderWidth: 2.5, pointRadius: 4 },
      { label: 'Baseline Val MSE', data: histories.baseline.val_loss, borderColor: '#7dd3fc', borderDash: [5, 4], tension: 0.25, borderWidth: 2, pointRadius: 4 }
    );
  }
  if (mode === 'both' || mode === 'augmented') {
    lossDatasets.push(
      { label: 'Augmented Train MSE', data: histories.augmented.loss, borderColor: '#fb923c', backgroundColor: 'rgba(251,146,60,0.15)', tension: 0.25, borderWidth: 2.5, pointRadius: 4 },
      { label: 'Augmented Val MSE', data: histories.augmented.val_loss, borderColor: '#fdba74', borderDash: [5, 4], tension: 0.25, borderWidth: 2, pointRadius: 4 }
    );
  }
  chartRefs.loss = new Chart(document.getElementById('chart-loss'), {
    type: 'line',
    data: { labels: epochs, datasets: lossDatasets },
    options: mergeOpts('Training Epoch', 'Mean Squared Error (MSE)', { scales: { y: { beginAtZero: true } } }),
  });

  // 2. MAE
  destroyChart('mae');
  const maeDatasets = [];
  if (mode === 'both' || mode === 'baseline') {
    maeDatasets.push(
      { label: 'Baseline Train MAE', data: histories.baseline.mae, borderColor: '#38bdf8', tension: 0.25, borderWidth: 2.5, pointRadius: 4 },
      { label: 'Baseline Val MAE', data: histories.baseline.val_mae, borderColor: '#7dd3fc', borderDash: [5, 4], tension: 0.25, borderWidth: 2, pointRadius: 4 }
    );
  }
  if (mode === 'both' || mode === 'augmented') {
    maeDatasets.push(
      { label: 'Augmented Train MAE', data: histories.augmented.mae, borderColor: '#fb923c', tension: 0.25, borderWidth: 2.5, pointRadius: 4 },
      { label: 'Augmented Val MAE', data: histories.augmented.val_mae, borderColor: '#fdba74', borderDash: [5, 4], tension: 0.25, borderWidth: 2, pointRadius: 4 }
    );
  }
  chartRefs.mae = new Chart(document.getElementById('chart-mae'), {
    type: 'line',
    data: { labels: epochs, datasets: maeDatasets },
    options: mergeOpts('Training Epoch', 'Mean Absolute Error (MAE)', { scales: { y: { beginAtZero: true } } }),
  });

  // 3. Offline Val vs Test comparison
  destroyChart('offline');
  chartRefs.offline = new Chart(document.getElementById('chart-offline-bar'), {
    type: 'bar',
    data: {
      labels: ['Val MAE', 'Test MAE', 'Val MSE', 'Test MSE'],
      datasets: [
        {
          label: 'Baseline (210 train samples)',
          data: [metrics.baseline.val.mae, metrics.baseline.test.mae, metrics.baseline.val.mse, metrics.baseline.test.mse],
          backgroundColor: 'rgba(56, 189, 248, 0.78)',
          borderColor: '#38bdf8',
          borderWidth: 1,
          borderRadius: 6,
        },
        {
          label: 'Augmented (512 train samples)',
          data: [metrics.augmented.val.mae, metrics.augmented.test.mae, metrics.augmented.val.mse, metrics.augmented.test.mse],
          backgroundColor: 'rgba(251, 146, 60, 0.78)',
          borderColor: '#fb923c',
          borderWidth: 1,
          borderRadius: 6,
        },
      ],
    },
    options: mergeOpts('Metric (n = 45 split)', 'Error Value (lower is better)', { scales: { y: { beginAtZero: true } } }),
  });

  // 4. Closed-loop CARLA Distance vs Collisions
  destroyChart('carla');
  const filteredRuns = mode === 'both'
    ? runs
    : runs.filter((r) => r.model.includes(`/${mode}/`));

  const runLabels = filteredRuns.map((r) => `${r.model.includes('baseline') ? 'Base' : 'Aug'} S${r.seed}`);
  chartRefs.carla = new Chart(document.getElementById('chart-carla-bar'), {
    type: 'bar',
    data: {
      labels: runLabels,
      datasets: [
        {
          label: 'Distance Driven (m)',
          data: filteredRuns.map((r) => Number(r.metrics.distance_m.toFixed(2))),
          backgroundColor: 'rgba(52, 211, 153, 0.78)',
          borderColor: '#34d399',
          borderWidth: 1,
          borderRadius: 6,
          yAxisID: 'y',
        },
        {
          label: 'Collision-Flagged Frames',
          data: filteredRuns.map((r) => r.metrics.collisions),
          backgroundColor: 'rgba(248, 113, 113, 0.78)',
          borderColor: '#f87171',
          borderWidth: 1,
          borderRadius: 6,
          yAxisID: 'y1',
        },
      ],
    },
    options: mergeOpts('CARLA 0.9.16 Run (Seed)', 'Distance Driven (m)', {
      scales: {
        y: { beginAtZero: true, max: 110 },
        y1: {
          position: 'right',
          beginAtZero: true,
          max: 210,
          grid: { drawOnChartArea: false },
          ticks: { color: '#fca5a5', font: { family: "'JetBrains Mono', monospace", size: 11 } },
          title: { display: true, text: 'Collision Frames (of 300)', color: '#fca5a5', font: { size: 11.5 } },
        },
      },
    }),
  });
}

export function renderDatasetHistogram(summary) {
  if (typeof Chart === 'undefined' || !summary) return;
  destroyChart('hist');
  const labels = summary.steering.counts.map((_, i) => {
    const lo = summary.steering.bins[i].toFixed(2);
    const hi = summary.steering.bins[i + 1].toFixed(2);
    return `${lo}..${hi}`;
  });

  chartRefs.hist = new Chart(document.getElementById('chart-steering-hist'), {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Frame Count',
        data: summary.steering.counts,
        backgroundColor: 'rgba(56, 189, 248, 0.75)',
        borderColor: '#38bdf8',
        borderWidth: 1,
        borderRadius: 4,
      }],
    },
    options: mergeOpts('Steering Angle Bin [-0.50 to +0.50]', 'Samples', {
      plugins: { ...BASE_OPTIONS.plugins, legend: { display: false } },
      scales: {
        x: { ticks: { maxRotation: 45, minRotation: 30, font: { size: 10 } } },
        y: { beginAtZero: true },
      },
    }),
  });
}
