import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export const ARCHITECTURES = {
  nvidia: {
    name: 'NVIDIA End-to-End (src/model.py)',
    totalParams: '252,219',
    layers: [
      {
        id: 'raw', name: 'Raw Camera', badge: 'CAMERA', kind: 'raw',
        h: 480, w: 640, c: 3, shape: '480 × 640 × 3',
        op: 'CARLA Front RGB Sensor (FOV 90°)', act: 'uint8 [0, 255]', params: '0',
        desc: 'Original 640×480 RGB camera frame captured before preprocessing.'
      },
      {
        id: 'input', name: 'Preprocessed Input', badge: 'INPUT', kind: 'input',
        h: 66, w: 200, c: 3, shape: '66 × 200 × 3',
        op: 'Crop y:[35%–88%], Resize (200×66)', act: 'float32 [-1, 1]', params: '0',
        desc: 'Removes top 35% sky and bottom 12% car hood, then normalizes pixel values to [-1, 1].'
      },
      {
        id: 'conv1', name: 'Conv2D 1', badge: 'CONV', kind: 'conv',
        h: 31, w: 98, c: 24, shape: '31 × 98 × 24',
        op: '24 filters · 5×5 · stride 2×2 · valid', act: 'ReLU', params: '1,824',
        desc: 'First spatial convolution extracts low-level lane edges and road contrast gradients.'
      },
      {
        id: 'conv2', name: 'Conv2D 2', badge: 'CONV', kind: 'conv',
        h: 14, w: 47, c: 36, shape: '14 × 47 × 36',
        op: '36 filters · 5×5 · stride 2×2 · valid', act: 'ReLU', params: '21,636',
        desc: 'Downsamples spatial map while learning lane boundary segments and curvature.'
      },
      {
        id: 'conv3', name: 'Conv2D 3', badge: 'CONV', kind: 'conv',
        h: 5, w: 22, c: 48, shape: '5 × 22 × 48',
        op: '48 filters · 5×5 · stride 2×2 · valid', act: 'ReLU', params: '43,248',
        desc: 'Aggregates multi-lane corridor geometry across the cropped road horizon.'
      },
      {
        id: 'conv4', name: 'Conv2D 4', badge: 'CONV', kind: 'conv',
        h: 3, w: 20, c: 64, shape: '3 × 20 × 64',
        op: '64 filters · 3×3 · stride 1×1 · valid', act: 'ReLU', params: '27,712',
        desc: 'Refines high-level drivable-path features without strided downsampling.'
      },
      {
        id: 'conv5', name: 'Conv2D 5', badge: 'CONV', kind: 'conv',
        h: 1, w: 18, c: 64, shape: '1 × 18 × 64',
        op: '64 filters · 3×3 · stride 1×1 · valid', act: 'ReLU', params: '36,928',
        desc: 'Final convolutional bottleneck compressing the road into 1×18×64 lateral descriptors.'
      },
      {
        id: 'flatten', name: 'Flatten', badge: 'FLATTEN', kind: 'flat',
        h: 1, w: 1, c: 1152, shape: '1,152',
        op: 'Reshape (1 × 18 × 64 → 1,152)', act: 'None', params: '0',
        desc: 'Unrolls all 64 spatial feature maps into a 1,152-element feature vector.'
      },
      {
        id: 'dense1', name: 'Dense 100', badge: 'DENSE', kind: 'dense',
        h: 1, w: 1, c: 100, shape: '100 (+ Dropout 0.2)',
        op: 'Fully Connected (1,152 → 100)', act: 'ReLU', params: '115,300',
        desc: 'Combines spatial lane descriptors into global steering representations.'
      },
      {
        id: 'dense2', name: 'Dense 50', badge: 'DENSE', kind: 'dense',
        h: 1, w: 1, c: 50, shape: '50',
        op: 'Fully Connected (100 → 50)', act: 'ReLU', params: '5,050',
        desc: 'Compresses control representation toward continuous steering regression.'
      },
      {
        id: 'dense3', name: 'Dense 10', badge: 'DENSE', kind: 'dense',
        h: 1, w: 1, c: 10, shape: '10',
        op: 'Fully Connected (50 → 10)', act: 'ReLU', params: '510',
        desc: 'Final hidden steering projection layer before single scalar output.'
      },
      {
        id: 'output', name: 'Steering Output', badge: 'OUTPUT', kind: 'output',
        h: 1, w: 1, c: 1, shape: '1 (scalar)',
        op: 'Linear Regression (10 → 1)', act: 'Linear [-1, 1]', params: '11',
        desc: 'Predicted normalized steering command (-1.0 full left to +1.0 full right).'
      }
    ]
  },
  light: {
    name: 'Light CNN (Logged Baseline & Augmented)',
    totalParams: '842,913',
    layers: [
      {
        id: 'raw', name: 'Raw Camera', badge: 'CAMERA', kind: 'raw',
        h: 480, w: 640, c: 3, shape: '480 × 640 × 3',
        op: 'CARLA Front RGB Sensor (FOV 90°)', act: 'uint8 [0, 255]', params: '0',
        desc: 'Original 640×480 RGB camera frame captured before preprocessing.'
      },
      {
        id: 'input', name: 'Preprocessed Input', badge: 'INPUT', kind: 'input',
        h: 66, w: 200, c: 3, shape: '66 × 200 × 3',
        op: 'Crop y:[35%–88%], Resize (200×66)', act: 'float32 [-1, 1]', params: '0',
        desc: 'Removes top 35% sky and bottom 12% car hood, then normalizes pixel values to [-1, 1].'
      },
      {
        id: 'conv1', name: 'Conv2D 1 + Pool', badge: 'CONV', kind: 'conv',
        h: 33, w: 100, c: 16, shape: '33 × 100 × 16',
        op: '16 filters · 3×3 same + MaxPool 2×2', act: 'ReLU', params: '448',
        desc: 'Fast 3×3 convolution followed by 2×2 max pooling to halve spatial dimensions.'
      },
      {
        id: 'conv2', name: 'Conv2D 2 + Pool', badge: 'CONV', kind: 'conv',
        h: 16, w: 50, c: 32, shape: '16 × 50 × 32',
        op: '32 filters · 3×3 same + MaxPool 2×2', act: 'ReLU', params: '4,640',
        desc: 'Extracts mid-level lane and road shoulder features across 32 feature maps.'
      },
      {
        id: 'conv3', name: 'Conv2D 3 + Pool', badge: 'CONV', kind: 'conv',
        h: 8, w: 25, c: 64, shape: '8 × 25 × 64',
        op: '64 filters · 3×3 same + MaxPool 2×2', act: 'ReLU', params: '18,496',
        desc: 'Deepest spatial feature tensor (8×25×64) used in logged baseline/augmented runs.'
      },
      {
        id: 'flatten', name: 'Flatten', badge: 'FLATTEN', kind: 'flat',
        h: 1, w: 1, c: 12800, shape: '12,800',
        op: 'Reshape (8 × 25 × 64 → 12,800)', act: 'None', params: '0',
        desc: 'Flattens 64 spatial channels into a 12,800-dimensional vector.'
      },
      {
        id: 'dense1', name: 'Dense 64', badge: 'DENSE', kind: 'dense',
        h: 1, w: 1, c: 64, shape: '64 (+ Dropout 0.3)',
        op: 'Fully Connected (12,800 → 64)', act: 'ReLU', params: '819,264',
        desc: 'Single hidden dense layer with 0.3 dropout before final steering regression.'
      },
      {
        id: 'output', name: 'Steering Output', badge: 'OUTPUT', kind: 'output',
        h: 1, w: 1, c: 1, shape: '1 (scalar)',
        op: 'Linear Regression (64 → 1)', act: 'Linear [-1, 1]', params: '65',
        desc: 'Predicted normalized steering command (-1.0 full left to +1.0 full right).'
      }
    ]
  }
};

export const SAMPLE_FRAMES = [
  { id: 0, src: 'assets/frame_000000.png', label: 'Frame #000000', steering: -0.0176 },
  { id: 1, src: 'assets/frame_000001.png', label: 'Frame #000001', steering: -0.4228 },
  { id: 2, src: 'assets/frame_000002.png', label: 'Frame #000002', steering: -0.2036 },
];

const COLORS = {
  raw: 0x38bdf8,
  input: 0x0ea5e9,
  conv: 0xfb923c,
  flat: 0xa78bfa,
  dense: 0x34d399,
  output: 0xf87171,
};

function makeLabelSprite(title, subtitle, accentHex) {
  const canvas = document.createElement('canvas');
  canvas.width = 360;
  canvas.height = 96;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = 'rgba(10, 16, 25, 0.88)';
  ctx.strokeStyle = accentHex;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.roundRect(6, 6, 348, 84, 14);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 26px "Space Grotesk", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(title, 180, 42);

  ctx.fillStyle = '#94a3b8';
  ctx.font = '20px "JetBrains Mono", monospace';
  ctx.fillText(subtitle, 180, 72);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(2.5, 0.67, 1);
  return sprite;
}

function buildFeatureCanvases(img) {
  // 1. Raw with crop ROI box
  const rawCanvas = document.getElementById('pipe-raw');
  const rawCtx = rawCanvas.getContext('2d');
  rawCtx.clearRect(0, 0, rawCanvas.width, rawCanvas.height);
  rawCtx.drawImage(img, 0, 0, rawCanvas.width, rawCanvas.height);
  const yTop = Math.round(rawCanvas.height * 0.35);
  const yBot = Math.round(rawCanvas.height * 0.88);
  rawCtx.fillStyle = 'rgba(7, 11, 18, 0.55)';
  rawCtx.fillRect(0, 0, rawCanvas.width, yTop);
  rawCtx.fillRect(0, yBot, rawCanvas.width, rawCanvas.height - yBot);
  rawCtx.strokeStyle = '#38bdf8';
  rawCtx.lineWidth = 2;
  rawCtx.strokeRect(2, yTop, rawCanvas.width - 4, yBot - yTop);

  // 2. Cropped 200x66 input
  const cropCanvas = document.getElementById('pipe-crop');
  const cropCtx = cropCanvas.getContext('2d');
  const sy = Math.round(img.height * 0.35);
  const sh = Math.round(img.height * (0.88 - 0.35));
  cropCtx.drawImage(img, 0, sy, img.width, sh, 0, 0, 200, 66);

  // 3. Conv1 vertical/lane edge response via Sobel-X
  const srcData = cropCtx.getImageData(0, 0, 200, 66);
  const px = srcData.data;
  const gray = new Float32Array(200 * 66);
  for (let i = 0; i < 200 * 66; i++) {
    gray[i] = (px[i * 4] * 0.299 + px[i * 4 + 1] * 0.587 + px[i * 4 + 2] * 0.114) / 255;
  }

  const conv1Canvas = document.getElementById('pipe-conv1');
  const c1Ctx = conv1Canvas.getContext('2d');
  const c1Img = c1Ctx.createImageData(200, 66);
  const conv3Canvas = document.getElementById('pipe-conv3');
  const c3Ctx = conv3Canvas.getContext('2d');
  const c3Img = c3Ctx.createImageData(200, 66);

  for (let y = 1; y < 65; y++) {
    for (let x = 1; x < 199; x++) {
      const idx = y * 200 + x;
      const gx = -gray[idx - 201] - 2 * gray[idx - 1] - gray[idx + 199] +
                  gray[idx - 199] + 2 * gray[idx + 1] + gray[idx + 201];
      const gy = -gray[idx - 201] - 2 * gray[idx - 200] - gray[idx - 199] +
                  gray[idx + 199] + 2 * gray[idx + 200] + gray[idx + 201];
      const mag = Math.min(1, Math.sqrt(gx * gx + gy * gy) * 1.9);
      const o = idx * 4;
      // Orange-amber activation map
      c1Img.data[o] = Math.round(18 + mag * 237);
      c1Img.data[o + 1] = Math.round(28 + mag * 140);
      c1Img.data[o + 2] = Math.round(48 + mag * 35);
      c1Img.data[o + 3] = 255;

      // Deep salience heatmap (emerald/cyan)
      const sal = Math.min(1, Math.pow(mag, 0.75) * (0.65 + 0.35 * (y / 66)));
      c3Img.data[o] = Math.round(10 + sal * 45);
      c3Img.data[o + 1] = Math.round(24 + sal * 210);
      c3Img.data[o + 2] = Math.round(42 + sal * 165);
      c3Img.data[o + 3] = 255;
    }
  }
  c1Ctx.putImageData(c1Img, 0, 0);
  c3Ctx.putImageData(c3Img, 0, 0);

  return { rawCanvas, cropCanvas, conv1Canvas, conv3Canvas };
}

export function initCnn3D({ onLayerSelect }) {
  const wrap = document.getElementById('cnn-canvas-wrap');
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x070b12, 0.015);

  const camera = new THREE.PerspectiveCamera(42, wrap.clientWidth / wrap.clientHeight, 0.1, 160);
  camera.position.set(1.5, 6.2, 22.5);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);
  wrap.innerHTML = '';
  wrap.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.target.set(0, 0.3, 0);

  // Lighting
  scene.add(new THREE.AmbientLight(0xdbeafe, 0.85));
  const key = new THREE.DirectionalLight(0xffffff, 1.15);
  key.position.set(10, 16, 14);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0x38bdf8, 0.65);
  rim.position.set(-14, -6, -10);
  scene.add(rim);

  // Subtle floor grid
  const grid = new THREE.GridHelper(46, 46, 0x1e293b, 0x0f172a);
  grid.position.y = -3.4;
  scene.add(grid);

  const networkGroup = new THREE.Group();
  scene.add(networkGroup);

  const packetGroup = new THREE.Group();
  scene.add(packetGroup);

  let state = {
    archKey: 'nvidia',
    frameIdx: 0,
    playing: true,
    speed: 1,
    progress: 0, // 0 .. layers.length - 1
    selectedIdx: 0,
    layerObjects: [],
    layerPositions: [],
    textures: null,
    steeringWheel: null,
  };

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();

  function createTexturesFromImage(img) {
    const canvases = buildFeatureCanvases(img);
    const makeTex = (c) => {
      const t = new THREE.CanvasTexture(c);
      t.colorSpace = THREE.SRGBColorSpace;
      t.needsUpdate = true;
      return t;
    };
    state.textures = {
      raw: makeTex(canvases.rawCanvas),
      crop: makeTex(canvases.cropCanvas),
      conv1: makeTex(canvases.conv1Canvas),
      conv3: makeTex(canvases.conv3Canvas),
    };
    rebuildScene();
  }

  function loadFrame(idx) {
    state.frameIdx = idx;
    const frame = SAMPLE_FRAMES[idx] || SAMPLE_FRAMES[0];
    const img = new Image();
    img.onload = () => createTexturesFromImage(img);
    img.src = frame.src;
    updateSteeringGauge(frame.steering);
  }

  function updateSteeringGauge(steer) {
    const gaugeVal = document.getElementById('gauge-val');
    const barFill = document.getElementById('steer-bar-fill');
    if (gaugeVal) gaugeVal.textContent = steer.toFixed(4);
    if (barFill) {
      const pct = Math.min(50, Math.abs(steer) * 50);
      if (steer < 0) {
        barFill.style.left = `${50 - pct}%`;
        barFill.style.width = `${pct}%`;
      } else {
        barFill.style.left = '50%';
        barFill.style.width = `${pct}%`;
      }
    }
  }

  function rebuildScene() {
    while (networkGroup.children.length) networkGroup.remove(networkGroup.children[0]);
    while (packetGroup.children.length) packetGroup.remove(packetGroup.children[0]);
    state.layerObjects = [];
    state.layerPositions = [];
    state.steeringWheel = null;

    const arch = ARCHITECTURES[state.archKey];
    const layers = arch.layers;
    const spacing = arch.layers.length > 9 ? 2.65 : 3.5;
    const startX = -((layers.length - 1) * spacing) / 2;

    layers.forEach((layer, i) => {
      const x = startX + i * spacing;
      const pos = new THREE.Vector3(x, 0, 0);
      state.layerPositions.push(pos);

      const group = new THREE.Group();
      group.position.copy(pos);
      const color = COLORS[layer.kind];
      const hexStr = '#' + color.toString(16).padStart(6, '0');

      const hitBoxes = [];

      if (layer.kind === 'raw' || layer.kind === 'input') {
        const w = layer.kind === 'raw' ? 2.3 : 2.15;
        const h = layer.kind === 'raw' ? 1.7 : 0.95;
        const tex = layer.kind === 'raw' ? state.textures?.raw : state.textures?.crop;
        const plane = new THREE.Mesh(
          new THREE.BoxGeometry(0.14, h, w),
          new THREE.MeshStandardMaterial({
            map: tex || null,
            color: tex ? 0xffffff : color,
            roughness: 0.35,
            metalness: 0.1,
            emissive: color,
            emissiveIntensity: 0.12,
          })
        );
        plane.userData.layerIndex = i;
        group.add(plane);
        hitBoxes.push(plane);

        const edges = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.BoxGeometry(0.18, h + 0.06, w + 0.06)),
          new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.8 })
        );
        group.add(edges);
      } else if (layer.kind === 'conv') {
        const h = Math.max(0.65, Math.min(2.1, layer.h / 24));
        const d = Math.max(0.9, Math.min(2.4, layer.w / 42));
        const slices = Math.min(6, Math.max(3, Math.round(layer.c / 10)));
        const sliceGap = 0.16;
        const tex = i <= 3 ? state.textures?.conv1 : state.textures?.conv3;

        for (let s = 0; s < slices; s++) {
          const sx = (s - (slices - 1) / 2) * sliceGap;
          const m = new THREE.Mesh(
            new THREE.BoxGeometry(0.08, h, d),
            new THREE.MeshStandardMaterial({
              map: s === slices - 1 && tex ? tex : null,
              color: s === slices - 1 && tex ? 0xffffff : color,
              transparent: true,
              opacity: s === slices - 1 ? 0.92 : 0.55,
              emissive: color,
              emissiveIntensity: 0.18,
              roughness: 0.35,
            })
          );
          m.position.x = sx;
          m.userData.layerIndex = i;
          group.add(m);
          hitBoxes.push(m);
        }
      } else if (layer.kind === 'flat') {
        const col = new THREE.Mesh(
          new THREE.CylinderGeometry(0.16, 0.16, 2.5, 16),
          new THREE.MeshStandardMaterial({
            color, emissive: color, emissiveIntensity: 0.25, roughness: 0.3
          })
        );
        col.userData.layerIndex = i;
        group.add(col);
        hitBoxes.push(col);
      } else if (layer.kind === 'dense') {
        const count = Math.min(7, Math.max(3, Math.round(Math.log2(layer.c) + 1)));
        const span = 2.2;
        for (let n = 0; n < count; n++) {
          const ny = ((n / (count - 1)) - 0.5) * span;
          const node = new THREE.Mesh(
            new THREE.SphereGeometry(0.16, 18, 18),
            new THREE.MeshStandardMaterial({
              color, emissive: color, emissiveIntensity: 0.25, roughness: 0.25, metalness: 0.2
            })
          );
          node.position.y = ny;
          node.userData.layerIndex = i;
          group.add(node);
          hitBoxes.push(node);
        }
      } else if (layer.kind === 'output') {
        // 3D Steering wheel + indicator
        const wheelGroup = new THREE.Group();
        const rimMesh = new THREE.Mesh(
          new THREE.TorusGeometry(0.85, 0.09, 16, 48),
          new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.3, metalness: 0.4, roughness: 0.25 })
        );
        rimMesh.rotation.y = Math.PI / 2;
        wheelGroup.add(rimMesh);

        const spoke1 = new THREE.Mesh(
          new THREE.BoxGeometry(0.08, 0.1, 1.6),
          new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.5, roughness: 0.3 })
        );
        wheelGroup.add(spoke1);

        const spoke2 = new THREE.Mesh(
          new THREE.BoxGeometry(0.08, 0.8, 0.1),
          new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.5, roughness: 0.3 })
        );
        spoke2.position.y = -0.4;
        wheelGroup.add(spoke2);

        const marker = new THREE.Mesh(
          new THREE.BoxGeometry(0.14, 0.18, 0.14),
          new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x38bdf8, emissiveIntensity: 0.6 })
        );
        marker.position.y = 0.85;
        wheelGroup.add(marker);

        rimMesh.userData.layerIndex = i;
        hitBoxes.push(rimMesh);
        group.add(wheelGroup);
        state.steeringWheel = wheelGroup;
      }

      // Alternating label height to avoid overlap
      const label = makeLabelSprite(layer.name, layer.shape, hexStr);
      label.position.set(0, i % 2 === 0 ? 2.25 : -2.35, 0);
      group.add(label);

      // Connection lines to next layer
      if (i < layers.length - 1) {
        const nextX = spacing;
        const pts = [
          new THREE.Vector3(0.35, 0.45, 0.35), new THREE.Vector3(nextX - 0.35, 0.2, 0.2),
          new THREE.Vector3(0.35, -0.45, -0.35), new THREE.Vector3(nextX - 0.35, -0.2, -0.2),
          new THREE.Vector3(0.35, 0, 0), new THREE.Vector3(nextX - 0.35, 0, 0),
        ];
        const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
        const lineMat = new THREE.LineBasicMaterial({ color: 0x334155, transparent: true, opacity: 0.7 });
        group.add(new THREE.LineSegments(lineGeo, lineMat));
      }

      networkGroup.add(group);
      state.layerObjects.push({ group, hitBoxes, layer, baseColor: color });
    });

    // Animated traveling CNN image/feature packet
    const packetMesh = new THREE.Mesh(
      new THREE.BoxGeometry(0.18, 0.92, 1.5),
      new THREE.MeshStandardMaterial({
        map: state.textures?.crop || null,
        color: 0xffffff,
        emissive: 0x38bdf8,
        emissiveIntensity: 0.45,
        transparent: true,
        opacity: 0.92,
      })
    );
    const halo = new THREE.Mesh(
      new THREE.SphereGeometry(0.55, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.18 })
    );
    packetMesh.add(halo);
    packetGroup.add(packetMesh);
    state.packetMesh = packetMesh;

    renderLayerChips();
    selectLayer(0);
  }

  function renderLayerChips() {
    const host = document.getElementById('cnn-layer-chips');
    if (!host) return;
    const layers = ARCHITECTURES[state.archKey].layers;
    host.innerHTML = layers.map((l, idx) =>
      `<button type="button" class="layer-chip${idx === state.selectedIdx ? ' active' : ''}" data-idx="${idx}">${l.name}</button>`
    ).join('');
    host.querySelectorAll('.layer-chip').forEach((btn) => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.dataset.idx);
        state.progress = idx;
        selectLayer(idx);
      });
    });
  }

  function selectLayer(idx) {
    const arch = ARCHITECTURES[state.archKey];
    const layer = arch.layers[idx];
    if (!layer) return;
    state.selectedIdx = idx;

    document.querySelectorAll('#cnn-layer-chips .layer-chip').forEach((el, i) => {
      el.classList.toggle('active', i === idx);
    });

    const stageLabel = document.getElementById('cnn-active-stage-label');
    if (stageLabel) stageLabel.textContent = `Stage ${idx + 1}/${arch.layers.length}: ${layer.name} (${layer.shape})`;

    const set = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    };
    set('insp-badge', layer.badge);
    set('insp-title', layer.name);
    set('insp-desc', layer.desc);
    set('insp-shape', layer.shape);
    set('insp-op', layer.op);
    set('insp-act', layer.act);
    set('insp-params', layer.params);
    set('insp-total', arch.totalParams);
  }

  // Click picking on 3D meshes
  renderer.domElement.addEventListener('pointerdown', (e) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const meshes = state.layerObjects.flatMap((o) => o.hitBoxes);
    const hits = raycaster.intersectObjects(meshes, false);
    if (hits.length > 0 && hits[0].object.userData.layerIndex !== undefined) {
      const idx = hits[0].object.userData.layerIndex;
      state.progress = idx;
      selectLayer(idx);
    }
  });

  // UI Event Bindings
  document.getElementById('cnn-arch')?.addEventListener('change', (e) => {
    state.archKey = e.target.value;
    state.progress = 0;
    rebuildScene();
  });

  document.getElementById('cnn-frame')?.addEventListener('change', (e) => {
    loadFrame(Number(e.target.value));
  });

  const playBtn = document.getElementById('cnn-play');
  playBtn?.addEventListener('click', () => {
    state.playing = !state.playing;
    playBtn.textContent = state.playing ? '⏸ Pause Flow' : '▶ Play Flow';
  });

  document.getElementById('cnn-step')?.addEventListener('click', () => {
    const len = ARCHITECTURES[state.archKey].layers.length;
    const next = (Math.floor(state.progress) + 1) % len;
    state.progress = next;
    selectLayer(next);
  });

  document.getElementById('cnn-reset-cam')?.addEventListener('click', () => {
    camera.position.set(1.5, 6.2, 22.5);
    controls.target.set(0, 0.3, 0);
    controls.update();
  });

  document.querySelectorAll('.speed-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.speed = Number(btn.dataset.speed);
      document.querySelectorAll('.speed-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
    });
  });

  // Resize observer
  const ro = new ResizeObserver(() => {
    if (!wrap.clientWidth || !wrap.clientHeight) return;
    camera.aspect = wrap.clientWidth / wrap.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(wrap.clientWidth, wrap.clientHeight);
  });
  ro.observe(wrap);

  // Animation Loop
  let last = performance.now();
  function animate(now) {
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;

    const layers = ARCHITECTURES[state.archKey].layers;
    if (state.playing && layers.length > 1) {
      state.progress += dt * 1.45 * state.speed;
      if (state.progress >= layers.length - 1 + 0.65) {
        state.progress = 0;
      }
      const nearest = Math.min(layers.length - 1, Math.round(state.progress));
      if (nearest !== state.selectedIdx) {
        selectLayer(nearest);
      }
    }

    // Move packet smoothly between layer positions
    if (state.packetMesh && state.layerPositions.length > 1) {
      const clamped = Math.min(layers.length - 1, Math.max(0, state.progress));
      const i0 = Math.floor(clamped);
      const i1 = Math.min(layers.length - 1, i0 + 1);
      const frac = clamped - i0;
      const p0 = state.layerPositions[i0];
      const p1 = state.layerPositions[i1];
      state.packetMesh.position.lerpVectors(p0, p1, frac);

      // Shrink packet as image compresses into dense vector
      const ratio = 1 - (clamped / (layers.length - 1)) * 0.65;
      state.packetMesh.scale.set(1, ratio, ratio);

      // Swap packet texture as it progresses through CNN
      const mat = state.packetMesh.material;
      if (state.textures) {
        const targetTex = i0 === 0 ? state.textures.raw : i0 === 1 ? state.textures.crop : i0 <= 3 ? state.textures.conv1 : state.textures.conv3;
        if (mat.map !== targetTex) {
          mat.map = targetTex;
          mat.needsUpdate = true;
        }
      }
    }

    // Highlight active layer glow
    state.layerObjects.forEach((obj, idx) => {
      const dist = Math.abs(state.progress - idx);
      const activeGlow = Math.max(0, 1 - dist * 1.3);
      obj.hitBoxes.forEach((m) => {
        if (m.material && 'emissiveIntensity' in m.material) {
          m.material.emissiveIntensity = 0.16 + activeGlow * 0.65;
        }
      });
    });

    // Rotate output steering wheel to frame steering angle
    if (state.steeringWheel) {
      const frame = SAMPLE_FRAMES[state.frameIdx] || SAMPLE_FRAMES[0];
      const targetRot = -frame.steering * 1.8;
      state.steeringWheel.rotation.x += (targetRot - state.steeringWheel.rotation.x) * 0.1;
    }

    controls.update();
    renderer.render(scene, camera);
  }

  loadFrame(0);
  requestAnimationFrame(animate);
}
