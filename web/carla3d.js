import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const DQN_ACTIONS = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0];
const DQN_QVALS = [0.12, 0.25, 0.41, 0.68, 0.95, 0.72, 0.48, 0.30, 0.15];

function makeBadgeSprite(text, color = '#f8fafc', border = '#38bdf8') {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 72;
  const ctx = c.getContext('2d');
  ctx.fillStyle = 'rgba(10, 16, 25, 0.86)';
  ctx.strokeStyle = border;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.roundRect(6, 6, 244, 60, 12);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = color;
  ctx.font = 'bold 24px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  ctx.fillText(text, 128, 44);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
  sp.scale.set(1.5, 0.42, 1);
  return sp;
}

export function initCarla3D(runs) {
  const wrap = document.getElementById('carla-canvas-wrap');
  const select = document.getElementById('carla-run-select');
  const hud = document.getElementById('carla-hud');
  const badge = document.getElementById('carla-run-badge');
  const playBtn = document.getElementById('carla-play');
  const resetBtn = document.getElementById('carla-reset');

  if (!wrap || !select || !runs.length) return;

  select.innerHTML = runs.map((r, i) => {
    const modelName = r.model.includes('baseline') ? 'Baseline' : 'Augmented';
    return `<option value="${i}">${modelName} · Seed ${r.seed} (Spawn ${r.spawn_index})</option>`;
  }).join('');

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x070b12, 0.012);

  const camera = new THREE.PerspectiveCamera(45, wrap.clientWidth / wrap.clientHeight, 0.1, 200);
  camera.position.set(16, 12, 24);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);
  wrap.innerHTML = '';
  wrap.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 0.5, 0);

  scene.add(new THREE.AmbientLight(0xdbeafe, 0.9));
  const dir = new THREE.DirectionalLight(0xffffff, 1.2);
  dir.position.set(10, 20, 10);
  scene.add(dir);

  // Road base (100m span centered around z)
  const road = new THREE.Mesh(
    new THREE.BoxGeometry(9, 0.2, 110),
    new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.85 })
  );
  road.position.y = -0.1;
  scene.add(road);

  // Lane markings
  const lineMat = new THREE.MeshBasicMaterial({ color: 0xe2e8f0 });
  const leftEdge = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.02, 110), lineMat);
  leftEdge.position.set(-4.1, 0.02, 0);
  scene.add(leftEdge);

  const rightEdge = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.02, 110), lineMat);
  rightEdge.position.set(4.1, 0.02, 0);
  scene.add(rightEdge);

  for (let z = -50; z <= 50; z += 5) {
    const dash = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.02, 2.2), new THREE.MeshBasicMaterial({ color: 0xfacc15 }));
    dash.position.set(0, 0.02, z);
    scene.add(dash);
  }

  // Curbs / barriers for Town10HD feel
  const curbGeo = new THREE.BoxGeometry(0.6, 0.4, 110);
  const curbMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.7 });
  const curbL = new THREE.Mesh(curbGeo, curbMat);
  curbL.position.set(-4.8, 0.15, 0);
  const curbR = new THREE.Mesh(curbGeo, curbMat);
  curbR.position.set(4.8, 0.15, 0);
  scene.add(curbL, curbR);

  // Ego Car Mesh
  const car = new THREE.Group();
  const body = new THREE.Mesh(
    new THREE.BoxGeometry(1.8, 0.65, 4.0),
    new THREE.MeshStandardMaterial({ color: 0x38bdf8, metalness: 0.5, roughness: 0.25 })
  );
  body.position.y = 0.5;
  car.add(body);

  const cabin = new THREE.Mesh(
    new THREE.BoxGeometry(1.5, 0.55, 2.0),
    new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.7, roughness: 0.2 })
  );
  cabin.position.set(0, 1.0, -0.15);
  car.add(cabin);

  const wheelGeo = new THREE.CylinderGeometry(0.35, 0.35, 0.28, 16);
  wheelGeo.rotateZ(Math.PI / 2);
  const wheelMat = new THREE.MeshStandardMaterial({ color: 0x090d16, roughness: 0.8 });
  [[-0.95, 0.35, 1.25], [0.95, 0.35, 1.25], [-0.95, 0.35, -1.25], [0.95, 0.35, -1.25]].forEach(([wx, wy, wz]) => {
    const w = new THREE.Mesh(wheelGeo, wheelMat);
    w.position.set(wx, wy, wz);
    car.add(w);
  });
  scene.add(car);

  // Dynamic path & collision markers group
  const dynamicGroup = new THREE.Group();
  scene.add(dynamicGroup);

  let currentRun = runs[0];
  let playing = true;
  let simT = 0;

  function applyRun(idx) {
    currentRun = runs[idx];
    simT = 0;
    while (dynamicGroup.children.length) dynamicGroup.remove(dynamicGroup.children[0]);

    const m = currentRun.metrics;
    const isBaseline = currentRun.model.includes('baseline');
    body.material.color.setHex(isBaseline ? 0x38bdf8 : 0xfb923c);

    // Build trajectory ribbon scaled to distance_m (max ~93m mapped onto -46..+46m z-axis)
    const startZ = 46;
    const travelDist = m.distance_m;
    const pts = [];
    const steps = 60;
    for (let i = 0; i <= steps; i++) {
      const f = i / steps;
      const z = startZ - f * travelDist;
      const lateral = isBaseline
        ? Math.sin(f * Math.PI * 1.5) * 0.45 + 1.8
        : 1.8 + Math.min(2.6, f * 3.1); // augmented drifts into curb/barrier
      pts.push(new THREE.Vector3(lateral, 0.14, z));
    }
    const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
    const lineMat = new THREE.LineBasicMaterial({ color: isBaseline ? 0x34d399 : 0xf87171, linewidth: 2 });
    dynamicGroup.add(new THREE.Line(lineGeo, lineMat));

    // Collision markers for augmented runs
    if (m.collisions > 0) {
      const impactZ = startZ - travelDist;
      const cone = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.65),
        new THREE.MeshStandardMaterial({ color: 0xf87171, emissive: 0xf87171, emissiveIntensity: 0.65 })
      );
      cone.position.set(4.3, 0.85, impactZ);
      dynamicGroup.add(cone);

      const sp = makeBadgeSprite(`${m.collisions} collision flags`, '#fecaca', '#f87171');
      sp.position.set(3.2, 2.3, impactZ);
      dynamicGroup.add(sp);
    } else {
      const sp = makeBadgeSprite(`93.0 m · 0 collisions`, '#bbf7d0', '#34d399');
      sp.position.set(1.8, 2.1, startZ - travelDist);
      dynamicGroup.add(sp);
    }

    // Center camera around trajectory midpoint so both 93m and 32m runs frame cleanly
    const midZ = startZ - travelDist * 0.55;
    controls.target.set(1.8, 0.8, midZ);
    camera.position.set(16, 12, midZ + 26);
    controls.update();

    if (badge) {
      badge.textContent = m.collisions === 0 ? '0 collision flags' : `${m.collisions} collision flags`;
      badge.className = `status-chip ${m.collisions === 0 ? 'status-pass' : 'status-warn'}`;
    }

    if (hud) {
      hud.innerHTML = [
        ['Frames / Time', `${m.frames} · ${m.duration_s.toFixed(2)}s`],
        ['Avg Speed', `${m.avg_speed_kmh.toFixed(2)} km/h`],
        ['Distance', `${m.distance_m.toFixed(2)} m`],
        ['Steer MAD', `${m.steering_smoothness_mad.toFixed(4)}`],
      ].map(([k, v]) => `<div class="hud-item"><span>${k}</span><strong>${v}</strong></div>`).join('');
    }
  }

  select.addEventListener('change', (e) => applyRun(Number(e.target.value)));
  playBtn?.addEventListener('click', () => {
    playing = !playing;
    playBtn.textContent = playing ? '⏸ Pause' : '▶ Play';
  });
  resetBtn?.addEventListener('click', () => {
    const midZ = 46 - (currentRun?.metrics?.distance_m || 93) * 0.55;
    camera.position.set(16, 12, midZ + 26);
    controls.target.set(1.8, 0.8, midZ);
    controls.update();
  });

  const ro = new ResizeObserver(() => {
    if (!wrap.clientWidth || !wrap.clientHeight) return;
    camera.aspect = wrap.clientWidth / wrap.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(wrap.clientWidth, wrap.clientHeight);
  });
  ro.observe(wrap);

  applyRun(0);

  let last = performance.now();
  function animate(now) {
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;

    if (playing) {
      simT = (simT + dt * 0.22) % 1;
    }

    const m = currentRun.metrics;
    const isBaseline = currentRun.model.includes('baseline');
    const startZ = 46;
    const dist = m.distance_m;
    // Augmented stalls after ~40% of time window when collision occurs
    const effectiveProgress = isBaseline ? simT : Math.min(1, simT * 2.1);
    const z = startZ - effectiveProgress * dist;
    const x = isBaseline
      ? Math.sin(effectiveProgress * Math.PI * 1.5) * 0.45 + 1.8
      : 1.8 + Math.min(2.35, effectiveProgress * 2.9);

    car.position.set(x, 0, z);
    car.rotation.y = isBaseline ? -Math.cos(effectiveProgress * Math.PI * 1.5) * 0.04 : -0.18;

    controls.update();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(animate);
}

export function initDqn3D() {
  const wrap = document.getElementById('dqn-canvas-wrap');
  const strip = document.getElementById('dqn-strip');
  const hoverReadout = document.getElementById('dqn-hover-readout');
  const resetBtn = document.getElementById('dqn-reset');
  if (!wrap) return;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, wrap.clientWidth / wrap.clientHeight, 0.1, 100);
  camera.position.set(0, 6.2, 12.8);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);
  wrap.innerHTML = '';
  wrap.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 1.4, 0);

  scene.add(new THREE.AmbientLight(0xdbeafe, 0.9));
  const dir = new THREE.DirectionalLight(0xffffff, 1.2);
  dir.position.set(6, 12, 8);
  scene.add(dir);

  const grid = new THREE.GridHelper(14, 14, 0x334155, 0x0f172a);
  scene.add(grid);

  const pillars = [];
  DQN_ACTIONS.forEach((steer, i) => {
    const q = DQN_QVALS[i];
    const h = q * 4.2;
    const x = steer * 4.8;
    const isPeak = q === Math.max(...DQN_QVALS);
    const color = isPeak ? 0x34d399 : q > 0.5 ? 0x38bdf8 : 0xfb923c;

    const geo = new THREE.BoxGeometry(0.72, h, 0.72);
    const mat = new THREE.MeshStandardMaterial({
      color, emissive: color, emissiveIntensity: isPeak ? 0.4 : 0.18, roughness: 0.25, metalness: 0.3
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(x, h / 2, 0);
    mesh.userData = { steer, q, idx: i };
    scene.add(mesh);
    pillars.push(mesh);

    const orb = new THREE.Mesh(
      new THREE.SphereGeometry(0.18, 16, 16),
      new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: color, emissiveIntensity: 0.6 })
    );
    orb.position.set(x, h + 0.28, 0);
    scene.add(orb);

    if (i % 2 === 0 || isPeak) {
      const sp = makeBadgeSprite(`s=${steer.toFixed(2)} · ${q.toFixed(2)}`, '#f8fafc', isPeak ? '#34d399' : '#38bdf8');
      sp.position.set(x, h + 0.9, 0);
      scene.add(sp);
    }
  });

  if (strip) {
    strip.innerHTML = DQN_ACTIONS.map((a, i) => {
      const q = DQN_QVALS[i];
      const peak = q === 0.95 ? ' peak' : '';
      return `<div class="dqn-cell${peak}"><span>steer ${a.toFixed(2)}</span><strong>Q=${q.toFixed(2)}</strong></div>`;
    }).join('');
  }

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  renderer.domElement.addEventListener('pointermove', (e) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(pillars, false);
    if (hits.length > 0 && hoverReadout) {
      const { steer, q } = hits[0].object.userData;
      hoverReadout.textContent = `Steer ${steer.toFixed(2)} · Q = ${q.toFixed(3)}`;
    }
  });

  resetBtn?.addEventListener('click', () => {
    camera.position.set(0, 6.2, 12.8);
    controls.target.set(0, 1.4, 0);
    controls.update();
  });

  const ro = new ResizeObserver(() => {
    if (!wrap.clientWidth || !wrap.clientHeight) return;
    camera.aspect = wrap.clientWidth / wrap.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(wrap.clientWidth, wrap.clientHeight);
  });
  ro.observe(wrap);

  function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(animate);
}
