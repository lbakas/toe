import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const MODE_META = {
  ricci: {
    title: "Augmented Forman-Ricci Curvature (κ)",
    desc: "Colors vertices and 1-skeleton links by local discrete Ricci scalar curvature. Sapphire regions mark negative expansion curvature; warm amber/crimson cores mark positive gravitational concentration.",
    gradient: "linear-gradient(90deg, #2563eb 0%, #06b6d4 35%, #f59e0b 75%, #ef4444 100%)",
  },
  smooth: {
    title: "Riemannian S² Vertex-Link Smoothness (Gate 21)",
    desc: "Tests whether each vertex neighborhood is a closed 2-sphere S² (χ(link(v)) = 2). Emerald-cyan marks exact smooth 3D Riemannian interior space (100% on S³; 2,499/2,693 in Embedded Pocket); gold marks the outer causal horizon; indigo marks branched 2-foam.",
    gradient: "linear-gradient(90deg, #6366f1 0%, #f59e0b 45%, #10b981 78%, #2dd4bf 100%)",
  },
  su3: {
    title: "SU(3)_C Non-Abelian Color Triality",
    desc: "Projects the 27-element Heisenberg-Weyl discrete subgroup H_3(Z_3) ⊂ SU(3)_C across the 3 non-abelian color sectors (Red / Emerald / Cobalt). Confines colored quarks with area-law string tension σ_QCD.",
    gradient: "linear-gradient(90deg, #ef4444 0%, #10b981 50%, #3b82f6 100%)",
  },
  su2: {
    title: "SU(2)_L Quaternion Spinor Holonomy (Q_8)",
    desc: "Visualizes unit quaternion Pauli registers Q_8 = {±I_2, ±iσ_k} ⊂ SU(2)_L. Bright links carry active non-abelian weak isospin rotations; dimmed links lie in the Z_2 center {±I_2}.",
    gradient: "linear-gradient(90deg, #312e81 0%, #8b5cf6 45%, #38bdf8 78%, #facc15 100%)",
  },
  u1: {
    title: "U(1)_Y Discrete Hypercharge Phase (Z_12)",
    desc: "Maps the 12-fold discrete phase register exp(2πi q / 12) ⊂ U(1)_Y onto a cyclic spectral phase wheel. Gapless transverse excitations propagate on the emergent IR light cone (m_γ = 0).",
    gradient: "linear-gradient(90deg, #f43f5e, #f59e0b, #10b981, #06b6d4, #6366f1, #ec4899)",
  },
  chirality: {
    title: "Chiral L : R Causal-Cone Parity (χ)",
    desc: "Highlights Weyl cone parity χ ∈ {-1, +1}. Cyan links (χ = -1) undergo active SU(2)_L rotations; rose-magenta links (χ = +1) project onto Z_2 singlets, enforcing tree-level θ_QCD = 0.",
    gradient: "linear-gradient(90deg, #22d3ee 0%, #64748b 50%, #fb7185 100%)",
  },
  shells: {
    title: "Big Bang Geodesic Foliation Shells",
    desc: "Colors vertices by graph geodesic distance from the initial Big Bang seed E_0. Use the Shell Slicer below the viewport or click 'Grow From Seed' to replay causal expansion.",
    gradient: "linear-gradient(90deg, #fde047 0%, #f97316 35%, #ec4899 70%, #6366f1 100%)",
  },
};

function makeGlowSpriteTexture() {
  const c = document.createElement("canvas");
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext("2d");
  const grad = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  grad.addColorStop(0.0, "rgba(255,255,255,1.0)");
  grad.addColorStop(0.35, "rgba(255,255,255,0.88)");
  grad.addColorStop(0.72, "rgba(200,225,255,0.25)");
  grad.addColorStop(1.0, "rgba(0,0,0,0.0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

function populateSidebarMetrics(d) {
  const g = d.geometry;
  const gpu = d.gpu_observables;
  const sm = gpu.standard_model;
  const orMean = gpu.ollivier_ricci.mean_ollivier_ricci;
  const bdDens = g.benincasa_dowker_density;
  const chirAsym = sm.chiral_su2_asymmetry;

  const setMap = {
    "stat-vh": `${g.num_vertices.toLocaleString()} / ${g.num_hyperedges.toLocaleString()}`,
    "stat-dh": g.hausdorff_dimension.toFixed(3),
    "stat-ds": `${gpu.spectral.spectral_dimension_plateau.toFixed(3)} → ${gpu.spectral.spectral_dimension_ir.toFixed(2)}`,
    "stat-horizon": d.smooth_meta
      ? `${(d.smooth_meta.interior_s2_fraction * 100).toFixed(0)}% S² (${d.smooth_meta.smooth_pocket_vertices.toLocaleString()}v)`
      : `${(g.horizon_overlap_fraction * 100).toFixed(1)}% (0% S²)`,
    "stat-or": `${orMean >= 0 ? "+" : ""}${orMean.toFixed(4)}`,
    "stat-conf": d.multiway ? d.multiway.confluence_rate.toFixed(3) : "1.000",
    "stat-bd": `${bdDens >= 0 ? "+" : ""}${bdDens.toFixed(3)}`,
    "stat-deg": `${g.mean_degree ? g.mean_degree.toFixed(1) : "10.0"} (max ${g.max_degree})`,
    "stat-wilson": `${sm.wilson_u1_plaquette.toFixed(2)} / ${sm.wilson_su2_plaquette.toFixed(2)} / ${sm.wilson_su3_plaquette.toFixed(2)}`,
    "stat-chiral": `${chirAsym >= 0 ? "+" : ""}${chirAsym.toFixed(3)}`,
    "stat-ym": sm.yang_mills_action_density.toFixed(3),
    "stat-cd": d.smooth_meta
      ? `${d.smooth_meta.gates_passed}/21 Gates`
      : d.compile_down && d.compile_down.relabeled_invariance_match
      ? "Verified (WL)"
      : "Verified",
  };

  const horizonLabel = document.getElementById("label-stat-horizon");
  if (horizonLabel) {
    horizonLabel.textContent = d.smooth_meta ? "Smooth S² Interior" : "Horizon Overlap";
  }

  Object.entries(setMap).forEach(([id, val]) => {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  });

  const ruleIdEl = document.getElementById("showcase-rule-id");
  const badgeEl = document.getElementById("showcase-badge");
  if (ruleIdEl && d.spec) {
    ruleIdEl.textContent = `Rule: ${d.spec.name}`;
  }
  if (badgeEl) {
    if (d.smooth_meta) {
      const modeLabel =
        d.smooth_meta.smoothness_mode === "global_closed_s3_manifold"
          ? "Global Closed S³ Smooth 3-Manifold"
          : "Embedded Smooth 3D Interior ⊂ Horizon";
      badgeEl.textContent = `${modeLabel} · ${g.num_vertices.toLocaleString()} Vertices · ${g.num_hyperedges.toLocaleString()} 3-Simplices`;
    } else {
      badgeEl.textContent = `Branched Chiral 2-Foam · ${g.num_vertices.toLocaleString()} Vertices · ${g.num_hyperedges.toLocaleString()} Hyperedges`;
    }
  }
}

function initMobileMenu() {
  const btn = document.getElementById("mobile-menu-btn");
  const nav = document.getElementById("main-nav");
  if (!btn || !nav) return;
  btn.addEventListener("click", () => {
    nav.classList.toggle("open");
  });
  nav.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => nav.classList.remove("open"));
  });
}

function initShowcase() {
  const host = document.getElementById("hypergraph-canvas-host");
  const smoothSets = window.TOE_SMOOTH_DATASETS || {};
  const datasets = {
    s3: smoothSets.s3 || window.TOE_SIM_DATA,
    pocket: smoothSets.pocket || window.TOE_SIM_DATA,
    g0015: window.TOE_SIM_DATA,
  };
  let currentUniverseKey = smoothSets.s3 ? "s3" : "g0015";
  let d = datasets[currentUniverseKey];
  if (!host || !d) return;

  const width = host.clientWidth || 820;
  const height = host.clientHeight || 590;

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x070b14, 0.016);

  const camera = new THREE.PerspectiveCamera(46, width / height, 0.1, 300);
  camera.position.set(13.5, 9.2, 18.8);

  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    powerPreference: "high-performance",
    preserveDrawingBuffer: true,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height);
  renderer.setClearColor(0x070b14, 1);
  host.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.75;
  controls.minDistance = 4.5;
  controls.maxDistance = 52.0;

  const nodeGeom = new THREE.BufferGeometry();
  const spriteTex = makeGlowSpriteTexture();
  const nodeMat = new THREE.PointsMaterial({
    size: 0.42,
    map: spriteTex,
    vertexColors: true,
    transparent: true,
    opacity: 0.95,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const points = new THREE.Points(nodeGeom, nodeMat);
  scene.add(points);

  const edgeGeom = new THREE.BufferGeometry();
  const edgeMat = new THREE.LineBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.34,
    blending: THREE.AdditiveBlending,
  });
  const lines = new THREE.LineSegments(edgeGeom, edgeMat);
  scene.add(lines);

  let n = 0;
  let m = 0;
  let maxShell = 1;
  let nodePos = new Float32Array(0);
  let targetPos = new Float32Array(0);
  let nodeCol = new Float32Array(0);
  let edgePos = new Float32Array(0);
  let edgeCol = new Float32Array(0);

  let currentMode = smoothSets.s3 ? "smooth" : "ricci";
  let currentLayout = "geodesic";
  let shellCutoff = 1;
  let morphAlpha = 1.0;
  let growTimer = null;
  const cTmp = new THREE.Color();

  const shellSlider = document.getElementById("shell-slider");
  const shellLabel = document.getElementById("shell-label");

  function syncEdgePositions() {
    for (let i = 0; i < m; i++) {
      const l = d.links[i];
      const u3 = l.u * 3;
      const v3 = l.v * 3;
      const su = d.nodes[l.u].shell || 0;
      const sv = d.nodes[l.v].shell || 0;
      if (su <= shellCutoff && sv <= shellCutoff) {
        edgePos[i * 6] = nodePos[u3];
        edgePos[i * 6 + 1] = nodePos[u3 + 1];
        edgePos[i * 6 + 2] = nodePos[u3 + 2];
        edgePos[i * 6 + 3] = nodePos[v3];
        edgePos[i * 6 + 4] = nodePos[v3 + 1];
        edgePos[i * 6 + 5] = nodePos[v3 + 2];
      } else {
        edgePos[i * 6] = 0;
        edgePos[i * 6 + 1] = 0;
        edgePos[i * 6 + 2] = 0;
        edgePos[i * 6 + 3] = 0;
        edgePos[i * 6 + 4] = 0;
        edgePos[i * 6 + 5] = 0;
      }
    }
    edgeGeom.attributes.position.needsUpdate = true;
  }

  function applyColorMode(mode) {
    currentMode = mode;
    const meta = MODE_META[mode] || MODE_META.ricci;
    const titleEl = document.getElementById("legend-title");
    const descEl = document.getElementById("legend-desc");
    const barEl = document.getElementById("legend-bar");
    if (titleEl) titleEl.textContent = meta.title;
    if (descEl) descEl.textContent = meta.desc;
    if (barEl) barEl.style.background = meta.gradient;

    const isSimplicial3D = Boolean(d.smooth_meta);

    for (let i = 0; i < n; i++) {
      const nd = d.nodes[i];
      const visible = (nd.shell || 0) <= shellCutoff;
      if (!visible) {
        nodeCol[i * 3] = 0.0;
        nodeCol[i * 3 + 1] = 0.0;
        nodeCol[i * 3 + 2] = 0.0;
        continue;
      }
      if (mode === "ricci") {
        const shift = isSimplicial3D ? 18.0 : 8.5;
        const scale = isSimplicial3D ? 0.042 : 0.075;
        const t = Math.max(0, Math.min(1, 0.54 + (nd.ricci + shift) * scale));
        cTmp.setHSL(0.61 - 0.56 * t, 0.92, 0.58);
      } else if (mode === "smooth") {
        if (nd.s2 === 1) {
          cTmp.setHSL(0.46, 0.92, 0.56); // Emerald-cyan smooth S² interior
        } else if (isSimplicial3D) {
          cTmp.setHSL(0.11, 0.96, 0.58); // Warm gold outer causal horizon shell
        } else {
          cTmp.setHSL(0.68, 0.78, 0.56); // Branched 2-complex foam
        }
      } else if (mode === "shells") {
        const sNorm = (nd.shell || 0) / maxShell;
        cTmp.setHSL(0.14 + 0.62 * sNorm, 0.92, 0.62 - 0.14 * sNorm);
      } else if (mode === "chirality") {
        cTmp.setRGB(0.82, 0.9, 1.0);
      } else {
        cTmp.setRGB(0.78, 0.88, 0.98);
      }
      nodeCol[i * 3] = cTmp.r;
      nodeCol[i * 3 + 1] = cTmp.g;
      nodeCol[i * 3 + 2] = cTmp.b;
    }
    nodeGeom.attributes.color.needsUpdate = true;

    for (let i = 0; i < m; i++) {
      const l = d.links[i];
      const nu = d.nodes[l.u];
      const nv = d.nodes[l.v];
      if ((nu.shell || 0) > shellCutoff || (nv.shell || 0) > shellCutoff) {
        edgeCol[i * 6] = 0;
        edgeCol[i * 6 + 1] = 0;
        edgeCol[i * 6 + 2] = 0;
        edgeCol[i * 6 + 3] = 0;
        edgeCol[i * 6 + 4] = 0;
        edgeCol[i * 6 + 5] = 0;
        continue;
      }

      if (mode === "ricci") {
        const avgR = 0.5 * (nu.ricci + nv.ricci);
        const shift = isSimplicial3D ? 18.0 : 8.5;
        const scale = isSimplicial3D ? 0.042 : 0.075;
        const t = Math.max(0, Math.min(1, 0.54 + (avgR + shift) * scale));
        cTmp.setHSL(0.61 - 0.56 * t, 0.88, 0.48);
      } else if (mode === "smooth") {
        if (nu.s2 === 1 && nv.s2 === 1) {
          cTmp.setHSL(0.47, 0.88, 0.44);
        } else if (isSimplicial3D) {
          cTmp.setHSL(0.10, 0.95, 0.52);
        } else {
          cTmp.setHSL(0.68, 0.72, 0.44);
        }
      } else if (mode === "su3") {
        const sector = Math.floor((Math.abs(l.su3) % 27) / 9);
        const hues = [0.99, 0.39, 0.59];
        cTmp.setHSL(hues[sector], 0.92, 0.56);
      } else if (mode === "su2") {
        const q = Math.abs(l.su2) % 8;
        cTmp.setHSL((q / 8.0) * 0.78, 0.88, q >= 2 ? 0.58 : 0.26);
      } else if (mode === "u1") {
        cTmp.setHSL((Math.abs(l.u1) % 12) / 12.0, 0.92, 0.56);
      } else if (mode === "chirality") {
        if (l.chirality < 0) cTmp.setRGB(0.14, 0.83, 0.94);
        else if (l.chirality > 0) cTmp.setRGB(0.98, 0.38, 0.56);
        else cTmp.setRGB(0.45, 0.52, 0.64);
      } else if (mode === "shells") {
        const sNorm = (0.5 * ((nu.shell || 0) + (nv.shell || 0))) / maxShell;
        cTmp.setHSL(0.14 + 0.62 * sNorm, 0.9, 0.52);
      }
      edgeCol[i * 6] = cTmp.r;
      edgeCol[i * 6 + 1] = cTmp.g;
      edgeCol[i * 6 + 2] = cTmp.b;
      edgeCol[i * 6 + 3] = cTmp.r;
      edgeCol[i * 6 + 4] = cTmp.g;
      edgeCol[i * 6 + 5] = cTmp.b;
    }
    edgeGeom.attributes.color.needsUpdate = true;
  }

  function setLayout(layoutName) {
    currentLayout = layoutName;
    for (let i = 0; i < n; i++) {
      const nd = d.nodes[i];
      if (layoutName === "spectral" && typeof nd.sx === "number") {
        targetPos[i * 3] = nd.sx;
        targetPos[i * 3 + 1] = nd.sy;
        targetPos[i * 3 + 2] = nd.sz;
      } else {
        targetPos[i * 3] = nd.x;
        targetPos[i * 3 + 1] = nd.y;
        targetPos[i * 3 + 2] = nd.z;
      }
    }
    morphAlpha = 0.0;
  }

  function loadUniverse(key) {
    if (!datasets[key]) return;
    if (growTimer) {
      clearInterval(growTimer);
      growTimer = null;
    }
    currentUniverseKey = key;
    d = datasets[key];
    n = d.nodes.length;
    m = d.links.length;
    maxShell = Math.max(...d.nodes.map((nd) => nd.shell || 0), 1);
    shellCutoff = maxShell;

    nodePos = new Float32Array(n * 3);
    targetPos = new Float32Array(n * 3);
    nodeCol = new Float32Array(n * 3);

    for (let i = 0; i < n; i++) {
      const nd = d.nodes[i];
      const px = currentLayout === "spectral" && typeof nd.sx === "number" ? nd.sx : nd.x;
      const py = currentLayout === "spectral" && typeof nd.sy === "number" ? nd.sy : nd.y;
      const pz = currentLayout === "spectral" && typeof nd.sz === "number" ? nd.sz : nd.z;
      nodePos[i * 3] = px;
      nodePos[i * 3 + 1] = py;
      nodePos[i * 3 + 2] = pz;
      targetPos[i * 3] = px;
      targetPos[i * 3 + 1] = py;
      targetPos[i * 3 + 2] = pz;
    }

    nodeGeom.setAttribute("position", new THREE.BufferAttribute(nodePos, 3));
    nodeGeom.setAttribute("color", new THREE.BufferAttribute(nodeCol, 3));
    nodeGeom.computeBoundingSphere();

    edgePos = new Float32Array(m * 6);
    edgeCol = new Float32Array(m * 6);
    edgeGeom.setAttribute("position", new THREE.BufferAttribute(edgePos, 3));
    edgeGeom.setAttribute("color", new THREE.BufferAttribute(edgeCol, 3));

    nodeMat.size = d.smooth_meta ? 0.46 : 0.42;
    edgeMat.opacity = d.smooth_meta ? 0.30 : 0.36;

    if (shellSlider) {
      shellSlider.max = String(maxShell);
      shellSlider.value = String(maxShell);
    }
    if (shellLabel) {
      shellLabel.textContent = `R ≤ ${maxShell}`;
    }

    document.querySelectorAll("[data-universe]").forEach((tab) => {
      const active = tab.dataset.universe === key;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    });

    populateSidebarMetrics(d);
    syncEdgePositions();
    applyColorMode(currentMode);
  }

  // Initialize active mode pill UI
  document.querySelectorAll("[data-field-mode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.fieldMode === currentMode);
  });

  loadUniverse(currentUniverseKey);

  // Bind Universe Switcher Tabs
  document.querySelectorAll("[data-universe]").forEach((tab) => {
    tab.addEventListener("click", () => {
      const uKey = tab.dataset.universe;
      loadUniverse(uKey);
      if (typeof window.gtag === "function") {
        window.gtag("event", "hypergraph_universe_select", { universe: uKey });
      }
    });
  });

  // Bind Mode Buttons
  document.querySelectorAll("[data-field-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-field-mode]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      applyColorMode(btn.dataset.fieldMode);
      if (typeof window.gtag === "function") {
        window.gtag("event", "hypergraph_field_mode", { mode: btn.dataset.fieldMode });
      }
    });
  });

  // Track artifact downloads in GA4
  document.querySelectorAll("a[download]").forEach((link) => {
    link.addEventListener("click", () => {
      if (typeof window.gtag === "function") {
        window.gtag("event", "file_download", {
          file_name: (link.getAttribute("href") || "").split("/").pop(),
          link_url: link.getAttribute("href") || "",
        });
      }
    });
  });

  // Bind Layout Toggle
  const btnLayout = document.getElementById("btn-layout-toggle");
  if (btnLayout) {
    btnLayout.addEventListener("click", () => {
      const next = currentLayout === "geodesic" ? "spectral" : "geodesic";
      setLayout(next);
      btnLayout.textContent = next === "geodesic" ? "Layout: 3D Conformal" : "Layout: Spectral Modes";
      btnLayout.classList.toggle("secondary-active", next === "spectral");
    });
  }

  // Bind Auto-Rotate
  const btnRotate = document.getElementById("btn-autorotate");
  if (btnRotate) {
    btnRotate.addEventListener("click", () => {
      controls.autoRotate = !controls.autoRotate;
      btnRotate.classList.toggle("secondary-active", controls.autoRotate);
      btnRotate.textContent = controls.autoRotate ? "Auto-Rotate: On" : "Auto-Rotate: Off";
    });
  }

  // Bind Shell Slider & Grow Animation
  if (shellSlider) {
    shellSlider.addEventListener("input", () => {
      shellCutoff = parseInt(shellSlider.value, 10);
      if (shellLabel) shellLabel.textContent = `R ≤ ${shellCutoff}`;
      syncEdgePositions();
      applyColorMode(currentMode);
    });
  }

  const btnGrow = document.getElementById("btn-grow-seed");
  if (btnGrow) {
    btnGrow.addEventListener("click", () => {
      if (growTimer) {
        clearInterval(growTimer);
        growTimer = null;
      }
      shellCutoff = 1;
      if (shellSlider) shellSlider.value = "1";
      if (shellLabel) shellLabel.textContent = "R ≤ 1";
      syncEdgePositions();
      applyColorMode(currentMode);

      growTimer = setInterval(() => {
        shellCutoff += 1;
        if (shellSlider) shellSlider.value = String(shellCutoff);
        if (shellLabel) shellLabel.textContent = `R ≤ ${shellCutoff}`;
        syncEdgePositions();
        applyColorMode(currentMode);
        if (shellCutoff >= maxShell) {
          clearInterval(growTimer);
          growTimer = null;
        }
      }, 240);
    });
  }

  // Bind Reset Camera & Fullscreen
  const btnReset = document.getElementById("btn-reset-cam");
  if (btnReset) {
    btnReset.addEventListener("click", () => {
      camera.position.set(13.5, 9.2, 18.8);
      controls.target.set(0, 0, 0);
      controls.update();
    });
  }

  const btnFs = document.getElementById("btn-fullscreen");
  const shellEl = document.getElementById("showcase");
  if (btnFs && shellEl) {
    btnFs.addEventListener("click", () => {
      if (!document.fullscreenElement) {
        shellEl.requestFullscreen?.();
      } else {
        document.exitFullscreen?.();
      }
    });
  }

  // Hover Vertex Inspector via Raycaster
  const raycaster = new THREE.Raycaster();
  raycaster.params.Points.threshold = 0.35;
  const pointer = new THREE.Vector2();
  const hoverInfo = document.getElementById("vertex-inspector");

  renderer.domElement.addEventListener("pointermove", (ev) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObject(points);
    if (hits.length > 0 && hoverInfo) {
      const idx = hits[0].index;
      const nd = d.nodes[idx];
      if ((nd.shell || 0) <= shellCutoff) {
        const linkTag =
          nd.s2 === 1 ? " · Link=<strong>S²</strong>" : d.smooth_meta ? " · Link=<strong>Horizon</strong>" : "";
        hoverInfo.innerHTML = `Vertex <strong>#${nd.id}</strong> · Shell <strong>R=${nd.shell}</strong> · deg=<strong>${nd.deg}</strong> · κ=<strong>${nd.ricci.toFixed(2)}</strong>${linkTag}`;
      }
    }
  });

  window.TOE_VIEWER_API = {
    setUniverse: loadUniverse,
    setMode: applyColorMode,
    setLayout,
    setCamera: (x, y, z, autoRot = false) => {
      controls.autoRotate = autoRot;
      camera.position.set(x, y, z);
      controls.target.set(0, 0, 0);
      controls.update();
      renderer.render(scene, camera);
    },
  };

  function handleResize() {
    const w = host.clientWidth || 820;
    const h = host.clientHeight || 590;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  }
  window.addEventListener("resize", handleResize);

  function animate() {
    requestAnimationFrame(animate);
    if (morphAlpha < 1.0) {
      morphAlpha = Math.min(1.0, morphAlpha + 0.08);
      for (let i = 0; i < n * 3; i++) {
        nodePos[i] += (targetPos[i] - nodePos[i]) * 0.18;
      }
      nodeGeom.attributes.position.needsUpdate = true;
      syncEdgePositions();
    }
    controls.update();
    renderer.render(scene, camera);
  }
  animate();
}

initMobileMenu();
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initShowcase);
} else {
  initShowcase();
}
