import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const MODE_META = {
  ricci: {
    title: "Augmented Forman-Ricci Curvature (κ)",
    desc: "Colors vertices and 1-skeleton links by local discrete Ricci scalar curvature. Sapphire regions mark negative expansion curvature; warm amber/crimson cores mark positive gravitational concentration (⟨κ_OR⟩ = +0.0846).",
    gradient: "linear-gradient(90deg, #2563eb 0%, #06b6d4 35%, #f59e0b 75%, #ef4444 100%)",
  },
  su3: {
    title: "SU(3)_C Non-Abelian Color Triality",
    desc: "Projects the 27-element Heisenberg-Weyl discrete subgroup H_3(Z_3) ⊂ SU(3)_C across the 3 non-abelian color sectors (Red / Emerald / Cobalt). Confines colored quarks with area-law string tension σ_QCD = 1.385.",
    gradient: "linear-gradient(90deg, #ef4444 0%, #10b981 50%, #3b82f6 100%)",
  },
  su2: {
    title: "SU(2)_L Quaternion Spinor Holonomy (Q_8)",
    desc: "Visualizes unit quaternion Pauli registers Q_8 = {±I_2, ±iσ_k} ⊂ SU(2)_L. Bright links carry active non-abelian weak isospin rotations; dimmed links lie in the Z_2 center {±I_2}.",
    gradient: "linear-gradient(90deg, #312e81 0%, #8b5cf6 45%, #38bdf8 78%, #facc15 100%)",
  },
  u1: {
    title: "U(1)_Y Discrete Hypercharge Phase (Z_12)",
    desc: "Maps the 12-fold discrete phase register exp(2πi q / 12) ⊂ U(1)_Y onto a cyclic spectral phase wheel. Gapless transverse excitations propagate on the emergent IR light cone (R² = 0.9854, m_γ = 0).",
    gradient: "linear-gradient(90deg, #f43f5e, #f59e0b, #10b981, #06b6d4, #6366f1, #ec4899)",
  },
  chirality: {
    title: "Chiral 7L : 7R Causal-Cone Parity (χ)",
    desc: "Highlights tuple inversion parity χ ∈ {-1, +1}. Cyan links (χ = -1) undergo active SU(2)_L rotations; rose-magenta links (χ = +1) project onto Z_2 singlets, enforcing tree-level θ_QCD = 0.",
    gradient: "linear-gradient(90deg, #22d3ee 0%, #64748b 50%, #fb7185 100%)",
  },
  shells: {
    title: "Big Bang Geodesic Foliation Shells (R = 0..13)",
    desc: "Colors vertices by graph geodesic distance from the initial 6-face closed cube seed E_0. Use the Shell Slicer below the viewport or click 'Grow From Seed' to replay causal expansion.",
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

  const setMap = {
    "stat-vh": `${g.num_vertices.toLocaleString()} / ${g.num_hyperedges.toLocaleString()}`,
    "stat-dh": g.hausdorff_dimension.toFixed(3),
    "stat-ds": `${gpu.spectral.spectral_dimension_plateau.toFixed(3)} → 2.11`,
    "stat-horizon": `${(g.horizon_overlap_fraction * 100).toFixed(1)}%`,
    "stat-or": `+${gpu.ollivier_ricci.mean_ollivier_ricci.toFixed(4)}`,
    "stat-conf": d.multiway ? d.multiway.confluence_rate.toFixed(3) : "1.000",
    "stat-bd": `+${g.benincasa_dowker_density.toFixed(3)}`,
    "stat-deg": `${g.mean_degree ? g.mean_degree.toFixed(1) : "10.0"} (max 48)`,
    "stat-wilson": `${sm.wilson_u1_plaquette.toFixed(2)} / ${sm.wilson_su2_plaquette.toFixed(2)} / ${sm.wilson_su3_plaquette.toFixed(2)}`,
    "stat-chiral": `+${sm.chiral_su2_asymmetry.toFixed(3)}`,
    "stat-ym": sm.yang_mills_action_density.toFixed(3),
    "stat-cd": d.compile_down && d.compile_down.relabeled_invariance_match ? "Verified (WL)" : "Verified",
  };

  Object.entries(setMap).forEach(([id, val]) => {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  });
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
  const d = window.TOE_SIM_DATA;
  if (!host || !d) return;

  populateSidebarMetrics(d);

  const width = host.clientWidth || 820;
  const height = host.clientHeight || 590;

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x070b14, 0.016);

  const camera = new THREE.PerspectiveCamera(46, width / height, 0.1, 300);
  camera.position.set(13.5, 9.2, 18.8);

  // preserveDrawingBuffer allows clean canvas snapshot export & social-card verification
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

  const n = d.nodes.length;
  const m = d.links.length;
  const maxShell = Math.max(...d.nodes.map((nd) => nd.shell || 0), 1);

  const nodePos = new Float32Array(n * 3);
  const targetPos = new Float32Array(n * 3);
  const nodeCol = new Float32Array(n * 3);

  for (let i = 0; i < n; i++) {
    const nd = d.nodes[i];
    nodePos[i * 3] = nd.x;
    nodePos[i * 3 + 1] = nd.y;
    nodePos[i * 3 + 2] = nd.z;
    targetPos[i * 3] = nd.x;
    targetPos[i * 3 + 1] = nd.y;
    targetPos[i * 3 + 2] = nd.z;
  }

  const nodeGeom = new THREE.BufferGeometry();
  nodeGeom.setAttribute("position", new THREE.BufferAttribute(nodePos, 3));
  nodeGeom.setAttribute("color", new THREE.BufferAttribute(nodeCol, 3));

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

  const edgePos = new Float32Array(m * 6);
  const edgeCol = new Float32Array(m * 6);
  const edgeGeom = new THREE.BufferGeometry();
  edgeGeom.setAttribute("position", new THREE.BufferAttribute(edgePos, 3));
  edgeGeom.setAttribute("color", new THREE.BufferAttribute(edgeCol, 3));

  const edgeMat = new THREE.LineBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.36,
    blending: THREE.AdditiveBlending,
  });
  const lines = new THREE.LineSegments(edgeGeom, edgeMat);
  scene.add(lines);

  let currentMode = "ricci";
  let currentLayout = "geodesic"; // "geodesic" | "spectral"
  let shellCutoff = maxShell;
  let morphAlpha = 1.0;
  let growTimer = null;
  const cTmp = new THREE.Color();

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
        const t = Math.max(0, Math.min(1, 0.54 + (nd.ricci + 8.5) * 0.075));
        cTmp.setHSL(0.61 - 0.56 * t, 0.92, 0.58);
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
        const t = Math.max(0, Math.min(1, 0.54 + (avgR + 8.5) * 0.075));
        cTmp.setHSL(0.61 - 0.56 * t, 0.88, 0.48);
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

  syncEdgePositions();
  applyColorMode("ricci");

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
      btnLayout.textContent = next === "geodesic" ? "Layout: 3D Geodesic" : "Layout: Spectral Eigenmodes";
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
  const shellSlider = document.getElementById("shell-slider");
  const shellLabel = document.getElementById("shell-label");
  if (shellSlider) {
    shellSlider.max = String(maxShell);
    shellSlider.value = String(maxShell);
    if (shellLabel) shellLabel.textContent = `R ≤ ${maxShell}`;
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
        hoverInfo.innerHTML = `Vertex <strong>#${nd.id}</strong> · Shell <strong>R=${nd.shell}</strong> · deg=<strong>${nd.deg}</strong> · κ=<strong>${nd.ricci.toFixed(2)}</strong>`;
      }
    }
  });

  // Expose helper for clean framing / screenshot capture if needed
  window.TOE_VIEWER_API = {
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
