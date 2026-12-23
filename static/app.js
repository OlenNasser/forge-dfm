import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// ---------------------------------------------------------------------------
// Application State
// ---------------------------------------------------------------------------
const state = {
  profiles: [],
  profilesById: new Map(),
  selectedProfileId: null,
  currentFile: null,
  currentMeshId: null,
  originalMeshId: null,
  lastVerifiedPatch: null,
  currentReport: null,
  sliderValues: {},
  buildAxis: "AUTO",
  flipPart: false,
  allowFlips: true,
  wireframe: false,
  showGrid: true,
  showPartingLine: true,
  inferenceMode: "cloud", // "cloud" | "local"
  selectedDefectId: null,
  isUploading: false,
  isAnalyzing: false,
};

// ---------------------------------------------------------------------------
// DOM References
// ---------------------------------------------------------------------------
const el = {
  cadFileInput: document.getElementById("cadFileInput"),
  uploadBtn: document.getElementById("uploadBtn"),
  sampleSelect: document.getElementById("sampleSelect"),
  activeFileName: document.getElementById("activeFileName"),
  activeFileDot: document.getElementById("activeFileDot"),
  shootoutBtn: document.getElementById("shootoutBtn"),
  shootoutModal: document.getElementById("shootoutModal"),
  shootoutMeta: document.getElementById("shootoutMeta"),
  closeShootoutBtn: document.getElementById("closeShootoutBtn"),
  shootoutLoading: document.getElementById("shootoutLoading"),
  shootoutError: document.getElementById("shootoutError"),
  shootoutTableWrap: document.getElementById("shootoutTableWrap"),
  shootoutTableBody: document.getElementById("shootoutTableBody"),
  inferenceModeToggle: document.getElementById("inferenceModeToggle"),
  inferenceModeBadge: document.getElementById("inferenceModeBadge"),

  processSelect: document.getElementById("processSelect"),
  processCategoryTag: document.getElementById("processCategoryTag"),
  processEnvelopeInfo: document.getElementById("processEnvelopeInfo"),
  buildAxisGroup: document.getElementById("buildAxisGroup"),
  flipPartBtn: document.getElementById("flipPartBtn"),
  flipsControlWrapper: document.getElementById("flipsControlWrapper"),
  allowFlipsCheckbox: document.getElementById("allowFlipsCheckbox"),
  slidersContainer: document.getElementById("slidersContainer"),
  resetSlidersBtn: document.getElementById("resetSlidersBtn"),
  analyzeBtn: document.getElementById("analyzeBtn"),
  analyzeSpinner: document.getElementById("analyzeSpinner"),
  analyzeBtnLabel: document.getElementById("analyzeBtnLabel"),

  viewportSection: document.getElementById("viewportSection"),
  threeContainer: document.getElementById("threeContainer"),
  wireframeBtn: document.getElementById("wireframeBtn"),
  gridBtn: document.getElementById("gridBtn"),
  partingLineBtn: document.getElementById("partingLineBtn"),
  partingLineLegend: document.getElementById("partingLineLegend"),
  resetViewBtn: document.getElementById("resetViewBtn"),
  emptyViewportOverlay: document.getElementById("emptyViewportOverlay"),
  errorBanner: document.getElementById("errorBanner"),
  errorMessage: document.getElementById("errorMessage"),
  dismissErrorBtn: document.getElementById("dismissErrorBtn"),
  statusBarDot: document.getElementById("statusBarDot"),
  statusBarText: document.getElementById("statusBarText"),

  readyStatusPrompt: document.getElementById("readyStatusPrompt"),
  verdictPill: document.getElementById("verdictPill"),
  orientationReadout: document.getElementById("orientationReadout"),
  scoreBadge: document.getElementById("scoreBadge"),
  metricBBox: document.getElementById("metricBBox"),
  metricVolume: document.getElementById("metricVolume"),
  metricTriangles: document.getElementById("metricTriangles"),
  assessmentTitle: document.getElementById("assessmentTitle"),
  assessmentBadge: document.getElementById("assessmentBadge"),
  assessmentSubtitle: document.getElementById("assessmentSubtitle"),
  assessmentBody: document.getElementById("assessmentBody"),
  defectCountBadge: document.getElementById("defectCountBadge"),
  defectsList: document.getElementById("defectsList"),

  tabMetricsBtn: document.getElementById("tabMetricsBtn"),
  tabAiReviewBtn: document.getElementById("tabAiReviewBtn"),
  dfmMetricsPanel: document.getElementById("dfmMetricsPanel"),
  aiReviewPanel: document.getElementById("aiReviewPanel"),
  aiUserNotesInput: document.getElementById("aiUserNotesInput"),
  runAiReviewBtn: document.getElementById("runAiReviewBtn"),
  aiReviewSpinner: document.getElementById("aiReviewSpinner"),
  runAiReviewBtnLabel: document.getElementById("runAiReviewBtnLabel"),
  aiReviewError: document.getElementById("aiReviewError"),
  aiReviewEmpty: document.getElementById("aiReviewEmpty"),
  aiReviewResults: document.getElementById("aiReviewResults"),
  aiModeResultBadge: document.getElementById("aiModeResultBadge"),
  aiLatencyBadge: document.getElementById("aiLatencyBadge"),
  aiToolTraceCount: document.getElementById("aiToolTraceCount"),
  aiToolTraceList: document.getElementById("aiToolTraceList"),
  aiStrategistBody: document.getElementById("aiStrategistBody"),
  aiEngineerBody: document.getElementById("aiEngineerBody"),
  aiCadQueryCode: document.getElementById("aiCadQueryCode"),
  copyCadQueryBtn: document.getElementById("copyCadQueryBtn"),
  verifiedPatchCard: document.getElementById("verifiedPatchCard"),
  verifiedPatchScorePill: document.getElementById("verifiedPatchScorePill"),
  verifiedPatchSummary: document.getElementById("verifiedPatchSummary"),
  previewPatchedBtn: document.getElementById("previewPatchedBtn"),
  downloadPatchedStepBtn: document.getElementById("downloadPatchedStepBtn"),
  switchBackOriginalBtn: document.getElementById("switchBackOriginalBtn"),
  aiCriticBody: document.getElementById("aiCriticBody"),
};

// ---------------------------------------------------------------------------
// Three.js Scene Setup (Z-up CAD coordinate system)
// ---------------------------------------------------------------------------
const COLOR_CRITICAL = new THREE.Color("#ff2d55");
const COLOR_WARNING = new THREE.Color("#ffb020");
const COLOR_PASS = new THREE.Color("#cbd5e1");
const COLOR_DIMMED = new THREE.Color("#64748b");

let scene, camera, renderer, controls;
let gridHelper = null;
let headlampLight = null;
let currentMeshGroup = null;
let currentMeshObject = null;
let currentCreaseLines = null;
let pullArrowsGroup = null;
let focusMarker = null;
let defaultCameraPos = new THREE.Vector3(140, -140, 110);
let defaultTarget = new THREE.Vector3(0, 0, 20);
let cameraAnim = null;

function initThree() {
  scene = new THREE.Scene();
  scene.background = new THREE.Color("#080c14");

  const width = el.threeContainer.clientWidth || 800;
  const height = el.threeContainer.clientHeight || 600;

  camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.copy(defaultCameraPos);

  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  el.threeContainer.appendChild(renderer.domElement);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.copy(defaultTarget);
  controls.update();

  // Cancel any smooth camera flight if the user manually orbits
  controls.addEventListener("start", () => {
    cameraAnim = null;
  });

  // Studio Dual-Hemisphere + Opposing Key/Fill + Camera Headlamp Lighting
  const hemiLight = new THREE.HemisphereLight(0xf8fafc, 0x94a3b8, 1.35);
  hemiLight.position.set(0, 0, 200);
  scene.add(hemiLight);

  const ambientLight = new THREE.AmbientLight(0xffffff, 0.45);
  scene.add(ambientLight);

  const topKeyLight = new THREE.DirectionalLight(0xffffff, 1.1);
  topKeyLight.position.set(150, 150, 220);
  scene.add(topKeyLight);

  const bottomFillLight = new THREE.DirectionalLight(0xffffff, 0.95);
  bottomFillLight.position.set(-150, -150, -220);
  scene.add(bottomFillLight);

  headlampLight = new THREE.DirectionalLight(0xffffff, 0.55);
  headlampLight.position.copy(camera.position);
  scene.add(headlampLight);

  // Build plate grid in XY plane (Z = 0), dimmed slightly and auto-hidden from underneath
  gridHelper = new THREE.GridHelper(300, 30, 0x334155, 0x1e293b);
  gridHelper.rotation.x = Math.PI / 2;
  gridHelper.position.z = -0.05;
  const gridMats = Array.isArray(gridHelper.material) ? gridHelper.material : [gridHelper.material];
  for (const m of gridMats) {
    m.transparent = true;
    m.opacity = 0.42;
  }
  scene.add(gridHelper);

  // Subtle XYZ axes triad at origin
  const axes = new THREE.AxesHelper(28);
  axes.position.z = 0.05;
  scene.add(axes);

  // Focus marker sphere for selected defect centroid
  const markerGeo = new THREE.SphereGeometry(2.2, 20, 20);
  const markerMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.85,
    depthTest: false,
  });
  focusMarker = new THREE.Mesh(markerGeo, markerMat);
  focusMarker.visible = false;
  focusMarker.renderOrder = 999;
  scene.add(focusMarker);

  // Responsive resize observer
  const resizeObserver = new ResizeObserver(() => {
    const w = el.threeContainer.clientWidth;
    const h = el.threeContainer.clientHeight;
    if (w > 0 && h > 0) {
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }
  });
  resizeObserver.observe(el.threeContainer);

  animate();
}

function animate() {
  requestAnimationFrame(animate);

  if (cameraAnim) {
    const now = performance.now();
    const t = Math.min(1, (now - cameraAnim.startTime) / cameraAnim.duration);
    const ease = 1 - Math.pow(1 - t, 3); // cubic ease-out

    controls.target.lerpVectors(cameraAnim.startTarget, cameraAnim.endTarget, ease);
    if (cameraAnim.endPos) {
      camera.position.lerpVectors(cameraAnim.startPos, cameraAnim.endPos, ease);
    }
    if (t >= 1) {
      cameraAnim = null;
    }
  }

  controls.update();

  if (headlampLight) {
    headlampLight.position.copy(camera.position);
  }
  if (gridHelper) {
    gridHelper.visible = state.showGrid && camera.position.z > -0.5;
  }

  renderer.render(scene, camera);
}

function animateCameraTo(targetVec, desiredPos = null, duration = 450) {
  cameraAnim = {
    startTime: performance.now(),
    duration,
    startTarget: controls.target.clone(),
    endTarget: targetVec.clone(),
    startPos: camera.position.clone(),
    endPos: desiredPos ? desiredPos.clone() : null,
  };
}

function clearPullArrows() {
  if (pullArrowsGroup) {
    scene.remove(pullArrowsGroup);
    pullArrowsGroup.traverse((child) => {
      if (child.geometry) child.geometry.dispose();
      if (child.material) {
        if (Array.isArray(child.material)) {
          child.material.forEach((m) => m.dispose());
        } else {
          child.material.dispose();
        }
      }
    });
    pullArrowsGroup = null;
  }
  if (el.partingLineLegend) {
    el.partingLineLegend.classList.add("hidden");
  }
}

function build3DArrow(origin, direction, length, radius, colorHex) {
  const group = new THREE.Group();
  const dirVec = new THREE.Vector3(direction[0], direction[1], direction[2]);
  if (dirVec.lengthSq() < 1e-8) return group;
  dirVec.normalize();

  const shaftLen = length * 0.7;
  const headLen = length * 0.3;

  const mat = new THREE.MeshStandardMaterial({
    color: colorHex,
    emissive: colorHex,
    emissiveIntensity: 0.25,
    roughness: 0.35,
  });

  const shaftGeo = new THREE.CylinderGeometry(radius, radius, shaftLen, 16);
  const shaftMesh = new THREE.Mesh(shaftGeo, mat);
  shaftMesh.position.y = shaftLen * 0.5;
  group.add(shaftMesh);

  const headGeo = new THREE.ConeGeometry(radius * 2.2, headLen, 20);
  const headMesh = new THREE.Mesh(headGeo, mat);
  headMesh.position.y = shaftLen + headLen * 0.5;
  group.add(headMesh);

  group.position.set(origin[0], origin[1], origin[2]);
  group.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dirVec);
  return group;
}

function renderPullArrows(pullArrows) {
  clearPullArrows();
  if (!Array.isArray(pullArrows) || pullArrows.length === 0) return;

  const bbox = currentMeshObject?.geometry?.boundingBox;
  const size = new THREE.Vector3();
  if (bbox) {
    bbox.getSize(size);
  } else {
    size.set(100, 100, 100);
  }
  const diag = Math.max(size.length(), 10);

  const mainLen = Math.max(8, diag * 0.22);
  const mainRadius = mainLen * 0.055;
  const sideLen = mainLen * 0.65;
  const sideRadius = sideLen * 0.055;

  const colorMap = {
    cavity: 0x22d3ee,
    core: 0x818cf8,
    slide: 0xf59e0b,
    lifter: 0xfb7185,
  };

  pullArrowsGroup = new THREE.Group();

  for (const arrow of pullArrows) {
    if (!arrow || !Array.isArray(arrow.origin) || !Array.isArray(arrow.direction)) continue;
    const isMain = arrow.kind === "cavity" || arrow.kind === "core";
    const len = isMain ? mainLen : sideLen;
    const rad = isMain ? mainRadius : sideRadius;
    const colorHex = colorMap[arrow.kind] ?? 0x22d3ee;
    pullArrowsGroup.add(build3DArrow(arrow.origin, arrow.direction, len, rad, colorHex));
  }

  pullArrowsGroup.visible = state.showPartingLine;
  scene.add(pullArrowsGroup);

  if (el.partingLineLegend) {
    el.partingLineLegend.classList.remove("hidden");
  }
}

/**
 * Render the backend's indexed triangle mesh as a non-indexed BufferGeometry
 * with per-triangle defect vertex colors (Critical=#ff2d55, Warning=#ffb020, Pass=#cbd5e1).
 */
function applyDefectColors(defectsToShow = [], isolateMode = false) {
  const colorAttr = currentMeshObject?.geometry?.attributes?.color;
  if (!colorAttr) return;

  const colors = colorAttr.array;
  const triCount = Math.floor(colorAttr.count / 3);
  const faceSeverity = new Uint8Array(triCount);

  for (const defect of defectsToShow) {
    const sevCode =
      defect.severity === "critical" ? 2 : defect.severity === "warning" ? 1 : 0;
    if (sevCode === 0 || !Array.isArray(defect.face_indices)) continue;

    for (const faceIdx of defect.face_indices) {
      if (faceIdx >= 0 && faceIdx < triCount && sevCode > faceSeverity[faceIdx]) {
        faceSeverity[faceIdx] = sevCode;
      }
    }
  }

  const neutralColor = isolateMode ? COLOR_DIMMED : COLOR_PASS;

  for (let t = 0; t < triCount; t++) {
    const sev = faceSeverity[t];
    const c =
      sev === 2 ? COLOR_CRITICAL : sev === 1 ? COLOR_WARNING : neutralColor;

    const base = t * 9;
    colors[base] = c.r;
    colors[base + 1] = c.g;
    colors[base + 2] = c.b;
    colors[base + 3] = c.r;
    colors[base + 4] = c.g;
    colors[base + 5] = c.b;
    colors[base + 6] = c.r;
    colors[base + 7] = c.g;
    colors[base + 8] = c.b;
  }

  colorAttr.needsUpdate = true;
}

function b64ToTypedArray(b64, Ctor) {
  if (!b64) return new Ctor(0);
  const binStr = atob(b64);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) {
    bytes[i] = binStr.charCodeAt(i);
  }
  return new Ctor(bytes.buffer);
}

function renderAnalyzedMesh(meshData, defects = []) {
  clearPullArrows();
  if (currentMeshGroup) {
    scene.remove(currentMeshGroup);
    currentMeshGroup = null;
  }
  if (currentMeshObject) {
    currentMeshObject.geometry.dispose();
    currentMeshObject.material.dispose();
    currentMeshObject = null;
  }
  if (currentCreaseLines) {
    currentCreaseLines.geometry.dispose();
    currentCreaseLines.material.dispose();
    currentCreaseLines = null;
  }
  focusMarker.visible = false;
  state.selectedDefectId = null;

  const verts = b64ToTypedArray(meshData?.vertices_b64, Float32Array);
  const faces = b64ToTypedArray(meshData?.faces_b64, Uint32Array);
  const faceCount = Number(meshData?.face_count || Math.floor(faces.length / 3));
  if (verts.length === 0 || faceCount === 0) {
    throw new Error("Server returned an empty mesh payload.");
  }

  // 1. Build non-indexed BufferGeometry directly from TypedArrays (zero toNonIndexed overhead)
  const posArray = new Float32Array(faceCount * 9);
  const colorArray = new Float32Array(faceCount * 9);
  for (let t = 0; t < faceCount; t++) {
    const fBase = t * 3;
    const pBase = t * 9;
    const i0 = faces[fBase] * 3;
    const i1 = faces[fBase + 1] * 3;
    const i2 = faces[fBase + 2] * 3;

    posArray[pBase] = verts[i0];
    posArray[pBase + 1] = verts[i0 + 1];
    posArray[pBase + 2] = verts[i0 + 2];
    posArray[pBase + 3] = verts[i1];
    posArray[pBase + 4] = verts[i1 + 1];
    posArray[pBase + 5] = verts[i1 + 2];
    posArray[pBase + 6] = verts[i2];
    posArray[pBase + 7] = verts[i2 + 1];
    posArray[pBase + 8] = verts[i2 + 2];
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(posArray, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colorArray, 3));
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  const material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.38,
    metalness: 0.08,
    side: THREE.DoubleSide,
    wireframe: state.wireframe,
  });

  currentMeshObject = new THREE.Mesh(geometry, material);
  applyDefectColors(defects, false);

  currentMeshGroup = new THREE.Group();
  currentMeshGroup.add(currentMeshObject);

  // Subtle structural crease edges (skipped on ultra-dense meshes >35k tris)
  if (faceCount <= 35000) {
    const edgesGeo = new THREE.EdgesGeometry(geometry, 32);
    const edgesMat = new THREE.LineBasicMaterial({
      color: 0x1e293b,
      transparent: true,
      opacity: 0.28,
    });
    currentCreaseLines = new THREE.LineSegments(edgesGeo, edgesMat);
    currentMeshGroup.add(currentCreaseLines);
  }

  scene.add(currentMeshGroup);

  el.emptyViewportOverlay.classList.add("hidden");
  fitCameraToMesh(geometry);
}

function fitCameraToMesh(geometry) {
  const sphere = geometry.boundingSphere;
  if (!sphere) return;

  const center = sphere.center.clone();
  const radius = Math.max(sphere.radius, 10);
  const fovRad = THREE.MathUtils.degToRad(camera.fov);
  const distance = (radius / Math.sin(fovRad / 2)) * 1.15;

  const viewDir = new THREE.Vector3(0.75, -0.85, 0.65).normalize();
  defaultTarget.copy(center);
  defaultCameraPos.copy(center).addScaledVector(viewDir, distance);

  // Scale focus marker proportionally to part size
  const markerScale = Math.max(0.4, Math.min(2.5, radius * 0.035));
  focusMarker.scale.setScalar(markerScale);

  animateCameraTo(defaultTarget, defaultCameraPos, 500);
}

// ---------------------------------------------------------------------------
// Error Toast Helpers
// ---------------------------------------------------------------------------
function showError(message) {
  el.errorMessage.textContent = message;
  el.errorBanner.classList.remove("hidden");
}

function hideError() {
  el.errorBanner.classList.add("hidden");
}

// ---------------------------------------------------------------------------
// Profiles & Dynamic Sliders
// ---------------------------------------------------------------------------
async function loadProfiles() {
  try {
    const res = await fetch("/api/profiles");
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching /api/profiles`);
    const data = await res.json();
    const profiles = data.profiles || [];

    state.profiles = profiles;
    state.profilesById.clear();
    profiles.forEach((p) => state.profilesById.set(p.id, p));

    renderProfileDropdown(profiles);

    if (profiles.length > 0) {
      selectProfile(profiles[0].id);
    }
  } catch (err) {
    showError(`Failed to load process profiles: ${err.message}`);
  }
}

function renderProfileDropdown(profiles) {
  el.processSelect.innerHTML = "";
  const groups = [
    { key: "additive", label: "Additive" },
    { key: "subtractive", label: "Subtractive" },
    { key: "formative", label: "Formative" },
  ];

  for (const grp of groups) {
    const matching = profiles.filter(
      (p) => (p.category || "").toLowerCase() === grp.key
    );
    if (matching.length === 0) continue;

    const optgroup = document.createElement("optgroup");
    optgroup.label = grp.label;
    for (const p of matching) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.name;
      optgroup.appendChild(opt);
    }
    el.processSelect.appendChild(optgroup);
  }
}

function selectProfile(profileId) {
  const profile = state.profilesById.get(profileId);
  if (!profile) return;

  state.selectedProfileId = profileId;
  el.processSelect.value = profileId;
  el.processCategoryTag.textContent = profile.category || "custom";

  if (Array.isArray(profile.envelope_mm) && profile.envelope_mm.length === 3) {
    el.processEnvelopeInfo.textContent = `Envelope: ${profile.envelope_mm.join(" × ")} mm`;
  } else {
    el.processEnvelopeInfo.textContent = "Envelope: —";
  }

  // Show/hide Allow Part Flips based on supports_flips
  if (profile.supports_flips) {
    el.flipsControlWrapper.classList.remove("hidden");
    state.allowFlips = true;
    el.allowFlipsCheckbox.checked = true;
  } else {
    el.flipsControlWrapper.classList.add("hidden");
    state.allowFlips = false;
    el.allowFlipsCheckbox.checked = false;
  }

  // Initialize slider values from profile defaults
  state.sliderValues = {};
  const sliders = profile.customizable_sliders || [];
  for (const s of sliders) {
    state.sliderValues[s.key] = s.default;
  }
  renderSliders(sliders);
}

function renderSliders(sliders) {
  el.slidersContainer.innerHTML = "";
  if (!sliders || sliders.length === 0) {
    el.slidersContainer.innerHTML =
      '<p class="text-xs text-slate-500">No customizable parameters for this process.</p>';
    return;
  }

  for (const slider of sliders) {
    const wrapper = document.createElement("div");
    wrapper.className = "space-y-1.5";

    const val = state.sliderValues[slider.key] ?? slider.default;
    const header = document.createElement("div");
    header.className = "flex items-center justify-between text-xs";

    const label = document.createElement("label");
    label.className = "text-slate-300 font-medium";
    label.textContent = slider.label;
    label.htmlFor = `slider-${slider.key}`;

    const readout = document.createElement("span");
    readout.className = "font-mono text-[11px] text-sky-400";
    readout.textContent = `${val} ${slider.unit || ""}`.trim();

    header.appendChild(label);
    header.appendChild(readout);

    const input = document.createElement("input");
    input.type = "range";
    input.id = `slider-${slider.key}`;
    input.className = "dfm-slider";
    input.min = String(slider.min);
    input.max = String(slider.max);
    input.step = String(slider.step);
    input.value = String(val);

    input.addEventListener("input", () => {
      const parsed = Number(input.value);
      state.sliderValues[slider.key] = parsed;
      readout.textContent = `${parsed} ${slider.unit || ""}`.trim();
    });

    const boundsRow = document.createElement("div");
    boundsRow.className = "flex justify-between text-[10px] font-mono text-slate-500";
    boundsRow.innerHTML = `<span>${slider.min} ${slider.unit || ""}</span><span>${slider.max} ${slider.unit || ""}</span>`;

    wrapper.appendChild(header);
    wrapper.appendChild(input);
    wrapper.appendChild(boundsRow);
    el.slidersContainer.appendChild(wrapper);
  }
}

// ---------------------------------------------------------------------------
// Sample Parts Dropdown
// ---------------------------------------------------------------------------
async function loadSampleList() {
  try {
    const res = await fetch("/api/samples");
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching /api/samples`);
    const data = await res.json();
    const samples = data.samples || [];

    state.samplesByFilename = new Map();
    el.sampleSelect.innerHTML = '<option value="">Load Sample Part…</option>';
    for (const item of samples) {
      const sample =
        typeof item === "string"
          ? { filename: item, label: item, recommended_process: "", description: "" }
          : item;
      state.samplesByFilename.set(sample.filename, sample);
      const opt = document.createElement("option");
      opt.value = sample.filename;
      opt.textContent = sample.label || sample.filename;
      el.sampleSelect.appendChild(opt);
    }
  } catch (err) {
    showError(`Failed to list sample parts: ${err.message}`);
  }
}

function setStatusBar(text, tone = "idle") {
  if (!el.statusBarText || !el.statusBarDot) return;
  el.statusBarText.textContent = text;
  const dotColors = {
    idle: "bg-slate-500",
    busy: "bg-sky-400 animate-pulse",
    ready: "bg-emerald-400",
    error: "bg-red-400",
  };
  el.statusBarDot.className = `w-1.5 h-1.5 rounded-full ${dotColors[tone] || dotColors.idle}`;
}

function setBusyUI(isBusy, labelText = "Analyze Part") {
  el.analyzeBtn.disabled = isBusy || !state.currentMeshId;
  if (el.shootoutBtn) {
    el.shootoutBtn.disabled = isBusy || !state.currentMeshId;
  }
  if (el.runAiReviewBtn) {
    el.runAiReviewBtn.disabled = isBusy || !state.currentMeshId;
  }
  el.analyzeSpinner.classList.toggle("hidden", !isBusy);
  el.analyzeBtnLabel.textContent = isBusy ? labelText : "Analyze Part";
}

function setCurrentFile(file) {
  state.currentFile = file;
  el.activeFileName.textContent = file.name;
  el.activeFileName.title = file.name;
  el.activeFileDot.classList.remove("bg-slate-600");
  el.activeFileDot.classList.add("bg-emerald-400");
}

function resetScorecardForLoadedPart(uploadData) {
  state.currentReport = null;
  state.selectedDefectId = null;

  el.readyStatusPrompt.classList.remove("hidden");
  el.verdictPill.textContent = "PART LOADED";
  el.verdictPill.className =
    "inline-flex items-center px-2.5 py-1 rounded-full text-[11px] font-bold tracking-wide bg-sky-500/15 text-sky-300 border border-sky-500/40";
  el.orientationReadout.textContent = "Orientation: Pending analysis";
  el.scoreBadge.textContent = "—";
  el.scoreBadge.className =
    "w-16 h-16 rounded-full border-2 border-slate-700 bg-surface-950 flex items-center justify-center font-mono text-xl font-bold text-slate-400";

  const bbox = Array.isArray(uploadData.bounding_box_mm) ? uploadData.bounding_box_mm : [];
  const bboxStr = bbox.length === 3 ? bbox.map((v) => Number(v).toFixed(1)).join(" × ") : "—";
  el.metricBBox.textContent = bboxStr;
  el.metricBBox.title = `${bboxStr} mm`;
  el.metricVolume.textContent =
    uploadData.volume_cm3 !== undefined ? `${Number(uploadData.volume_cm3).toFixed(1)} cm³` : "—";
  el.metricTriangles.textContent =
    uploadData.triangle_count !== undefined
      ? Number(uploadData.triangle_count).toLocaleString()
      : "—";

  el.assessmentTitle.textContent = "Process Assessment";
  el.assessmentBadge.textContent = "—";
  el.assessmentBadge.className =
    "text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700";
  el.assessmentSubtitle.textContent = "Select process & orientation, then click Analyze Part";
  el.assessmentBody.innerHTML = "";

  el.defectCountBadge.textContent = "0 issues";
  el.defectsList.innerHTML = `
    <div class="rounded-lg border border-dashed border-slate-800 p-4 text-center text-xs text-slate-400">
      Part loaded — select process &amp; orientation, then click <strong class="text-slate-200">Analyze Part</strong>.
    </div>
  `;
}

async function uploadCadFile(file) {
  if (!file || state.isUploading || state.isAnalyzing) return;
  hideError();
  setCurrentFile(file);
  state.isUploading = true;
  state.currentMeshId = null;
  state.originalMeshId = null;
  state.lastVerifiedPatch = null;
  if (el.switchBackOriginalBtn) {
    el.switchBackOriginalBtn.classList.add("hidden");
  }
  setBusyUI(true, "Loading 3D geometry…");
  setStatusBar("Loading 3D geometry…", "busy");

  const t0 = performance.now();
  try {
    const formData = new FormData();
    formData.append("file", file);

    const res = await fetch("/api/upload", {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        detail = errBody.detail || JSON.stringify(errBody);
      } catch {
        detail = (await res.text()) || detail;
      }
      throw new Error(detail);
    }

    const data = await res.json();
    state.currentMeshId = data.mesh_id;
    renderAnalyzedMesh(data.mesh, []);
    resetScorecardForLoadedPart(data);
    const loadMs = Math.round(performance.now() - t0);
    setStatusBar(`Loaded (${Number(data.triangle_count).toLocaleString()} tris) in ${loadMs} ms`, "ready");
  } catch (err) {
    state.currentMeshId = null;
    setStatusBar("Upload failed", "error");
    showError(err.message || "Failed to load CAD geometry.");
  } finally {
    state.isUploading = false;
    setBusyUI(false);
  }
}

async function fetchAndLoadSample(filename) {
  if (!filename || state.isUploading || state.isAnalyzing) return;
  hideError();
  const sampleMeta = state.samplesByFilename?.get(filename) || null;
  state.isUploading = true;
  setBusyUI(true, "Loading 3D geometry…");
  setStatusBar(`Fetching ${filename}…`, "busy");

  try {
    const res = await fetch(`/api/samples/${encodeURIComponent(filename)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status} downloading ${filename}`);
    const blob = await res.blob();
    const file = new File([blob], filename, { type: blob.type || "application/octet-stream" });
    state.isUploading = false;
    await uploadCadFile(file);

    if (sampleMeta) {
      if (sampleMeta.recommended_process && state.profilesById.has(sampleMeta.recommended_process)) {
        el.processSelect.value = sampleMeta.recommended_process;
        selectProfile(sampleMeta.recommended_process);
      }
      if (sampleMeta.description) {
        setStatusBar(sampleMeta.description, "ready");
      }
    }
  } catch (err) {
    state.isUploading = false;
    setBusyUI(false);
    setStatusBar("Sample load failed", "error");
    showError(`Could not load sample "${filename}": ${err.message}`);
  }
}

// ---------------------------------------------------------------------------
// Analysis Execution (JSON POST /api/analyze on cached mesh_id)
// ---------------------------------------------------------------------------
function buildOverridesPayload() {
  const isAuto = state.buildAxis === "AUTO";
  const overrides = {
    build_axis: state.buildAxis,
    flip_part: isAuto ? false : Boolean(state.flipPart),
  };

  const profile = state.profilesById.get(state.selectedProfileId);
  if (profile && profile.supports_flips) {
    overrides.allow_flips = Boolean(state.allowFlips);
  }

  // Forward matching CustomOverrides fields from active sliders
  const directKeys = [
    "min_wall_mm",
    "max_wall_mm",
    "max_overhang_deg",
    "min_draft_deg",
    "tool_diameter_mm",
    "max_cut_depth_mm",
    "max_setups",
    "max_tilt_angle_deg",
    "nozzle_diameter_mm",
    "layer_height_mm",
    "build_plate_xy_mm",
    "shore_hardness_a",
    "min_escape_hole_mm",
    "min_internal_corner_radius_mm",
  ];
  for (const key of directKeys) {
    if (state.sliderValues[key] !== undefined && state.sliderValues[key] !== null) {
      overrides[key] = Number(state.sliderValues[key]);
    }
  }
  if (state.sliderValues.endmill_diameter_mm !== undefined) {
    overrides.tool_diameter_mm = Number(state.sliderValues.endmill_diameter_mm);
  }
  if (state.sliderValues.max_side_actions !== undefined) {
    overrides.allowed_slides = Number(state.sliderValues.max_side_actions);
  }
  if (state.sliderValues.circumscribing_circle_mm !== undefined) {
    overrides.max_ccd_mm = Number(state.sliderValues.circumscribing_circle_mm);
  }
  if (state.sliderValues.max_wall_thickness_ratio !== undefined) {
    overrides.max_wall_ratio = Number(state.sliderValues.max_wall_thickness_ratio);
  }
  // Extrusion and CNC share this slider key: a die-tongue limit for one, tool reach for the other
  if (state.sliderValues.max_pocket_depth_to_width_ratio !== undefined) {
    const ratio = Number(state.sliderValues.max_pocket_depth_to_width_ratio);
    if (state.selectedProfileId === "aluminum_extrusion") overrides.max_tongue_ratio = ratio;
    else overrides.max_tool_reach_ratio = ratio;
  }

  return overrides;
}

async function runAnalysis() {
  if (state.isAnalyzing || state.isUploading) return;
  if (!state.currentMeshId) {
    showError("Please open a .STL or .STEP file or pick a sample part first.");
    return;
  }
  if (!state.selectedProfileId) {
    showError("Please select a manufacturing process profile.");
    return;
  }

  hideError();
  state.isAnalyzing = true;
  setBusyUI(true, "Analyzing geometry…");
  setStatusBar("Running DFM checks…", "busy");

  const t0 = performance.now();
  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mesh_id: state.currentMeshId,
        process_id: state.selectedProfileId,
        overrides: buildOverridesPayload(),
      }),
    });

    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        detail = errBody.detail || JSON.stringify(errBody);
      } catch {
        detail = (await res.text()) || detail;
      }
      throw new Error(detail);
    }

    const data = await res.json();
    state.currentReport = data.report;
    state.selectedDefectId = null;
    el.readyStatusPrompt.classList.add("hidden");

    renderAnalyzedMesh(data.mesh, data.report?.defects || []);
    renderPullArrows(data.report?.formative_assessment?.pull_arrows);
    renderScorecard(data.report);

    const backendMs =
      data.report?.elapsed_ms !== undefined && data.report?.elapsed_ms !== null
        ? Math.round(Number(data.report.elapsed_ms))
        : Math.round(performance.now() - t0);
    setStatusBar(`Analyzed in ${backendMs} ms`, "ready");
  } catch (err) {
    setStatusBar("Analysis failed", "error");
    showError(err.message || "Unexpected error during DFM analysis.");
  } finally {
    state.isAnalyzing = false;
    setBusyUI(false);
  }
}

// ---------------------------------------------------------------------------
// Right Sidebar Rendering: Scorecard, CNC Assessment, Defect Inspector
// ---------------------------------------------------------------------------
function renderScorecard(report) {
  if (!report) return;

  // Score badge
  const score = Number(report.manufacturability_score ?? 0);
  el.scoreBadge.textContent = String(score);
  el.scoreBadge.className =
    "w-16 h-16 rounded-full border-2 bg-surface-950 flex items-center justify-center font-mono text-xl font-bold " +
    (score >= 85
      ? "border-emerald-500 text-emerald-400"
      : score >= 50
      ? "border-amber-500 text-amber-400"
      : "border-red-500 text-red-400");

  // Verdict pill
  const verdict = report.verdict || "FAIL";
  const verdictStyles = {
    PASS: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
    PASS_WITH_CHANGES: "bg-amber-500/15 text-amber-300 border-amber-500/40",
    FAIL: "bg-red-500/15 text-red-300 border-red-500/40",
  };
  el.verdictPill.textContent = verdict.replaceAll("_", " ");
  el.verdictPill.className =
    "inline-flex items-center px-2.5 py-1 rounded-full text-[11px] font-bold tracking-wide border " +
    (verdictStyles[verdict] || verdictStyles.FAIL);

  el.orientationReadout.textContent = report.selected_orientation
    ? `Orientation: ${report.selected_orientation}`
    : "Orientation: —";

  // Metrics
  const bbox = Array.isArray(report.bounding_box_mm) ? report.bounding_box_mm : [];
  const bboxStr = bbox.length === 3 ? bbox.map((v) => Number(v).toFixed(1)).join(" × ") : "—";
  el.metricBBox.textContent = bboxStr;
  el.metricBBox.title = `${bboxStr} mm`;
  el.metricVolume.textContent =
    report.volume_cm3 !== undefined ? `${Number(report.volume_cm3).toFixed(1)} cm³` : "—";
  el.metricTriangles.textContent =
    report.triangle_count !== undefined ? Number(report.triangle_count).toLocaleString() : "—";

  renderProcessAssessment(report);
  renderDefectsList(report.defects || []);
}

function renderProgressBarRow(label, pctValue, passThreshold = 96) {
  const val = Math.max(0, Math.min(100, Number(pctValue ?? 0)));
  const barColor =
    val >= passThreshold ? "bg-emerald-500" : val >= 80 ? "bg-amber-500" : "bg-red-500";
  return `
    <div class="space-y-1">
      <div class="flex items-center justify-between text-[11px]">
        <span class="text-slate-400">${label}</span>
        <span class="font-mono text-slate-200">${val.toFixed(1)}%</span>
      </div>
      <div class="w-full h-1.5 rounded-full bg-surface-950 overflow-hidden">
        <div class="h-full rounded-full ${barColor} transition-all duration-300" style="width: ${val}%"></div>
      </div>
    </div>
  `;
}

function renderProcessAssessment(report) {
  el.assessmentBody.innerHTML = "";

  if (report.cnc_assessment) {
    const cnc = report.cnc_assessment;
    el.assessmentTitle.textContent = "CNC Axis & Flip Assessment";
    el.assessmentSubtitle.textContent = cnc.min_axes_required || "Unknown";
    const flips = Number(cnc.flips_required ?? 0);
    el.assessmentBadge.textContent = flips === 1 ? "1 flip" : `${flips} flips`;
    el.assessmentBadge.className =
      "text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700";

    const pct = cnc.accessible_face_pct || {};
    const rows = [
      { key: "z_plus", label: "+Z (1 Setup)" },
      { key: "z_both", label: "±Z (1 Flip)" },
      { key: "cardinal_6", label: "Cardinal 6 (3+2)" },
      { key: "hemisphere", label: "5-Axis Hemisphere" },
    ];
    el.assessmentBody.innerHTML = rows
      .map((r) => renderProgressBarRow(r.label, pct[r.key], 96))
      .join("");
    return;
  }

  if (report.additive_assessment) {
    const add = report.additive_assessment;
    el.assessmentTitle.textContent = "Printability & Support Metrics";
    el.assessmentSubtitle.textContent = `Support Risk: ${add.support_risk}`;

    const riskStyles = {
      None: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
      Low: "bg-sky-500/15 text-sky-300 border-sky-500/40",
      Medium: "bg-amber-500/15 text-amber-300 border-amber-500/40",
      High: "bg-red-500/15 text-red-300 border-red-500/40",
    };
    el.assessmentBadge.textContent = `${add.support_risk} Risk`;
    el.assessmentBadge.className =
      "text-[10px] font-mono px-2 py-0.5 rounded border " +
      (riskStyles[add.support_risk] || riskStyles.Low);

    el.assessmentBody.innerHTML = `
      <div class="grid grid-cols-3 gap-2 pt-1">
        <div class="rounded bg-surface-950/90 border border-slate-800 p-2">
          <p class="text-[10px] text-slate-500 uppercase">Bed Contact</p>
          <p class="text-xs font-mono font-semibold text-slate-200 mt-0.5">${Number(add.bed_contact_area_cm2).toFixed(2)} cm²</p>
        </div>
        <div class="rounded bg-surface-950/90 border border-slate-800 p-2">
          <p class="text-[10px] text-slate-500 uppercase">Overhang</p>
          <p class="text-xs font-mono font-semibold text-slate-200 mt-0.5">${Number(add.overhang_area_cm2).toFixed(2)} cm²</p>
        </div>
        <div class="rounded bg-surface-950/90 border border-slate-800 p-2">
          <p class="text-[10px] text-slate-500 uppercase">Build Height</p>
          <p class="text-xs font-mono font-semibold text-slate-200 mt-0.5">${Number(add.build_height_mm).toFixed(1)} mm</p>
        </div>
      </div>
    `;
    return;
  }

  if (report.formative_assessment) {
    const form = report.formative_assessment;
    el.assessmentTitle.textContent = "Mold / Castability Metrics";
    el.assessmentSubtitle.textContent = form.requires_side_actions
      ? "Side-action slides or lifters required"
      : "Straight two-part pull compatible";

    el.assessmentBadge.textContent = form.requires_side_actions
      ? "Side Actions: Yes"
      : "Side Actions: No";
    el.assessmentBadge.className =
      "text-[10px] font-mono px-2 py-0.5 rounded border " +
      (form.requires_side_actions
        ? "bg-amber-500/15 text-amber-300 border-amber-500/40"
        : "bg-emerald-500/15 text-emerald-300 border-emerald-500/40");

    const negDraftArea = Number(form.negative_draft_area_cm2 ?? 0);
    const negDraftRow =
      negDraftArea > 0
        ? `
          <div class="flex items-center justify-between pt-1 text-[11px]">
            <span class="text-red-300">Negative Draft Area</span>
            <span class="font-mono font-semibold text-red-400">${negDraftArea.toFixed(2)} cm²</span>
          </div>
        `
        : "";

    const intRegions = Number(form.internal_undercut_regions ?? 0);
    const extRegions = Number(form.external_undercut_regions ?? 0);
    const actionParts = [];
    if (intRegions > 0) actionParts.push(`${intRegions} Internal (Lifters/Core)`);
    if (extRegions > 0) actionParts.push(`${extRegions} External (Slide)`);
    const actionsText =
      actionParts.length > 0 ? actionParts.join(" • ") : "None (Straight 2-Part Pull)";

    el.assessmentBody.innerHTML =
      renderProgressBarRow("Pull-Axis Visibility", form.pull_axis_visibility_pct, 96) +
      renderProgressBarRow("Draft Compliance", form.draft_compliance_pct, 95) +
      `
        <div class="space-y-1.5 pt-1.5 border-t border-slate-800/80 text-[11px]">
          <div class="flex items-center justify-between">
            <span class="text-slate-400">Mold Pull</span>
            <span class="font-mono font-semibold text-cyan-300">±Z (2-Part Pull)</span>
          </div>
          <div class="flex items-center justify-between gap-2">
            <span class="text-slate-400 shrink-0">Required Actions</span>
            <span class="font-mono font-semibold text-right ${actionParts.length > 0 ? "text-amber-300" : "text-emerald-300"}">${actionsText}</span>
          </div>
          <div class="flex items-center justify-between">
            <span class="text-slate-400">Undercut Area</span>
            <span class="font-mono font-semibold text-slate-200">${Number(form.undercut_area_cm2).toFixed(2)} cm²</span>
          </div>
          ${negDraftRow}
        </div>
      `;
    return;
  }

  if (report.extrusion_assessment) {
    const ext = report.extrusion_assessment;
    el.assessmentTitle.textContent = "Extrusion Profile Metrics";
    if (!ext.is_constant_cross_section) {
      el.assessmentSubtitle.textContent = "Non-extrudable 3D geometry";
    } else if (ext.secondary_ops_needed) {
      el.assessmentSubtitle.textContent = "Extrusion + secondary CNC ops";
    } else {
      el.assessmentSubtitle.textContent = "Pure extrusion profile";
    }

    const typeStyles = {
      Solid: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
      "Semi-Hollow": "bg-sky-500/15 text-sky-300 border-sky-500/40",
      Hollow: "bg-amber-500/15 text-amber-300 border-amber-500/40",
    };
    el.assessmentBadge.textContent = ext.profile_type || "Solid";
    el.assessmentBadge.className =
      "text-[10px] font-mono px-2 py-0.5 rounded border " +
      (typeStyles[ext.profile_type] || typeStyles.Solid);

    const tongueOver = Number(ext.tongue_ratio) > Number(ext.max_tongue_ratio);
    const ccdOver = Number(ext.circumscribing_circle_mm) > Number(ext.max_ccd_mm);
    el.assessmentBody.innerHTML =
      renderProgressBarRow("Metal Kept After Machining", 100 - Number(ext.machined_away_pct), 97.5) +
      `
        <div class="space-y-1.5 pt-1.5 border-t border-slate-800/80 text-[11px]">
          <div class="flex items-center justify-between">
            <span class="text-slate-400">Circumscribing Circle (CCD)</span>
            <span class="font-mono font-semibold ${ccdOver ? "text-red-400" : "text-slate-200"}">${Number(ext.circumscribing_circle_mm).toFixed(1)} mm / ${Number(ext.max_ccd_mm).toFixed(0)} mm</span>
          </div>
          <div class="flex items-center justify-between">
            <span class="text-slate-400">Wall Thickness Ratio</span>
            <span class="font-mono font-semibold text-slate-200">${Number(ext.wall_thickness_ratio).toFixed(2)}x</span>
          </div>
          <div class="flex items-center justify-between">
            <span class="text-slate-400">Tongue Depth-to-Gap</span>
            <span class="font-mono font-semibold ${tongueOver ? "text-amber-300" : "text-slate-200"}">${Number(ext.tongue_ratio).toFixed(2)} / ${Number(ext.max_tongue_ratio).toFixed(1)}</span>
          </div>
          <div class="flex items-center justify-between">
            <span class="text-slate-400">Secondary Machining</span>
            <span class="font-mono font-semibold ${ext.secondary_ops_needed ? "text-amber-300" : "text-emerald-300"}">${ext.secondary_ops_needed ? "Yes" : "No"}</span>
          </div>
        </div>
      `;
    return;
  }

  el.assessmentTitle.textContent = "Process Assessment";
  el.assessmentSubtitle.textContent = "No process-specific metrics available";
  el.assessmentBadge.textContent = "—";
}

function formatDefectType(type) {
  if (type === "negative_draft") return "Negative Draft (Die-Lock)";
  if (type === "non_extrudable") return "Non-Extrudable Profile";
  if (type === "deep_channel") return "Deep Narrow Channel";
  return (type || "defect")
    .split("_")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

function renderDefectsList(defects) {
  el.defectCountBadge.textContent =
    defects.length === 1 ? "1 issue" : `${defects.length} issues`;
  el.defectsList.innerHTML = "";

  if (defects.length === 0) {
    el.defectsList.innerHTML = `
      <div class="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-4 text-center">
        <p class="text-xs font-semibold text-emerald-300">No manufacturability defects detected</p>
        <p class="text-[11px] text-emerald-200/75 mt-1">All checked geometry metrics satisfy the selected process thresholds.</p>
      </div>
    `;
    return;
  }

  for (const defect of defects) {
    const isCritical = defect.severity === "critical";
    const isWarning = defect.severity === "warning";

    const borderClass = isCritical
      ? "border-red-500/35 hover:border-red-400/70"
      : isWarning
      ? "border-amber-500/35 hover:border-amber-400/70"
      : "border-slate-700 hover:border-slate-500";

    const pillClass = isCritical
      ? "bg-red-500/15 text-red-300 border-red-500/40"
      : isWarning
      ? "bg-amber-500/15 text-amber-300 border-amber-500/40"
      : "bg-slate-700/50 text-slate-300 border-slate-600";

    const dotClass = isCritical
      ? "bg-[#ff2d55]"
      : isWarning
      ? "bg-[#ffb020]"
      : "bg-sky-400";

    const card = document.createElement("button");
    card.type = "button";
    card.dataset.defectId = defect.id;
    card.className = `defect-card w-full text-left rounded-lg bg-surface-850 border ${borderClass} p-3 space-y-2 transition-all cursor-pointer focus:outline-none`;

    const unit = defect.unit ? ` ${defect.unit}` : "";
    card.innerHTML = `
      <div class="flex items-center justify-between gap-2">
        <div class="flex items-center gap-2 min-w-0">
          <span class="w-2 h-2 rounded-full shrink-0 ${dotClass}"></span>
          <span class="text-xs font-semibold text-slate-100 truncate">${defect.id === "extrusion_secondary_ops" ? "Secondary Machining" : formatDefectType(defect.defect_type)}</span>
        </div>
        <span class="text-[10px] font-mono uppercase px-1.5 py-0.5 rounded border shrink-0 ${pillClass}">${defect.severity}</span>
      </div>
      <p class="text-[11px] text-slate-300 leading-relaxed">${defect.summary}</p>
      <div class="flex items-center justify-between pt-1 border-t border-slate-800/80 text-[11px] font-mono">
        <span class="text-slate-400">Measured: <strong class="text-slate-100">${defect.measured_value}${unit}</strong></span>
        <span class="text-slate-400">Limit: <strong class="text-slate-200">${defect.threshold_value}${unit}</strong></span>
      </div>
    `;

    card.addEventListener("click", () => focusOnDefect(defect, card));
    el.defectsList.appendChild(card);
  }
}

function clearDefectSelection() {
  state.selectedDefectId = null;
  document.querySelectorAll(".defect-card").forEach((node) => {
    node.classList.remove("ring-1", "ring-sky-400", "bg-surface-800");
  });
  focusMarker.visible = false;
  applyDefectColors(state.currentReport?.defects || [], false);
}

function focusOnDefect(defect, cardElement) {
  // Toggle off isolation when clicking the already-selected defect card
  if (state.selectedDefectId === defect.id) {
    clearDefectSelection();
    return;
  }

  state.selectedDefectId = defect.id;

  // Highlight active card
  document.querySelectorAll(".defect-card").forEach((node) => {
    node.classList.remove("ring-1", "ring-sky-400", "bg-surface-800");
  });
  cardElement.classList.add("ring-1", "ring-sky-400", "bg-surface-800");

  // Isolate only this defect's faces on the 3D mesh (dim all others to mid-slate #64748b)
  applyDefectColors([defect], true);

  const c = defect.centroid_mm;
  if (!Array.isArray(c) || c.length !== 3) return;

  const target = new THREE.Vector3(Number(c[0]), Number(c[1]), Number(c[2]));
  focusMarker.position.copy(target);
  focusMarker.visible = true;

  // Compute a close, unobstructed camera offset along the current viewing direction
  const offsetDir = camera.position.clone().sub(controls.target);
  if (offsetDir.lengthSq() < 1e-4) {
    offsetDir.set(1, -1, 0.8);
  }
  const partRadius = currentMeshObject?.geometry?.boundingSphere?.radius || 45;
  const focusDistance = Math.max(35, Math.min(partRadius * 1.45, offsetDir.length()));
  const newCamPos = target.clone().addScaledVector(offsetDir.normalize(), focusDistance);

  animateCameraTo(target, newCamPos, 480);
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------
function bindEvents() {
  // File picker -> upload geometry only (do not auto-analyze)
  el.uploadBtn.addEventListener("click", () => el.cadFileInput.click());
  el.cadFileInput.addEventListener("change", () => {
    const file = el.cadFileInput.files?.[0];
    if (!file) return;
    el.sampleSelect.value = "";
    uploadCadFile(file);
  });

  // Drag & drop directly onto 3D viewport -> upload geometry only
  el.viewportSection.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.viewportSection.classList.add("ring-2", "ring-inset", "ring-sky-500/60");
  });
  el.viewportSection.addEventListener("dragleave", () => {
    el.viewportSection.classList.remove("ring-2", "ring-inset", "ring-sky-500/60");
  });
  el.viewportSection.addEventListener("drop", (e) => {
    e.preventDefault();
    el.viewportSection.classList.remove("ring-2", "ring-inset", "ring-sky-500/60");
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    el.sampleSelect.value = "";
    uploadCadFile(file);
  });

  // Sample dropdown -> fetch & upload geometry only
  el.sampleSelect.addEventListener("change", () => {
    const selected = el.sampleSelect.value;
    if (selected) {
      fetchAndLoadSample(selected);
    }
  });

  // Inference mode pill toggle (Cloud vs Air-Gapped Local)
  el.inferenceModeToggle.addEventListener("click", (e) => {
    const btn = e.target.closest(".mode-btn");
    if (!btn) return;
    const mode = btn.dataset.mode;
    state.inferenceMode = mode;

    el.inferenceModeToggle.querySelectorAll(".mode-btn").forEach((b) => {
      const active = b.dataset.mode === mode;
      const dot = b.querySelector("span");
      if (active) {
        b.className =
          "mode-btn px-2.5 py-1 rounded-full transition-all flex items-center gap-1.5 " +
          (mode === "cloud"
            ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
            : "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40");
        if (dot) {
          dot.className =
            "w-1.5 h-1.5 rounded-full " +
            (mode === "cloud" ? "bg-sky-400" : "bg-emerald-400");
        }
      } else {
        b.className =
          "mode-btn px-2.5 py-1 rounded-full transition-all flex items-center gap-1.5 text-slate-400 hover:text-slate-200 border border-transparent";
        if (dot) dot.className = "w-1.5 h-1.5 rounded-full bg-slate-500";
      }
    });

    el.inferenceModeBadge.textContent =
      mode === "cloud" ? "Cloud Mode" : "Air-Gapped Local";
    el.inferenceModeBadge.className =
      "text-[10px] font-mono " +
      (mode === "cloud" ? "text-sky-400" : "text-emerald-400");
  });

  // Process selector
  el.processSelect.addEventListener("change", () => {
    selectProfile(el.processSelect.value);
  });

  // Reset sliders
  el.resetSlidersBtn.addEventListener("click", () => {
    if (state.selectedProfileId) {
      selectProfile(state.selectedProfileId);
    }
  });

  function syncFlipButtonState() {
    const isAuto = state.buildAxis === "AUTO";
    el.flipPartBtn.disabled = isAuto;
    el.flipPartBtn.setAttribute("aria-pressed", String(!isAuto && state.flipPart));
    el.flipPartBtn.title = isAuto
      ? "Ignored in Auto mode (tournament picks the best polarity)"
      : "Flip part 180° around X axis";
    el.flipPartBtn.className =
      "w-full py-1.5 px-3 rounded-md border text-xs font-medium flex items-center justify-center gap-2 transition-colors " +
      (isAuto
        ? "bg-surface-850 border-slate-800 text-slate-500 opacity-50 cursor-not-allowed"
        : state.flipPart
          ? "bg-sky-500/20 border-sky-500/50 text-sky-300"
          : "bg-surface-850 hover:bg-slate-800 border-slate-700/90 text-slate-300");
  }
  syncFlipButtonState();

  // Build axis selector
  el.buildAxisGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".axis-btn");
    if (!btn) return;
    state.buildAxis = btn.dataset.axis;
    el.buildAxisGroup.querySelectorAll(".axis-btn").forEach((b) => {
      const active = b.dataset.axis === state.buildAxis;
      b.className =
        "axis-btn py-1.5 rounded text-xs font-mono font-semibold transition-colors " +
        (active
          ? "bg-sky-600 text-white shadow-sm"
          : "text-slate-400 hover:text-slate-200");
    });
    syncFlipButtonState();
  });

  // Flip 180° toggle
  el.flipPartBtn.addEventListener("click", () => {
    if (state.buildAxis === "AUTO") return;
    state.flipPart = !state.flipPart;
    syncFlipButtonState();
  });

  // Allow flips checkbox
  el.allowFlipsCheckbox.addEventListener("change", () => {
    state.allowFlips = el.allowFlipsCheckbox.checked;
  });

  // Analyze button
  el.analyzeBtn.addEventListener("click", () => runAnalysis());

  // Wireframe toggle
  el.wireframeBtn.addEventListener("click", () => {
    state.wireframe = !state.wireframe;
    el.wireframeBtn.classList.toggle("border-sky-500/60", state.wireframe);
    el.wireframeBtn.classList.toggle("text-sky-300", state.wireframe);
    if (currentMeshObject) {
      currentMeshObject.material.wireframe = state.wireframe;
    }
  });

  // Grid toggle
  el.gridBtn.addEventListener("click", () => {
    state.showGrid = !state.showGrid;
    el.gridBtn.setAttribute("aria-pressed", String(state.showGrid));
    el.gridBtn.classList.toggle("border-sky-500/60", state.showGrid);
    el.gridBtn.classList.toggle("text-sky-300", state.showGrid);
    el.gridBtn.classList.toggle("border-slate-700/80", !state.showGrid);
    el.gridBtn.classList.toggle("text-slate-300", !state.showGrid);
    if (gridHelper) {
      gridHelper.visible = state.showGrid && camera.position.z > -0.5;
    }
  });

  // Pull Arrows toggle
  el.partingLineBtn.addEventListener("click", () => {
    state.showPartingLine = !state.showPartingLine;
    el.partingLineBtn.setAttribute("aria-pressed", String(state.showPartingLine));
    el.partingLineBtn.classList.toggle("border-cyan-400/60", state.showPartingLine);
    el.partingLineBtn.classList.toggle("text-cyan-300", state.showPartingLine);
    el.partingLineBtn.classList.toggle("border-slate-700/80", !state.showPartingLine);
    el.partingLineBtn.classList.toggle("text-slate-300", !state.showPartingLine);
    if (pullArrowsGroup) {
      pullArrowsGroup.visible = state.showPartingLine;
    }
  });

  // Reset camera view & restore all defect colors
  el.resetViewBtn.addEventListener("click", () => {
    clearDefectSelection();
    animateCameraTo(defaultTarget, defaultCameraPos, 450);
  });

  // Dismiss error toast
  el.dismissErrorBtn.addEventListener("click", hideError);

  // Process Shootout modal triggers
  if (el.shootoutBtn) {
    el.shootoutBtn.addEventListener("click", () => runProcessShootout());
  }
  if (el.closeShootoutBtn) {
    el.closeShootoutBtn.addEventListener("click", closeShootoutModal);
  }
  if (el.shootoutModal) {
    el.shootoutModal.addEventListener("click", (e) => {
      if (e.target === el.shootoutModal) closeShootoutModal();
    });
  }
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && el.shootoutModal && !el.shootoutModal.classList.contains("hidden")) {
      closeShootoutModal();
    }
  });
}

function openShootoutModal() {
  if (!el.shootoutModal) return;
  el.shootoutModal.classList.remove("hidden");
}

function closeShootoutModal() {
  if (!el.shootoutModal) return;
  el.shootoutModal.classList.add("hidden");
}

function renderShootoutResults(data) {
  const results = Array.isArray(data?.results) ? data.results : [];
  el.shootoutMeta.textContent = `${data.filename} • ${results.length} processes ranked in ${Math.round(Number(data.elapsed_ms || 0))} ms`;
  el.shootoutTableBody.innerHTML = "";

  const categoryStyles = {
    additive: "bg-sky-500/15 text-sky-300 border-sky-500/40",
    subtractive: "bg-indigo-500/15 text-indigo-300 border-indigo-500/40",
    formative: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  };
  const verdictStyles = {
    PASS: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
    PASS_WITH_CHANGES: "bg-amber-500/15 text-amber-300 border-amber-500/40",
    FAIL: "bg-red-500/15 text-red-300 border-red-500/40",
  };

  results.forEach((item, idx) => {
    const tr = document.createElement("tr");
    tr.className = "hover:bg-slate-800/45 transition-colors";

    const scoreColor =
      item.score >= 85
        ? "text-emerald-400"
        : item.score >= 50
        ? "text-amber-400"
        : "text-red-400";
    const catClass =
      categoryStyles[item.category] || "bg-slate-800 text-slate-300 border-slate-700";
    const verClass = verdictStyles[item.verdict] || verdictStyles.FAIL;

    tr.innerHTML = `
      <td class="py-2.5 px-2.5 font-mono text-slate-500">${idx + 1}</td>
      <td class="py-2.5 px-2.5 font-medium text-slate-100 whitespace-nowrap">${item.process_name}</td>
      <td class="py-2.5 px-2.5">
        <span class="inline-flex px-1.5 py-0.5 rounded border font-mono text-[10px] uppercase ${catClass}">${item.category}</span>
      </td>
      <td class="py-2.5 px-2.5 text-right font-mono font-bold ${scoreColor}">${item.score}</td>
      <td class="py-2.5 px-2.5">
        <span class="inline-flex px-2 py-0.5 rounded-full border font-mono text-[10px] font-semibold whitespace-nowrap ${verClass}">${String(item.verdict || "").replaceAll("_", " ")}</span>
      </td>
      <td class="py-2.5 px-2.5 font-mono text-[11px] text-slate-400 whitespace-nowrap">${item.selected_orientation}</td>
      <td class="py-2.5 px-2.5 text-[11px] text-slate-300">${item.key_finding}</td>
      <td class="py-2.5 px-2.5 text-right">
        <button type="button" class="load-shootout-btn px-2.5 py-1 rounded bg-sky-600 hover:bg-sky-500 text-white text-[11px] font-medium whitespace-nowrap transition-colors">
          Load in 3D
        </button>
      </td>
    `;

    tr.querySelector(".load-shootout-btn").addEventListener("click", () => {
      closeShootoutModal();
      el.processSelect.value = item.process_id;
      selectProfile(item.process_id);
      runAnalysis();
    });

    el.shootoutTableBody.appendChild(tr);
  });
}

async function runProcessShootout() {
  if (!state.currentMeshId || state.isUploading || state.isAnalyzing) return;

  openShootoutModal();
  el.shootoutMeta.textContent = `Comparing all processes for ${state.currentFile?.name || "current part"}…`;
  el.shootoutLoading.classList.remove("hidden");
  el.shootoutError.classList.add("hidden");
  el.shootoutTableWrap.classList.add("hidden");

  try {
    const res = await fetch("/api/shootout", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mesh_id: state.currentMeshId }),
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        detail = errBody.detail || JSON.stringify(errBody);
      } catch {
        detail = (await res.text()) || detail;
      }
      throw new Error(detail);
    }
    const data = await res.json();
    renderShootoutResults(data);
    el.shootoutTableWrap.classList.remove("hidden");
  } catch (err) {
    el.shootoutError.textContent = `Shootout failed: ${err.message || err}`;
    el.shootoutError.classList.remove("hidden");
  } finally {
    el.shootoutLoading.classList.add("hidden");
  }
}

// ---------------------------------------------------------------------------
// AI Review Board (3-Agent Orchestration via POST /api/ai-review)
// ---------------------------------------------------------------------------
function switchRightTab(tabName) {
  const showAi = tabName === "ai";
  if (el.dfmMetricsPanel) el.dfmMetricsPanel.classList.toggle("hidden", showAi);
  if (el.aiReviewPanel) el.aiReviewPanel.classList.toggle("hidden", !showAi);

  if (el.tabMetricsBtn) {
    el.tabMetricsBtn.setAttribute("aria-selected", String(!showAi));
    el.tabMetricsBtn.className = !showAi
      ? "px-2.5 py-1 rounded bg-slate-800 text-slate-100 transition-colors"
      : "px-2.5 py-1 rounded text-slate-400 hover:text-slate-200 transition-colors";
  }
  if (el.tabAiReviewBtn) {
    el.tabAiReviewBtn.setAttribute("aria-selected", String(showAi));
    el.tabAiReviewBtn.className = showAi
      ? "px-2.5 py-1 rounded bg-amber-500/20 text-amber-300 border border-amber-500/40 transition-colors"
      : "px-2.5 py-1 rounded text-slate-400 hover:text-slate-200 transition-colors";
  }
}

function escapeHtml(raw) {
  return String(raw ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderAiReview(data) {
  const modeUsed = data.mode_used === "local" ? "Air-Gapped Local" : "Cloud";
  const modelName = data.model_name || (data.mode_used === "local" ? "Adaption DFM" : "gemini-3.8-flash");
  el.aiModeResultBadge.textContent = `${modeUsed}: ${modelName}`;
  el.aiModeResultBadge.className =
    "text-[10px] font-mono px-2 py-0.5 rounded border truncate " +
    (data.mode_used === "local"
      ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
      : "bg-sky-500/15 text-sky-300 border-sky-500/40");
  el.aiLatencyBadge.textContent = `${Math.round(Number(data.elapsed_ms || 0))} ms`;

  // Tool trace
  const trace = Array.isArray(data.tool_trace) ? data.tool_trace : [];
  el.aiToolTraceCount.textContent = String(trace.length);
  if (trace.length === 0) {
    el.aiToolTraceList.innerHTML =
      '<p class="text-[11px] text-slate-500 font-mono">No live kernel tool calls executed in this run.</p>';
  } else {
    el.aiToolTraceList.innerHTML = trace
      .map((t) => {
        const args = t.args || {};
        const delta = Number(t.after_score ?? 0) - Number(t.before_score ?? 0);
        const deltaSign = delta > 0 ? `+${delta}` : String(delta);
        const deltaClass = delta > 0 ? "text-emerald-400" : delta < 0 ? "text-red-400" : "text-slate-400";
        return `
          <div class="rounded bg-surface-950 border border-slate-800 p-2 font-mono text-[10px] space-y-0.5">
            <div class="flex items-center justify-between gap-2">
              <span class="text-cyan-300">#${t.call_index} ${escapeHtml(args.process_id || "variant")}</span>
              <span class="${deltaClass}">${t.before_score} → ${t.after_score} (${deltaSign})</span>
            </div>
            <div class="text-slate-400">
              axis=${escapeHtml(args.build_axis || "AUTO")} flip=${Boolean(args.flip_part)} • ${escapeHtml(t.verdict || "")} • ${t.defect_count ?? 0} defects
            </div>
          </div>
        `;
      })
      .join("");
  }

  // Agent 1: Process Strategist
  const strat = data.strategist || {};
  const whatIfs = Array.isArray(strat.what_if_findings) ? strat.what_if_findings : [];
  el.aiStrategistBody.innerHTML = `
    <p><span class="text-slate-400">Recommended:</span> <strong class="text-slate-100">${escapeHtml(strat.recommended_process || "—")}</strong></p>
    <p><span class="text-slate-400">Setup Plan:</span> ${escapeHtml(strat.setup_plan || "—")}</p>
    <p><span class="text-slate-400">Orientation:</span> ${escapeHtml(strat.orientation_advice || "—")}</p>
    ${
      whatIfs.length > 0
        ? `<ul class="list-disc pl-4 space-y-1 text-sky-200/90">${whatIfs
            .map((item) => `<li>${escapeHtml(item)}</li>`)
            .join("")}</ul>`
        : ""
    }
  `;

  // Agent 2: CAD Redesign Engineer (Feature-Tree Fix Cards + Conditional Verified Patch)
  const eng = data.redesign_engineer || {};
  const fixes = Array.isArray(eng.feature_tree_fixes) ? eng.feature_tree_fixes : [];
  if (fixes.length > 0) {
    el.aiEngineerBody.innerHTML = fixes
      .map(
        (step) => `
        <div class="rounded-md bg-surface-950/90 border border-violet-500/25 p-2.5 space-y-1">
          <div class="flex items-center justify-between gap-2">
            <span class="inline-flex px-1.5 py-0.5 rounded bg-violet-500/20 border border-violet-400/40 text-[9.5px] font-mono uppercase font-semibold text-violet-200">${escapeHtml(step.operation || "Edit")}</span>
            <span class="text-[10px] font-mono font-semibold text-sky-300 truncate">${escapeHtml(step.parameters || "")}</span>
          </div>
          <p class="text-[11px] font-medium text-slate-200">${escapeHtml(step.target_feature || "")}</p>
          <p class="text-[10.5px] text-slate-400 leading-snug">${escapeHtml(step.rationale || "")}</p>
        </div>
      `
      )
      .join("");
  } else {
    el.aiEngineerBody.innerHTML =
      '<p class="text-slate-500">No feature-tree edits returned.</p>';
  }

  // Conditional Verified Auto-Patch Banner (NEVER shown if verified_patch is null)
  const vp = data.verified_patch || null;
  state.lastVerifiedPatch = vp;
  if (vp && el.verifiedPatchCard) {
    const defDelta = Number(vp.patched_defects) - Number(vp.baseline_defects);
    const defLabel = defDelta === 0 ? "defects unchanged" : `${vp.baseline_defects} → ${vp.patched_defects} defects`;
    el.verifiedPatchScorePill.textContent = `Score ${vp.baseline_score} → ${vp.patched_score}`;
    el.verifiedPatchSummary.textContent = `${vp.summary || "Auto-patch verified."} (${defLabel})`;
    el.aiCadQueryCode.textContent = vp.cadquery_code || JSON.stringify(vp.patch_ops || [], null, 2);
    el.verifiedPatchCard.classList.remove("hidden");
  } else if (el.verifiedPatchCard) {
    el.verifiedPatchCard.classList.add("hidden");
    el.aiCadQueryCode.textContent = "";
  }

  // Agent 3: Cost & Tradeoff Critic
  const crit = data.cost_critic || {};
  const checklist = Array.isArray(crit.priority_checklist) ? crit.priority_checklist : [];
  el.aiCriticBody.innerHTML = `
    <p class="text-slate-100 font-medium">${escapeHtml(crit.executive_verdict || "—")}</p>
    <div class="rounded bg-amber-500/10 border border-amber-500/30 p-2 text-amber-200">
      <span class="font-semibold">Cost Risk:</span> ${escapeHtml(crit.cost_driver_warning || "—")}
    </div>
    <p><span class="text-slate-400">Tradeoff:</span> ${escapeHtml(crit.tradeoff_comparison || "—")}</p>
    ${
      checklist.length > 0
        ? `<div class="pt-1 border-t border-slate-800/80"><p class="text-[10px] uppercase tracking-wider text-slate-400 mb-1">Priority Checklist</p><ol class="list-decimal pl-4 space-y-1">${checklist
            .map((item) => `<li>${escapeHtml(item)}</li>`)
            .join("")}</ol></div>`
        : ""
    }
  `;
}

async function runAiReview() {
  if (!state.currentMeshId || !state.selectedProfileId || state.isUploading || state.isAnalyzing) {
    return;
  }

  switchRightTab("ai");
  el.aiReviewError.classList.add("hidden");
  el.aiReviewEmpty.classList.add("hidden");
  el.aiReviewResults.classList.add("hidden");
  el.runAiReviewBtn.disabled = true;
  el.aiReviewSpinner.classList.remove("hidden");
  el.runAiReviewBtnLabel.textContent = "Running 3-Agent Review…";

  try {
    const res = await fetch("/api/ai-review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mesh_id: state.currentMeshId,
        process_id: state.selectedProfileId,
        overrides: buildOverridesPayload(),
        mode: state.inferenceMode,
        user_notes: el.aiUserNotesInput?.value?.trim() || null,
      }),
    });

    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        detail = errBody.detail || JSON.stringify(errBody);
      } catch {
        detail = (await res.text()) || detail;
      }
      throw new Error(detail);
    }

    const data = await res.json();
    renderAiReview(data);
    el.aiReviewResults.classList.remove("hidden");
  } catch (err) {
    el.aiReviewError.textContent = err.message || "AI Review failed.";
    el.aiReviewError.classList.remove("hidden");
  } finally {
    el.aiReviewSpinner.classList.add("hidden");
    el.runAiReviewBtnLabel.textContent = "Run 3-Agent AI Review";
    el.runAiReviewBtn.disabled = !state.currentMeshId || state.isUploading || state.isAnalyzing;
  }
}

// ---------------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------------
initThree();
bindEvents();
if (el.tabMetricsBtn) el.tabMetricsBtn.addEventListener("click", () => switchRightTab("metrics"));
if (el.tabAiReviewBtn) el.tabAiReviewBtn.addEventListener("click", () => switchRightTab("ai"));
if (el.runAiReviewBtn) el.runAiReviewBtn.addEventListener("click", () => runAiReview());
if (el.previewPatchedBtn) {
  el.previewPatchedBtn.addEventListener("click", () => {
    const vp = state.lastVerifiedPatch;
    if (!vp?.patched_mesh_id) return;
    if (!state.originalMeshId) {
      state.originalMeshId = state.currentMeshId;
    }
    state.currentMeshId = vp.patched_mesh_id;
    if (el.switchBackOriginalBtn) {
      el.switchBackOriginalBtn.classList.remove("hidden");
    }
    runAnalysis();
  });
}
if (el.switchBackOriginalBtn) {
  el.switchBackOriginalBtn.addEventListener("click", () => {
    if (!state.originalMeshId) return;
    state.currentMeshId = state.originalMeshId;
    state.originalMeshId = null;
    el.switchBackOriginalBtn.classList.add("hidden");
    runAnalysis();
  });
}
if (el.downloadPatchedStepBtn) {
  el.downloadPatchedStepBtn.addEventListener("click", () => {
    const vp = state.lastVerifiedPatch;
    if (!vp?.patched_mesh_id) return;
    window.location.href = `/api/download-step/${encodeURIComponent(vp.patched_mesh_id)}`;
  });
}
if (el.copyCadQueryBtn) {
  el.copyCadQueryBtn.addEventListener("click", async () => {
    const code = el.aiCadQueryCode?.textContent || "";
    try {
      await navigator.clipboard.writeText(code);
      const prev = el.copyCadQueryBtn.textContent;
      el.copyCadQueryBtn.textContent = "Copied!";
      setTimeout(() => {
        el.copyCadQueryBtn.textContent = prev;
      }, 1500);
    } catch {
      el.copyCadQueryBtn.textContent = "Copy failed";
    }
  });
}
loadProfiles();
loadSampleList();
