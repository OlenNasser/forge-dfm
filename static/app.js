import * as THREE from "three";
import { CadControls } from "/cad-controls.js?v=17";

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
  isReviewing: false,
  shootoutRun: 0,
  analyzedSettings: null, // settings the shown results were computed with
  loadedPrompt: "",
  costQuantity: 100,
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

  dropHint: document.getElementById("dropHint"),
  threeContainer: document.getElementById("threeContainer"),
  wireframeBtn: document.getElementById("wireframeBtn"),
  gridBtn: document.getElementById("gridBtn"),
  partingLineBtn: document.getElementById("partingLineBtn"),
  partingLineLegend: document.getElementById("partingLineLegend"),
  themeBtn: document.getElementById("themeBtn"),
  themeIconSun: document.getElementById("themeIconSun"),
  themeIconMoon: document.getElementById("themeIconMoon"),
  viewLegend: document.getElementById("viewLegend"),
  controlsHint: document.getElementById("controlsHint"),
  resetViewBtn: document.getElementById("resetViewBtn"),
  emptyViewportOverlay: document.getElementById("emptyViewportOverlay"),
  errorBanner: document.getElementById("errorBanner"),
  errorTitle: document.getElementById("errorTitle"),
  errorMessage: document.getElementById("errorMessage"),
  dismissErrorBtn: document.getElementById("dismissErrorBtn"),
  statusBarDot: document.getElementById("statusBarDot"),
  statusBarText: document.getElementById("statusBarText"),

  readyStatusPrompt: document.getElementById("readyStatusPrompt"),
  readyStatusText: document.getElementById("readyStatusText"),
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
  costCard: document.getElementById("costCard"),
  costQuantityGroup: document.getElementById("costQuantityGroup"),
  costBody: document.getElementById("costBody"),
  reportBtn: document.getElementById("reportBtn"),
  shootoutCostHeader: document.getElementById("shootoutCostHeader"),
  verifiedPatchCost: document.getElementById("verifiedPatchCost"),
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
  localModelNotice: document.getElementById("localModelNotice"),
  useCloudBtn: document.getElementById("useCloudBtn"),
  recheckLocalBtn: document.getElementById("recheckLocalBtn"),
  aiProgress: document.getElementById("aiProgress"),
  aiFixAttempts: document.getElementById("aiFixAttempts"),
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
let axesHelper = null;
let cornerTriad = null; // { scene, camera }, light theme only
let viewerReady = false;
let headlampLight = null;
let currentMeshGroup = null;
let currentMeshObject = null;
let currentCreaseLines = null;
let pullArrowsGroup = null;
let focusMarker = null;
let defaultCameraPos = new THREE.Vector3(140, -140, 110);
let defaultTarget = new THREE.Vector3(0, 0, 20);
let cameraAnim = null;

const isLightTheme = () => document.documentElement.classList.contains("light");

const CREASE_STYLES = {
  light: { color: 0x16191c, opacity: 0.8 },
  dark: { color: 0x1e293b, opacity: 0.28 },
};
const creaseStyle = () => CREASE_STYLES[isLightTheme() ? "light" : "dark"];

function makeBackground() {
  if (!isLightTheme()) return new THREE.Color("#080c14");
  const canvas = document.createElement("canvas");
  canvas.width = 2;
  canvas.height = 256;
  const ctx = canvas.getContext("2d");
  const fade = ctx.createLinearGradient(0, 0, 0, 256);
  fade.addColorStop(0, "#b9c8d8");
  fade.addColorStop(0.55, "#e6ecf2");
  fade.addColorStop(1, "#ffffff");
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, 2, 256);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

/** Build plate grid in the XY plane (Z = 0), dimmed slightly and auto-hidden from underneath. */
function makeGrid() {
  const [center, lines] = isLightTheme() ? [0x7f8c99, 0xa9b4bf] : [0x334155, 0x1e293b];
  const grid = new THREE.GridHelper(300, 30, center, lines);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = -0.05;
  grid.material.transparent = true;
  grid.material.opacity = 0.42;
  return grid;
}

/** X, Y and Z arrows for the corner of the view; they turn with the part. */
function makeCornerTriad() {
  const triad = new THREE.Scene();
  const axes = [
    ["X", 0xd32020, [1, 0, 0]],
    ["Y", 0x1d9a35, [0, 1, 0]],
    ["Z", 0x1f4fd0, [0, 0, 1]],
  ];
  for (const [name, color, direction] of axes) {
    const along = new THREE.Vector3(...direction);
    const material = new THREE.MeshBasicMaterial({ color, toneMapped: false });
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.75, 10), material);
    const head = new THREE.Mesh(new THREE.ConeGeometry(0.1, 0.28, 14), material);
    shaft.position.copy(along).multiplyScalar(0.375);
    head.position.copy(along).multiplyScalar(0.86);
    for (const part of [shaft, head]) part.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), along);

    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 64;
    const ctx = canvas.getContext("2d");
    ctx.font = "bold 46px 'Segoe UI', sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = `#${color.toString(16).padStart(6, "0")}`;
    ctx.fillText(name, 32, 34);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const label = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, toneMapped: false }));
    label.scale.setScalar(0.42);
    label.position.copy(along).multiplyScalar(1.22);
    triad.add(shaft, head, label);
  }
  return { scene: triad, camera: new THREE.OrthographicCamera(-1.5, 1.5, 1.5, -1.5, 0.1, 10) };
}

function drawCornerTriad() {
  cornerTriad ??= makeCornerTriad();
  cornerTriad.camera.quaternion.copy(camera.quaternion);
  cornerTriad.camera.position.set(0, 0, 5).applyQuaternion(camera.quaternion);
  // Above the colour legend in the lower left, which wraps onto two rows in a narrow window
  const box = [8, el.viewLegend.offsetHeight + 16, 92, 92];
  renderer.autoClear = false;
  renderer.setScissorTest(true);
  renderer.setScissor(...box);
  renderer.setViewport(...box);
  renderer.clearDepth();
  renderer.render(cornerTriad.scene, cornerTriad.camera);
  renderer.setScissorTest(false);
  renderer.setViewport(0, 0, el.threeContainer.clientWidth, el.threeContainer.clientHeight);
  renderer.autoClear = true;
}

function syncThemeButton() {
  const light = isLightTheme();
  el.themeIconSun.classList.toggle("hidden", light);
  el.themeIconMoon.classList.toggle("hidden", !light);
  el.themeBtn.title = light ? "Switch to dark mode" : "Switch to light mode";
  el.themeBtn.setAttribute("aria-label", el.themeBtn.title);
}

function toggleTheme() {
  const light = !isLightTheme();
  const root = document.documentElement;
  // Switch at once rather than fading every button
  root.classList.add("switching-theme");
  root.classList.toggle("light", light);
  root.classList.toggle("dark", !light);
  void root.offsetHeight;
  root.classList.remove("switching-theme");
  try {
    localStorage.setItem("forgedfm-theme", light ? "light" : "dark");
  } catch {
    // Storage can be blocked: the choice then lasts until the page is closed
  }
  syncThemeButton();
  if (!viewerReady) return;

  scene.background.dispose?.();
  scene.background = makeBackground();
  const oldGrid = gridHelper;
  gridHelper = makeGrid();
  gridHelper.scale.copy(oldGrid.scale);
  gridHelper.position.copy(oldGrid.position);
  scene.remove(oldGrid);
  oldGrid.dispose();
  scene.add(gridHelper);
  axesHelper.visible = !light;
  if (currentCreaseLines) {
    currentCreaseLines.material.color.set(creaseStyle().color);
    currentCreaseLines.material.opacity = creaseStyle().opacity;
  }
}

/** The point on the part under the pointer, if any. */
function pickPoint(clientX, clientY) {
  if (!currentMeshObject) return null;
  const box = renderer.domElement.getBoundingClientRect();
  const pointer = new THREE.Vector2(
    ((clientX - box.left) / box.width) * 2 - 1,
    1 - ((clientY - box.top) / box.height) * 2
  );
  const ray = new THREE.Raycaster();
  ray.setFromCamera(pointer, camera);
  return ray.intersectObject(currentMeshObject)[0]?.point || null;
}

/** Fit the whole part from the current viewing direction. */
function zoomToFit() {
  if (!currentMeshObject) return;
  fitSceneToMesh(currentMeshObject.geometry);
  const distance = defaultCameraPos.distanceTo(defaultTarget);
  const back = new THREE.Vector3(0, 0, 1).applyQuaternion(camera.quaternion);
  animateCameraTo(defaultTarget, defaultTarget.clone().addScaledVector(back, distance), 300);
}

let controlsHintTimer = 0;
function showControlsHint() {
  el.controlsHint.classList.remove("hidden");
  clearTimeout(controlsHintTimer);
  controlsHintTimer = setTimeout(() => el.controlsHint.classList.add("hidden"), 5000);
}

/** View shortcuts from SolidWorks: arrows, Shift or Ctrl + arrows, F, Z and Shift + Z. */
function handleViewKey(e) {
  if (!viewerReady || e.altKey || e.metaKey) return;
  if (e.target.closest?.("input, select, textarea")) return;
  if (!el.shootoutModal.classList.contains("hidden")) return;

  const arrows = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  const direction = arrows[e.key];
  const key = e.key.toLowerCase();
  if (direction) {
    cameraAnim = null;
    const [x, y] = direction;
    if (e.ctrlKey) {
      controls.pan(x * 40, y * 40);
    } else {
      const step = THREE.MathUtils.degToRad(e.shiftKey ? 90 : 15);
      controls.rotate(x * step, y * step);
    }
  } else if (key === "f" && !e.ctrlKey) {
    zoomToFit();
  } else if (key === "z" && !e.ctrlKey) {
    cameraAnim = null;
    controls.zoom(e.shiftKey ? 1 / 1.25 : 1.25);
  } else {
    return;
  }
  e.preventDefault();
}

function initThree() {
  scene = new THREE.Scene();
  scene.background = makeBackground();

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

  camera.lookAt(defaultTarget);
  controls = new CadControls(camera, renderer.domElement, {
    // Cancel any smooth camera flight if the user takes over
    onStart: () => {
      cameraAnim = null;
      el.controlsHint.classList.add("hidden");
    },
    onFit: zoomToFit,
    onLeftDrag: showControlsHint,
    pick: pickPoint,
  });
  controls.target.copy(defaultTarget);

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

  gridHelper = makeGrid();
  scene.add(gridHelper);

  // Subtle XYZ axes triad, moved beside the part once one is loaded
  axesHelper = new THREE.AxesHelper(28);
  axesHelper.position.z = 0.05;
  axesHelper.visible = !isLightTheme();
  scene.add(axesHelper);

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
  viewerReady = true;

  animate();
}

function animate() {
  requestAnimationFrame(animate);

  if (cameraAnim) {
    const now = performance.now();
    const t = Math.min(1, (now - cameraAnim.startTime) / cameraAnim.duration);
    const ease = 1 - Math.pow(1 - t, 3); // cubic ease-out

    controls.target.lerpVectors(cameraAnim.startTarget, cameraAnim.endTarget, ease);
    // Turning and moving separately keeps the view steady even when it starts upside down
    camera.quaternion.slerpQuaternions(cameraAnim.startTurn, cameraAnim.endTurn, ease);
    const distance = THREE.MathUtils.lerp(cameraAnim.startDistance, cameraAnim.endDistance, ease);
    camera.position.set(0, 0, distance).applyQuaternion(camera.quaternion).add(controls.target);
    if (t >= 1) {
      cameraAnim = null;
    }
  }

  if (headlampLight) {
    headlampLight.position.copy(camera.position);
  }
  if (gridHelper) {
    gridHelper.visible = state.showGrid && camera.position.z > -0.5;
  }

  renderer.render(scene, camera);
  if (isLightTheme()) drawCornerTriad();
}

/** Fly to a view. `upright` also turns Z up again; otherwise the current rotation is kept. */
function animateCameraTo(targetVec, desiredPos, duration = 450, upright = false) {
  const endTurn = camera.quaternion.clone();
  if (upright) {
    const look = new THREE.Matrix4().lookAt(desiredPos, targetVec, new THREE.Vector3(0, 0, 1));
    endTurn.setFromRotationMatrix(look);
  }
  controls.pivot = null;
  cameraAnim = {
    startTime: performance.now(),
    duration,
    startTarget: controls.target.clone(),
    endTarget: targetVec.clone(),
    startTurn: camera.quaternion.clone(),
    endTurn,
    startDistance: camera.position.distanceTo(controls.target),
    endDistance: desiredPos.distanceTo(targetVec),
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
  syncPullArrowLegend();
}

function syncPullArrowLegend() {
  el.partingLineLegend.classList.toggle("hidden", !pullArrowsGroup || !state.showPartingLine);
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
  if (!viewerReady || !Array.isArray(pullArrows) || pullArrows.length === 0) return;

  const bbox = currentMeshObject?.geometry?.boundingBox;
  const size = new THREE.Vector3();
  if (bbox) {
    bbox.getSize(size);
  } else {
    size.set(100, 100, 100);
  }
  const diag = Math.max(size.length(), 0.5);

  const mainLen = diag * 0.22;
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

  syncPullArrowLegend();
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
  const verts = b64ToTypedArray(meshData?.vertices_b64, Float32Array);
  const faces = b64ToTypedArray(meshData?.faces_b64, Uint32Array);
  const faceCount = Number(meshData?.face_count || Math.floor(faces.length / 3));
  if (verts.length === 0 || faceCount === 0) {
    throw new Error("Server returned an empty mesh payload.");
  }
  state.selectedDefectId = null;
  if (!viewerReady) return;

  const previousSphere = currentMeshObject?.geometry.boundingSphere?.clone() || null;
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
      ...creaseStyle(),
      transparent: true,
    });
    currentCreaseLines = new THREE.LineSegments(edgesGeo, edgesMat);
    currentMeshGroup.add(currentCreaseLines);
  }

  scene.add(currentMeshGroup);

  el.emptyViewportOverlay.classList.add("hidden");
  fitSceneToMesh(geometry);

  // Re-analyzing the same part in the same position keeps the user's view
  const sphere = geometry.boundingSphere;
  const tolerance = sphere.radius * 0.001;
  const unchanged =
    previousSphere &&
    previousSphere.center.distanceTo(sphere.center) < tolerance &&
    Math.abs(previousSphere.radius - sphere.radius) < tolerance;
  if (!unchanged) animateCameraTo(defaultTarget, defaultCameraPos, 500, true);
}

/** Size the grid, axes, marker and default camera to the part, whether 2 mm or 5 m across. */
function fitSceneToMesh(geometry) {
  const sphere = geometry.boundingSphere;
  if (!sphere) return;

  const center = sphere.center.clone();
  const radius = Math.max(sphere.radius, 0.5);
  // Use the narrower of the two viewing angles, so the part also fits a tall, narrow window
  const halfV = THREE.MathUtils.degToRad(camera.fov) / 2;
  const halfH = Math.atan(Math.tan(halfV) * camera.aspect);
  const distance = (radius / Math.sin(Math.min(halfV, halfH))) * 1.15;

  const viewDir = new THREE.Vector3(0.75, -0.85, 0.65).normalize();
  defaultTarget.copy(center);
  defaultCameraPos.copy(center).addScaledVector(viewDir, distance);

  camera.near = distance / 1000;
  camera.far = distance * 100;
  camera.updateProjectionMatrix();

  focusMarker.scale.setScalar(radius * 0.02);

  // Grid is 300 mm at scale 1; pick the smallest round size that comfortably holds the part
  const box = geometry.boundingBox;
  const widest = Math.max(box.max.x - box.min.x, box.max.y - box.min.y);
  const gridScales = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50];
  const gridScale = gridScales.find((k) => 300 * k >= widest * 2) ?? 100;
  gridHelper.scale.setScalar(gridScale);
  gridHelper.position.z = -0.001 * radius;

  // Beside the part's corner rather than inside it
  axesHelper.scale.setScalar((radius * 0.35) / 28);
  axesHelper.position.set(box.min.x - radius * 0.15, box.min.y - radius * 0.15, 0);
}

// ---------------------------------------------------------------------------
// Error Toast Helpers
// ---------------------------------------------------------------------------
function showError(message, title = "Something went wrong") {
  el.errorTitle.textContent = title;
  el.errorMessage.textContent = message;
  el.errorBanner.classList.remove("hidden");
}

function hideError() {
  el.errorBanner.classList.add("hidden");
}

// ---------------------------------------------------------------------------
// Shared Helpers
// ---------------------------------------------------------------------------
function escapeHtml(raw) {
  return String(raw ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/** Readable message from a failed response, whether JSON, validation errors or plain text. */
async function readErrorDetail(res) {
  const text = await res.text().catch(() => "");
  try {
    const detail = JSON.parse(text).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail.map((d) => `${(d.loc || []).slice(1).join(" ")}: ${d.msg}`).join("; ");
    }
  } catch {
    // Not JSON: fall through to the raw text
  }
  return text && text.length < 300 && !text.trimStart().startsWith("<")
    ? text
    : `The server returned an error (HTTP ${res.status}).`;
}

function friendlyError(err, fallback) {
  // fetch() reports an unreachable server only as a bare TypeError
  if (err instanceof TypeError && /fetch|network|load failed/i.test(err.message)) {
    return "Could not reach the ForgeDFM server. Check that it is running, then try again.";
  }
  return err?.message || fallback;
}

function formatDuration(ms) {
  const value = Math.max(0, Number(ms) || 0);
  return value < 1000 ? `${Math.round(value)} ms` : `${(value / 1000).toFixed(1)} s`;
}

function formatVolume(cm3) {
  if (cm3 === undefined || cm3 === null) return "—";
  const value = Number(cm3);
  if (value >= 10) return `${value.toFixed(1)} cm³`;
  if (value >= 0.1) return `${value.toFixed(2)} cm³`;
  return `${(value * 1000).toFixed(1)} mm³`;
}

function formatMoney(dollars) {
  const digits = dollars < 100 ? 2 : 0;
  return dollars.toLocaleString("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

/** Cost of one part when `quantity` are made, counting one-off costs across the batch. */
function costPerPart(lines, quantity) {
  return lines.reduce((sum, line) => sum + line.per_part + line.one_off / quantity, 0);
}

function formatSetting(value, unit) {
  if (unit === "ratio") return `${value} : 1`;
  if (Number(value) === 1 && /s$/.test(unit || "")) return `${value} ${unit.slice(0, -1)}`;
  return `${value} ${unit || ""}`.trim();
}

async function uploadFile(file) {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch("/api/upload", { method: "POST", body: formData });
  if (!res.ok) throw new Error(await readErrorDetail(res));
  return res.json();
}

/**
 * POST a request about the current part. The server keeps only recent parts in memory and forgets
 * them on restart, so if it no longer has this one, send the file again and retry once.
 */
async function postForCurrentPart(url, body, read = (res) => res.json()) {
  const send = () =>
    fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mesh_id: state.currentMeshId, ...body }),
    });

  const requestedId = state.currentMeshId;
  const res = await send();
  if (res.ok) return read(res);

  const detail = await readErrorDetail(res);
  const forgotten = res.status === 404 && detail.startsWith("Cached mesh not found");
  if (!forgotten || state.currentMeshId !== requestedId) throw new Error(detail);
  if (state.originalMeshId || !state.currentFile) {
    throw new Error("The server no longer has this patched part. Switch back to the original and run the AI review again.");
  }
  const data = await uploadFile(state.currentFile);
  if (state.currentMeshId !== requestedId) throw new Error("Another part was opened.");
  state.currentMeshId = data.mesh_id;
  const retry = await send();
  if (!retry.ok) throw new Error(await readErrorDetail(retry));
  return read(retry);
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
    showError(friendlyError(err, "Unexpected error."), "Could not load the process list");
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
  renderEnvelope();
  syncStaleNotice();
}

function renderEnvelope() {
  const envelope = state.profilesById.get(state.selectedProfileId)?.envelope_mm;
  if (!Array.isArray(envelope) || envelope.length !== 3) {
    el.processEnvelopeInfo.textContent = "Envelope: —";
    return;
  }
  const plate = state.sliderValues.build_plate_xy_mm;
  const dims = plate ? [plate, plate, envelope[2]] : envelope;
  el.processEnvelopeInfo.textContent = `Envelope: ${dims.join(" × ")} mm`;
}

/** Settings that decide the analysis result, as one comparable string. */
function currentSettingsKey() {
  return JSON.stringify([state.selectedProfileId, buildOverridesPayload()]);
}

/** Tell the user when the results on screen no longer match the chosen settings. */
function syncStaleNotice() {
  if (!state.currentMeshId) return;
  if (!state.currentReport) {
    el.readyStatusText.textContent = state.loadedPrompt;
    el.readyStatusPrompt.classList.remove("hidden");
    return;
  }
  el.readyStatusText.textContent =
    "Settings changed — these results are from the previous settings. Click Analyze Part to update.";
  el.readyStatusPrompt.classList.toggle("hidden", state.analyzedSettings === currentSettingsKey());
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
    readout.className = "shrink-0 whitespace-nowrap font-mono text-[11px] text-sky-400";
    readout.textContent = formatSetting(val, slider.unit);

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
      readout.textContent = formatSetting(parsed, slider.unit);
      renderEnvelope();
      syncStaleNotice();
    });

    const boundsRow = document.createElement("div");
    boundsRow.className = "flex justify-between text-[10px] font-mono text-slate-500";
    boundsRow.innerHTML = `<span>${formatSetting(slider.min, slider.unit)}</span><span>${formatSetting(slider.max, slider.unit)}</span>`;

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
    showError(friendlyError(err, "Unexpected error."), "Could not load the sample list");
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
  el.uploadBtn.disabled = isBusy;
  el.sampleSelect.disabled = isBusy;
  el.runAiReviewBtn.disabled = isBusy || state.isReviewing || !state.currentMeshId;
  el.previewPatchedBtn.disabled = isBusy;
  el.switchBackOriginalBtn.disabled = isBusy;
  el.analyzeSpinner.classList.toggle("hidden", !isBusy);
  el.analyzeBtnLabel.textContent = isBusy ? labelText : "Analyze Part";
}

function showActiveFileName() {
  const name = `${state.originalMeshId ? "Patched: " : ""}${state.currentFile?.name || "No file loaded"}`;
  el.activeFileName.textContent = name;
  el.activeFileName.title = name;
}

function setCurrentFile(file) {
  state.currentFile = file;
  showActiveFileName();
  el.activeFileDot.classList.remove("bg-slate-600");
  el.activeFileDot.classList.add("bg-emerald-400");
}

function resetScorecardForLoadedPart(uploadData) {
  state.currentReport = null;
  state.selectedDefectId = null;
  state.analyzedSettings = null;
  state.loadedPrompt = "Part loaded — select process & orientation, then click Analyze Part.";
  syncStaleNotice();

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
  el.metricVolume.textContent = formatVolume(uploadData.volume_cm3);
  el.metricTriangles.textContent =
    uploadData.triangle_count !== undefined
      ? Number(uploadData.triangle_count).toLocaleString()
      : "—";

  el.costCard.classList.add("hidden");
  el.reportBtn.classList.add("hidden");
  el.assessmentTitle.textContent = "Process Assessment";
  el.assessmentBadge.textContent = "—";
  el.assessmentBadge.className =
    "shrink-0 whitespace-nowrap text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700";
  el.assessmentSubtitle.textContent = "Select process & orientation, then click Analyze Part";
  el.assessmentBody.innerHTML = "";

  el.defectCountBadge.textContent = "0 issues";
  el.defectsList.innerHTML = `
    <div class="rounded-lg border border-dashed border-slate-800 p-4 text-center text-xs text-slate-400">
      Part loaded — select process &amp; orientation, then click <strong class="text-slate-200">Analyze Part</strong>.
    </div>
  `;
}

/** Open a CAD file. If it fails, the part already on screen stays loaded. Returns success. */
async function uploadCadFile(file) {
  if (!file) return false;
  if (state.isUploading || state.isAnalyzing) {
    showError("Please wait for the current step to finish, then open the file again.", "Still working");
    return false;
  }
  hideError();
  state.isUploading = true;
  setBusyUI(true, "Loading 3D geometry…");
  setStatusBar(`Loading ${file.name}…`, "busy");

  const t0 = performance.now();
  try {
    const data = await uploadFile(file);
    renderAnalyzedMesh(data.mesh, []);
    state.currentMeshId = data.mesh_id;
    state.originalMeshId = null;
    el.switchBackOriginalBtn.classList.add("hidden");
    setCurrentFile(file);
    clearAiReview();
    resetScorecardForLoadedPart(data);
    const tris = Number(data.triangle_count).toLocaleString();
    setStatusBar(`Loaded (${tris} tris) in ${formatDuration(performance.now() - t0)}`, "ready");
    return true;
  } catch (err) {
    setStatusBar("Could not open file", "error");
    showError(friendlyError(err, "Failed to load CAD geometry."), `Could not open ${file.name}`);
    return false;
  } finally {
    state.isUploading = false;
    setBusyUI(false);
  }
}

async function fetchAndLoadSample(filename) {
  if (!filename || state.isUploading || state.isAnalyzing) return;
  hideError();
  state.isUploading = true;
  setBusyUI(true, "Loading 3D geometry…");
  setStatusBar(`Fetching ${filename}…`, "busy");

  let file;
  try {
    const res = await fetch(`/api/samples/${encodeURIComponent(filename)}`);
    if (!res.ok) throw new Error(await readErrorDetail(res));
    file = new File([await res.blob()], filename);
  } catch (err) {
    setBusyUI(false);
    setStatusBar("Sample load failed", "error");
    showError(friendlyError(err, "Download failed."), `Could not open ${filename}`);
    el.sampleSelect.value = "";
    return;
  } finally {
    state.isUploading = false;
  }

  if (!(await uploadCadFile(file))) {
    el.sampleSelect.value = "";
    return;
  }
  const sample = state.samplesByFilename?.get(filename);
  if (sample?.recommended_process) selectProfile(sample.recommended_process);
  if (sample?.description) {
    state.loadedPrompt = sample.description;
    syncStaleNotice();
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

/** Analyze the current part with the chosen settings. Returns success. */
async function runAnalysis() {
  if (state.isAnalyzing || state.isUploading) return false;
  if (!state.currentMeshId) {
    showError("Open a .STL or .STEP file, or pick a sample part first.", "No part loaded");
    return false;
  }
  if (!state.selectedProfileId) {
    showError("Please select a manufacturing process.", "No process selected");
    return false;
  }

  hideError();
  state.isAnalyzing = true;
  setBusyUI(true, "Analyzing geometry…");
  setStatusBar("Running DFM checks…", "busy");

  // Taken now: the sliders can still be moved while the analysis runs
  const settingsKey = currentSettingsKey();
  const t0 = performance.now();
  try {
    const data = await postForCurrentPart("/api/analyze", {
      process_id: state.selectedProfileId,
      overrides: buildOverridesPayload(),
    });
    renderAnalyzedMesh(data.mesh, data.report?.defects || []);
    state.currentReport = data.report;
    state.analyzedSettings = settingsKey;
    renderPullArrows(data.report?.formative_assessment?.pull_arrows);
    renderScorecard(data.report);
    syncStaleNotice();
    setStatusBar(
      `Analyzed in ${formatDuration(data.report?.elapsed_ms ?? performance.now() - t0)}`,
      "ready"
    );
    return true;
  } catch (err) {
    setStatusBar("Analysis failed", "error");
    showError(friendlyError(err, "Unexpected error during DFM analysis."), "Analysis failed");
    return false;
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
    (report.verdict === "PASS"
      ? "border-emerald-500 text-emerald-400"
      : report.verdict === "PASS_WITH_CHANGES"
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
  el.metricVolume.textContent = formatVolume(report.volume_cm3);
  el.metricTriangles.textContent =
    report.triangle_count !== undefined ? Number(report.triangle_count).toLocaleString() : "—";

  renderProcessAssessment(report);
  renderCost(report.cost_estimate);
  el.reportBtn.classList.remove("hidden");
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
    const unreachable = cnc.min_axes_required === "Not CNC machinable";
    el.assessmentSubtitle.textContent = unreachable
      ? "Not machinable as drawn — some faces cannot be reached"
      : cnc.min_axes_required || "Unknown";
    const flips = Number(cnc.flips_required ?? 0);
    el.assessmentBadge.textContent = unreachable ? "—" : flips === 1 ? "1 flip" : `${flips} flips`;
    el.assessmentBadge.className =
      "shrink-0 whitespace-nowrap text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700";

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
      "shrink-0 whitespace-nowrap text-[10px] font-mono px-2 py-0.5 rounded border " +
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
      "shrink-0 whitespace-nowrap text-[10px] font-mono px-2 py-0.5 rounded border " +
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
      "shrink-0 whitespace-nowrap text-[10px] font-mono px-2 py-0.5 rounded border " +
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
            <span class="text-slate-400">Closed Chambers</span>
            <span class="font-mono font-semibold text-slate-200">${Number(ext.closed_chambers)}</span>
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

function renderCost(estimate) {
  el.costCard.classList.toggle("hidden", !estimate);
  if (!estimate) return;

  el.costQuantityGroup.querySelectorAll("button").forEach((b) => {
    const active = Number(b.dataset.quantity) === state.costQuantity;
    b.setAttribute("aria-pressed", String(active));
    b.className =
      "px-2 py-0.5 rounded transition-colors " +
      (active ? "bg-slate-800 text-slate-100" : "text-slate-400 hover:text-slate-200");
  });
  if (!estimate.available) {
    el.costBody.innerHTML = `<p class="text-slate-400">${escapeHtml(estimate.reason)}</p>`;
    return;
  }

  const quantity = state.costQuantity;
  const total = costPerPart(estimate.lines, quantity);
  const avoidable = costPerPart(estimate.lines.filter((l) => l.avoidable), quantity);
  el.costBody.innerHTML = `
    <p class="text-base font-mono font-bold text-slate-100">${formatMoney(total)}
      <span class="text-[11px] font-normal text-slate-400">per part${quantity > 1 ? `, making ${quantity.toLocaleString()}` : ""}</span>
    </p>
    ${
      avoidable > 0
        ? `<p class="text-amber-300">About ${formatMoney(avoidable)} of this comes from the issues found.</p>`
        : ""
    }
    <div class="space-y-1 pt-1.5 border-t border-slate-800/80">
      ${estimate.lines
        .map(
          (line) => `
        <div class="flex items-start justify-between gap-3">
          <span class="${line.avoidable ? "text-amber-300" : "text-slate-400"}">${escapeHtml(line.label)}</span>
          <span class="font-mono text-slate-200 shrink-0">${formatMoney(costPerPart([line], quantity))}</span>
        </div>`
        )
        .join("")}
    </div>`;
}

/** Print a one-page report; the browser's print window can save it as a PDF. */
function printReport() {
  const report = state.currentReport;
  if (!report) return;

  let picture = "";
  if (viewerReady) {
    // The canvas is only readable right after it is drawn
    renderer.render(scene, camera);
    picture = `<img src="${renderer.domElement.toDataURL("image/png")}" alt="Part with issues highlighted">`;
  }
  const profile = state.profilesById.get(report.process_id);
  const estimate = report.cost_estimate;
  const quantities = [1, 100, 1000];
  const issues = (report.defects || [])
    .map(
      (d) => `<tr><td>${escapeHtml(d.severity)}</td><td>${escapeHtml(
        d.id === "extrusion_secondary_ops" ? "Secondary Machining" : formatDefectType(d.defect_type)
      )}</td><td>${escapeHtml(d.summary)}</td></tr>`
    )
    .join("");
  const cost = !estimate?.available
    ? `<p>${escapeHtml(estimate?.reason || "Not available.")}</p>`
    : `<table><tr><th></th>${quantities.map((q) => `<th>Making ${q.toLocaleString()}</th>`).join("")}</tr>
       <tr><td>Per part</td>${quantities.map((q) => `<td>${formatMoney(costPerPart(estimate.lines, q))}</td>`).join("")}</tr>
       <tr><td>Of which caused by the issues</td>${quantities
         .map((q) => `<td>${formatMoney(costPerPart(estimate.lines.filter((l) => l.avoidable), q))}</td>`)
         .join("")}</tr></table>
       <p class="note">Rough estimate in US dollars from typical shop rates, for comparing options. Not a quote.</p>`;

  const frame = document.createElement("iframe");
  frame.style.cssText = "position:fixed;width:0;height:0;border:0;visibility:hidden";
  frame.srcdoc = `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
    <title>ForgeDFM report - ${escapeHtml(report.filename)}</title><style>
      @page { margin: 14mm; }
      body { font: 11px/1.45 system-ui, sans-serif; color: #111; }
      h1 { font-size: 18px; margin: 0; } h2 { font-size: 12px; margin: 14px 0 4px; }
      .top { display: flex; justify-content: space-between; align-items: flex-start; }
      .score { font-size: 24px; font-weight: 700; text-align: right; } .score p { font-size: 12px; }
      img { display: block; width: 100%; max-height: 80mm; object-fit: contain; background: #080c14; margin-top: 8px;
            print-color-adjust: exact; -webkit-print-color-adjust: exact; }
      table { width: 100%; border-collapse: collapse; } td, th { text-align: left; vertical-align: top;
        border-bottom: 1px solid #ddd; padding: 3px 6px 3px 0; } p { margin: 3px 0; } .note { color: #555; }
    </style></head><body>
    <div class="top"><div><h1>${escapeHtml(report.filename)}${state.originalMeshId ? " (patched)" : ""}</h1>
      <p>${escapeHtml(profile?.name || report.process_id)}</p>
      <p class="note">ForgeDFM report, ${new Date().toLocaleDateString()}</p></div>
      <div class="score">${Number(report.manufacturability_score)} / 100<p>${escapeHtml(report.verdict.replaceAll("_", " "))}</p></div></div>
    ${picture}
    <h2>Part</h2><p>${report.bounding_box_mm.map((v) => Number(v).toFixed(1)).join(" × ")} mm, ${formatVolume(report.volume_cm3)}.
      Orientation: ${escapeHtml(report.selected_orientation)}</p>
    <h2>Issues found</h2>${issues ? `<table><tr><th>Severity</th><th>Issue</th><th>Details</th></tr>${issues}</table>` : "<p>None.</p>"}
    <h2>Rough cost</h2>${cost}
    </body></html>`;
  frame.addEventListener("load", () => {
    frame.contentWindow.addEventListener("afterprint", () => setTimeout(() => frame.remove(), 500));
    frame.contentWindow.focus();
    frame.contentWindow.print();
  });
  document.body.appendChild(frame);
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
          <span class="text-xs font-semibold text-slate-100 truncate">${defect.id === "extrusion_secondary_ops" ? "Secondary Machining" : escapeHtml(formatDefectType(defect.defect_type))}</span>
        </div>
        <span class="text-[10px] font-mono uppercase px-1.5 py-0.5 rounded border shrink-0 ${pillClass}">${defect.severity}</span>
      </div>
      <p class="text-[11px] text-slate-300 leading-relaxed">${escapeHtml(defect.summary)}</p>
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
  if (!viewerReady) return;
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

  if (!viewerReady) return;

  // Isolate only this defect's faces on the 3D mesh (dim all others to mid-slate #64748b)
  applyDefectColors([defect], true);

  const c = defect.centroid_mm;
  focusMarker.visible = false;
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
  const focusDistance = Math.max(partRadius * 0.8, Math.min(partRadius * 1.45, offsetDir.length()));
  const newCamPos = target.clone().addScaledVector(offsetDir.normalize(), focusDistance);

  animateCameraTo(target, newCamPos, 480);
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------
function syncFlipButtonState() {
  const isAuto = state.buildAxis === "AUTO";
  el.flipPartBtn.disabled = isAuto;
  el.flipPartBtn.setAttribute("aria-pressed", String(!isAuto && state.flipPart));
  el.flipPartBtn.title = isAuto
    ? "Not used in Auto mode, which already picks the best side up"
    : "Flip part 180° around X axis";
  el.flipPartBtn.className =
    "w-full py-1.5 px-3 rounded-md border text-xs font-medium flex items-center justify-center gap-2 transition-colors " +
    (isAuto
      ? "bg-surface-850 border-slate-800 text-slate-500 opacity-50 cursor-not-allowed"
      : state.flipPart
        ? "bg-sky-500/20 border-sky-500/50 text-sky-300"
        : "bg-surface-850 hover:bg-slate-800 border-slate-700/90 text-slate-300");
}

function setBuildAxis(axis) {
  state.buildAxis = axis;
  el.buildAxisGroup.querySelectorAll(".axis-btn").forEach((b) => {
    const active = b.dataset.axis === axis;
    b.setAttribute("aria-pressed", String(active));
    b.className =
      "axis-btn py-1.5 rounded text-xs font-mono font-semibold transition-colors " +
      (active ? "bg-sky-600 text-white shadow-sm" : "text-slate-400 hover:text-slate-200");
  });
  syncFlipButtonState();
  syncStaleNotice();
}

function bindEvents() {
  // File picker -> upload geometry only (do not auto-analyze)
  el.uploadBtn.addEventListener("click", () => el.cadFileInput.click());
  el.cadFileInput.addEventListener("change", () => {
    const file = el.cadFileInput.files?.[0];
    if (!file) return;
    // Otherwise choosing the same file again, say after re-exporting it, does nothing
    el.cadFileInput.value = "";
    el.sampleSelect.value = "";
    uploadCadFile(file);
  });

  // Files can be dropped anywhere: outside a drop zone the browser would leave the page to open them
  const setDropHint = (on) => el.dropHint.classList.toggle("hidden", !on);
  const hasFiles = (e) => Array.from(e.dataTransfer?.types || []).includes("Files");
  window.addEventListener("dragover", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    setDropHint(true);
  });
  window.addEventListener("dragleave", (e) => {
    if (!e.relatedTarget) setDropHint(false);
  });
  window.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    setDropHint(false);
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
  const setInferenceMode = (mode) => {
    state.inferenceMode = mode;
    checkLocalModel();

    el.inferenceModeToggle.querySelectorAll(".mode-btn").forEach((b) => {
      const active = b.dataset.mode === mode;
      b.setAttribute("aria-pressed", String(active));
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
  };
  el.inferenceModeToggle.addEventListener("click", (e) => {
    const btn = e.target.closest(".mode-btn");
    if (btn) setInferenceMode(btn.dataset.mode);
  });
  el.useCloudBtn.addEventListener("click", () => setInferenceMode("cloud"));
  el.recheckLocalBtn.addEventListener("click", checkLocalModel);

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

  el.aiUserNotesInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") runAiReview();
  });

  // Build axis selector
  el.buildAxisGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".axis-btn");
    if (btn) setBuildAxis(btn.dataset.axis);
  });
  setBuildAxis(state.buildAxis);

  // Flip 180° toggle
  el.flipPartBtn.addEventListener("click", () => {
    if (state.buildAxis === "AUTO") return;
    state.flipPart = !state.flipPart;
    syncFlipButtonState();
    syncStaleNotice();
  });

  // Allow flips checkbox
  el.allowFlipsCheckbox.addEventListener("change", () => {
    state.allowFlips = el.allowFlipsCheckbox.checked;
    syncStaleNotice();
  });

  el.costQuantityGroup.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    state.costQuantity = Number(btn.dataset.quantity);
    renderCost(state.currentReport?.cost_estimate);
  });
  el.reportBtn.addEventListener("click", printReport);

  // Analyze button
  el.analyzeBtn.addEventListener("click", () => runAnalysis());

  // Wireframe toggle
  el.wireframeBtn.addEventListener("click", () => {
    state.wireframe = !state.wireframe;
    el.wireframeBtn.classList.toggle("border-sky-500/60", state.wireframe);
    el.wireframeBtn.classList.toggle("text-sky-300", state.wireframe);
    el.wireframeBtn.classList.toggle("border-slate-700/80", !state.wireframe);
    el.wireframeBtn.classList.toggle("text-slate-300", !state.wireframe);
    el.wireframeBtn.setAttribute("aria-pressed", String(state.wireframe));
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
    syncPullArrowLegend();
  });

  el.themeBtn.addEventListener("click", toggleTheme);
  syncThemeButton();
  window.addEventListener("keydown", handleViewKey);

  // Reset camera view & restore all defect colors
  el.resetViewBtn.addEventListener("click", () => {
    clearDefectSelection();
    if (!viewerReady) return;
    // The window may have been resized since the part was opened
    if (currentMeshObject) fitSceneToMesh(currentMeshObject.geometry);
    animateCameraTo(defaultTarget, defaultCameraPos, 450, true);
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
  el.closeShootoutBtn.focus();
}

function closeShootoutModal() {
  if (!el.shootoutModal) return;
  state.shootoutRun += 1;
  el.shootoutModal.classList.add("hidden");
  el.shootoutBtn.focus();
}

function renderShootoutResults(data) {
  el.shootoutCostHeader.textContent = `Cost Each (of ${state.costQuantity.toLocaleString()})`;
  const results = Array.isArray(data?.results) ? data.results : [];
  el.shootoutMeta.textContent = `${data.filename} • ${results.length} processes ranked in ${formatDuration(data.elapsed_ms)}`;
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
      item.verdict === "PASS"
        ? "text-emerald-400"
        : item.verdict === "PASS_WITH_CHANGES"
        ? "text-amber-400"
        : "text-red-400";
    const catClass =
      categoryStyles[item.category] || "bg-slate-800 text-slate-300 border-slate-700";
    const verClass = verdictStyles[item.verdict] || verdictStyles.FAIL;

    tr.innerHTML = `
      <td class="py-2.5 px-2.5 font-mono text-slate-500">${idx + 1}</td>
      <td class="py-2.5 px-2.5 font-medium text-slate-100">${escapeHtml(item.process_name)}</td>
      <td class="py-2.5 px-2.5">
        <span class="inline-flex px-1.5 py-0.5 rounded border font-mono text-[10px] uppercase ${catClass}">${escapeHtml(item.category)}</span>
      </td>
      <td class="py-2.5 px-2.5 text-right font-mono font-bold ${scoreColor}">${item.score}</td>
      <td class="py-2.5 px-2.5">
        <span class="inline-flex px-2 py-0.5 rounded-full border font-mono text-[10px] font-semibold whitespace-nowrap ${verClass}">${String(item.verdict || "").replaceAll("_", " ")}</span>
      </td>
      <td class="py-2.5 px-2.5 text-right font-mono text-slate-200 whitespace-nowrap" title="${escapeHtml(item.cost_estimate?.reason || "Rough cost per part in US dollars, not a quote")}">${
        item.cost_estimate?.available
          ? formatMoney(costPerPart(item.cost_estimate.lines, state.costQuantity))
          : "—"
      }</td>
      <td class="py-2.5 px-2.5 font-mono text-[11px] text-slate-400 whitespace-nowrap" title="${escapeHtml(item.selected_orientation)}">${escapeHtml(String(item.selected_orientation).replace(/\s*\(Auto.*\)$/, ""))}</td>
      <td class="py-2.5 px-2.5 text-[11px] text-slate-300 min-w-[12rem]">${escapeHtml(item.key_finding)}</td>
      <td class="py-2.5 px-2.5 text-right">
        <button type="button" class="load-shootout-btn px-2.5 py-1 rounded bg-sky-600 hover:bg-sky-500 text-white text-[11px] font-medium whitespace-nowrap transition-colors">
          Load in 3D
        </button>
      </td>
    `;

    tr.querySelector(".load-shootout-btn").addEventListener("click", () => {
      closeShootoutModal();
      // The shootout ranks every process in its best orientation, so use Auto to match its score
      setBuildAxis("AUTO");
      selectProfile(item.process_id);
      runAnalysis();
    });

    el.shootoutTableBody.appendChild(tr);
  });
}

async function runProcessShootout() {
  if (!state.currentMeshId || state.isUploading || state.isAnalyzing) return;

  // Closing the window or starting another run makes this one's answer irrelevant
  const run = ++state.shootoutRun;
  openShootoutModal();
  el.shootoutMeta.textContent = `Comparing all processes for ${state.currentFile?.name || "current part"}…`;
  el.shootoutLoading.classList.remove("hidden");
  el.shootoutError.classList.add("hidden");
  el.shootoutTableWrap.classList.add("hidden");

  try {
    const data = await postForCurrentPart("/api/shootout", {});
    if (run !== state.shootoutRun) return;
    renderShootoutResults(data);
    el.shootoutTableWrap.classList.remove("hidden");
  } catch (err) {
    if (run !== state.shootoutRun) return;
    el.shootoutMeta.textContent = "";
    el.shootoutError.textContent = `Shootout failed: ${friendlyError(err, "Unexpected error.")}`;
    el.shootoutError.classList.remove("hidden");
  } finally {
    if (run === state.shootoutRun) el.shootoutLoading.classList.add("hidden");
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

function renderAiReview(data) {
  const modeUsed = data.mode_used === "local" ? "Air-Gapped Local" : "Cloud";
  const modelName = data.model_name || (data.mode_used === "local" ? "Adaption DFM" : "gemini-3.8-flash");
  el.aiModeResultBadge.textContent = `${modeUsed}: ${modelName}`;
  el.aiModeResultBadge.className =
    "text-[10px] font-mono px-2 py-0.5 rounded border truncate " +
    (data.mode_used === "local"
      ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
      : "bg-sky-500/15 text-sky-300 border-sky-500/40");
  el.aiLatencyBadge.textContent = formatDuration(data.elapsed_ms);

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

  const attempts = Array.isArray(data.fix_attempts) ? data.fix_attempts : [];
  const isStl = /\.stl$/i.test(state.currentFile?.name || "");
  el.aiFixAttempts.classList.toggle("hidden", attempts.length === 0 && !isStl);
  el.aiFixAttempts.innerHTML = isStl
    ? `<p class="rounded-lg border border-amber-500/40 bg-amber-950/40 p-3 text-xs text-amber-200 leading-relaxed"><strong>Automatic repair needs a STEP file.</strong> This part is an STL, which holds only a surface of triangles. Open its STEP version to get a repaired file.</p>`
    : `<p class="text-[10px] uppercase tracking-wider text-slate-400">Automatic fixes tested by the kernel</p>` +
      attempts.map(fixAttemptHtml).join("");

  // Conditional Verified Auto-Patch Banner (NEVER shown if verified_patch is null)
  const vp = data.verified_patch || null;
  state.lastVerifiedPatch = vp;
  if (vp && el.verifiedPatchCard) {
    const defDelta = Number(vp.patched_defects) - Number(vp.baseline_defects);
    const defLabel = defDelta === 0 ? "defects unchanged" : `${vp.baseline_defects} → ${vp.patched_defects} defects`;
    el.verifiedPatchScorePill.textContent = `Score ${vp.baseline_score} → ${vp.patched_score}`;
    el.verifiedPatchSummary.textContent = `${vp.summary || "Auto-patch verified."} (${defLabel})`;
    const costsKnown = vp.baseline_cost?.available && vp.patched_cost?.available;
    el.verifiedPatchCost.classList.toggle("hidden", !costsKnown);
    if (costsKnown) {
      const [before, after] = [vp.baseline_cost, vp.patched_cost].map((c) =>
        formatMoney(costPerPart(c.lines, state.costQuantity))
      );
      el.verifiedPatchCost.textContent = `Rough cost ${before} → ${after} per part (× ${state.costQuantity.toLocaleString()})`;
    }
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

/** Drop the review of a previous part, whose patch buttons no longer apply. */
const AI_STAGES = {
  strategist: "Process strategist is testing options…",
  engineer: "Redesign engineer is working on a fix…",
  critic: "Cost critic is weighing the result…",
};

function fixAttemptHtml(attempt) {
  const styles = {
    verified: ["text-emerald-300", "Verified"],
    rejected: ["text-amber-300", "No improvement"],
    failed: ["text-red-300", "Failed"],
  };
  const [color, label] = styles[attempt.status] || styles.failed;
  const left = (attempt.remaining || []).map(formatDefectType).join(", ");
  return `
    <div class="rounded-md bg-surface-950/90 border border-slate-800 p-2 text-[10.5px] leading-snug">
      <p class="text-slate-200"><span class="font-semibold ${color}">Try ${Number(attempt.number)}: ${label}.</span> ${escapeHtml(attempt.fix)}</p>
      <p class="text-slate-400">${escapeHtml(attempt.reason)}${left ? ` Still open: ${escapeHtml(left)}.` : ""}</p>
    </div>`;
}

function showAiProgress(event) {
  // One line per step: only the latest one is still running
  el.aiProgress.querySelectorAll(".animate-pulse").forEach((p) => p.classList.remove("animate-pulse"));
  el.aiProgress.insertAdjacentHTML(
    "beforeend",
    event.stage === "attempt"
      ? fixAttemptHtml(event.attempt)
      : `<p class="animate-pulse">${escapeHtml(AI_STAGES[event.stage] || "Working…")}</p>`
  );
}

/** Read a review sent as server-sent events, passing each progress step on as it arrives. */
async function readAiReviewStream(res, onProgress) {
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) throw new Error("The connection closed before the review finished. Please try again.");
    buffer += value;
    const messages = buffer.split("\n\n");
    buffer = messages.pop();
    for (const message of messages) {
      if (!message.startsWith("data: ")) continue;
      const event = JSON.parse(message.slice(6));
      if (event.type === "result") return event.review;
      if (event.type === "error") throw new Error(event.detail);
      onProgress(event);
    }
  }
}

function clearAiReview() {
  state.lastVerifiedPatch = null;
  el.aiReviewResults.classList.add("hidden");
  el.aiReviewError.classList.add("hidden");
  el.aiReviewEmpty.classList.remove("hidden");
}

/** In air-gapped mode, explain the mode if no local model is running. Returns whether AI can run. */
async function checkLocalModel() {
  if (state.inferenceMode !== "local") {
    el.localModelNotice.classList.add("hidden");
    return true;
  }
  el.recheckLocalBtn.disabled = true;
  let available = true;
  try {
    const res = await fetch("/api/local-model");
    if (res.ok) available = (await res.json()).available;
  } catch {
    // The server itself is unreachable: let the review report that
  }
  el.recheckLocalBtn.disabled = false;
  if (state.inferenceMode !== "local") return true; // switched back meanwhile
  el.localModelNotice.classList.toggle("hidden", available);
  if (!available) {
    switchRightTab("ai");
    el.aiReviewError.classList.add("hidden");
  }
  return available;
}

async function runAiReview() {
  if (
    !state.currentMeshId ||
    !state.selectedProfileId ||
    state.isUploading ||
    state.isAnalyzing ||
    state.isReviewing
  ) {
    return;
  }

  if (!(await checkLocalModel()) || state.isReviewing || !state.currentMeshId) return;

  switchRightTab("ai");
  el.aiReviewError.classList.add("hidden");
  el.aiReviewEmpty.classList.add("hidden");
  el.aiReviewResults.classList.add("hidden");
  state.isReviewing = true;
  el.runAiReviewBtn.disabled = true;
  el.aiReviewSpinner.classList.remove("hidden");
  el.runAiReviewBtnLabel.textContent = "Running 3-Agent Review…";

  // The rest of the site stays usable meanwhile, so another part may be open by the time this ends
  const reviewedFile = state.currentFile;
  el.aiProgress.innerHTML = "";
  el.aiProgress.classList.remove("hidden");
  try {
    const data = await postForCurrentPart("/api/ai-review/stream", {
      process_id: state.selectedProfileId,
      overrides: buildOverridesPayload(),
      mode: state.inferenceMode,
      user_notes: el.aiUserNotesInput.value.trim() || null,
    }, (res) => readAiReviewStream(res, (event) => {
      if (state.currentFile === reviewedFile) showAiProgress(event);
    }));
    if (state.currentFile !== reviewedFile) return;
    renderAiReview(data);
    el.aiReviewResults.classList.remove("hidden");
  } catch (err) {
    if (state.currentFile !== reviewedFile) return;
    el.aiReviewError.textContent = friendlyError(err, "AI Review failed.");
    el.aiReviewError.classList.remove("hidden");
  } finally {
    state.isReviewing = false;
    el.aiProgress.classList.add("hidden");
    el.aiReviewSpinner.classList.add("hidden");
    el.runAiReviewBtnLabel.textContent = "Run 3-Agent AI Review";
    el.runAiReviewBtn.disabled = !state.currentMeshId || state.isUploading || state.isAnalyzing;
  }
}

/** Show the patched part (originalId set) or the original again; undone if it cannot be analyzed. */
async function showPartVersion(meshId, originalId) {
  if (state.isAnalyzing || state.isUploading) return;
  const previous = [state.currentMeshId, state.originalMeshId];
  const apply = (current, original) => {
    state.currentMeshId = current;
    state.originalMeshId = original;
    el.switchBackOriginalBtn.classList.toggle("hidden", !original);
    showActiveFileName();
  };
  apply(meshId, originalId);
  if (!(await runAnalysis())) apply(...previous);
}

// ---------------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------------
try {
  initThree();
} catch (err) {
  // Everything but the 3D view still works, so carry on without it
  console.error(err);
  showError("Your browser could not start 3D graphics (WebGL). Analysis still works, without the 3D view.", "3D view unavailable");
}
bindEvents();
if (el.tabMetricsBtn) el.tabMetricsBtn.addEventListener("click", () => switchRightTab("metrics"));
if (el.tabAiReviewBtn) el.tabAiReviewBtn.addEventListener("click", () => switchRightTab("ai"));
if (el.runAiReviewBtn) el.runAiReviewBtn.addEventListener("click", () => runAiReview());
if (el.previewPatchedBtn) {
  el.previewPatchedBtn.addEventListener("click", () => {
    const vp = state.lastVerifiedPatch;
    if (!vp?.patched_mesh_id) return;
    showPartVersion(vp.patched_mesh_id, state.originalMeshId || state.currentMeshId);
  });
}
if (el.switchBackOriginalBtn) {
  el.switchBackOriginalBtn.addEventListener("click", () => {
    if (state.originalMeshId) showPartVersion(state.originalMeshId, null);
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
    try {
      await navigator.clipboard.writeText(el.aiCadQueryCode.textContent);
      el.copyCadQueryBtn.textContent = "Copied!";
    } catch {
      el.copyCadQueryBtn.textContent = "Copy failed";
    }
    setTimeout(() => {
      el.copyCadQueryBtn.textContent = "Copy";
    }, 1500);
  });
}
loadProfiles();
loadSampleList();
