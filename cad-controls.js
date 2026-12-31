import * as THREE from "three";

/**
 * View controls mapped like SolidWorks:
 *   middle drag          rotate freely (about a point first middle-clicked on the part, if any)
 *   Ctrl + middle drag   pan
 *   Shift + middle drag  zoom
 *   Alt + middle drag    roll
 *   wheel                zoom at the pointer; rolling towards you zooms in
 *   middle double-click  zoom to fit
 * Touch: one finger rotates, two fingers pan and pinch.
 */
export class CadControls {
  constructor(camera, element, { onStart, onFit, onLeftDrag, pick }) {
    this.camera = camera;
    this.element = element;
    this.target = new THREE.Vector3();
    this.pivot = null; // point to rotate about; the target when null
    this.onStart = onStart;
    this.onFit = onFit;
    this.onLeftDrag = onLeftDrag;
    this.pick = pick;

    this.pointers = new Map();
    this.drag = null;
    this.lastMiddleClick = 0;

    element.style.touchAction = "none";
    element.addEventListener("pointerdown", (e) => this.#down(e));
    element.addEventListener("pointermove", (e) => this.#move(e));
    for (const type of ["pointerup", "pointercancel"]) {
      element.addEventListener(type, (e) => this.#up(e));
    }
    element.addEventListener("wheel", (e) => this.#wheel(e), { passive: false });
    // Browsers otherwise start auto-scrolling on a middle press
    element.addEventListener("mousedown", (e) => e.button === 1 && e.preventDefault());
    element.addEventListener("contextmenu", (e) => e.preventDefault());
  }

  /** Turn the part by angles in radians: positive x follows a drag to the right, y a drag down. */
  rotate(x, y) {
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(this.camera.quaternion);
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(this.camera.quaternion);
    const turn = new THREE.Quaternion().setFromAxisAngle(up, -x);
    turn.multiply(new THREE.Quaternion().setFromAxisAngle(right, -y));
    this.#turn(turn);
  }

  roll(angle) {
    const view = this.camera.getWorldDirection(new THREE.Vector3());
    this.#turn(new THREE.Quaternion().setFromAxisAngle(view, angle));
  }

  /** Move the part by screen pixels. */
  pan(dx, dy) {
    const scale = this.#unitsPerPixel();
    const shift = new THREE.Vector3(-dx * scale, dy * scale, 0).applyQuaternion(this.camera.quaternion);
    this.camera.position.add(shift);
    this.target.add(shift);
  }

  /** Scale the viewing distance, keeping what is under the given screen point in place. */
  zoom(factor, clientX = null, clientY = null) {
    const distance = this.camera.position.distanceTo(this.target);
    const limited = THREE.MathUtils.clamp(distance * factor, this.camera.near * 5, this.camera.far / 4);
    const anchor = this.target.clone();
    if (clientX !== null) {
      const box = this.element.getBoundingClientRect();
      const scale = this.#unitsPerPixel();
      const x = (clientX - box.left - box.width / 2) * scale;
      const y = (box.top + box.height / 2 - clientY) * scale;
      anchor.add(new THREE.Vector3(x, y, 0).applyQuaternion(this.camera.quaternion));
    }
    for (const point of [this.camera.position, this.target]) {
      point.sub(anchor).multiplyScalar(limited / distance).add(anchor);
    }
  }

  #turn(rotation) {
    const pivot = this.pivot || this.target.clone();
    for (const point of [this.camera.position, this.target]) {
      point.sub(pivot).applyQuaternion(rotation).add(pivot);
    }
    this.camera.quaternion.premultiply(rotation).normalize();
  }

  #unitsPerPixel() {
    const distance = this.camera.position.distanceTo(this.target);
    const halfAngle = THREE.MathUtils.degToRad(this.camera.fov) / 2;
    return (2 * distance * Math.tan(halfAngle)) / this.element.clientHeight;
  }

  #rotatePixels(dx, dy) {
    const speed = (1.5 * Math.PI) / this.element.clientHeight;
    this.rotate(dx * speed, dy * speed);
  }

  #down(e) {
    if (e.pointerType !== "touch" && e.button !== 0 && e.button !== 1) return;
    this.element.setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    this.drag = { button: e.pointerType === "touch" ? "touch" : e.button, moved: 0 };
    if (this.drag.button === 0) return;
    e.preventDefault();
    this.onStart?.();
  }

  #move(e) {
    const last = this.pointers.get(e.pointerId);
    if (!last || !this.drag) return;
    const dx = e.clientX - last.x;
    const dy = e.clientY - last.y;
    const before = this.#touchSpan();
    last.x = e.clientX;
    last.y = e.clientY;
    this.drag.moved += Math.abs(dx) + Math.abs(dy);

    if (this.drag.button === 0) {
      if (this.drag.moved > 15) this.onLeftDrag?.();
    } else if (this.drag.button === "touch") {
      if (this.pointers.size === 1) {
        this.#rotatePixels(dx, dy);
      } else if (this.pointers.size === 2) {
        this.pan(dx / 2, dy / 2);
        const after = this.#touchSpan();
        if (before && after) this.zoom(before / after);
      }
    } else if (e.ctrlKey || e.metaKey) {
      this.pan(dx, dy);
    } else if (e.shiftKey) {
      this.zoom(Math.exp(dy * 0.006));
    } else if (e.altKey) {
      this.roll(-dx * 0.01);
    } else {
      this.#rotatePixels(dx, dy);
    }
  }

  #up(e) {
    if (!this.pointers.delete(e.pointerId) || !this.drag) return;
    const { button, moved } = this.drag;
    if (this.pointers.size === 0) this.drag = null;
    if (button !== 1) return;
    if (moved > 4) {
      this.pivot = null; // like SolidWorks, a picked point lasts for one drag
      return;
    }
    if (e.timeStamp - this.lastMiddleClick < 400) {
      this.lastMiddleClick = 0;
      this.pivot = null;
      this.onFit?.();
    } else {
      this.lastMiddleClick = e.timeStamp;
      this.pivot = this.pick?.(e.clientX, e.clientY) || null;
    }
  }

  #touchSpan() {
    const [a, b] = [...this.pointers.values()];
    return a && b ? Math.hypot(a.x - b.x, a.y - b.y) : 0;
  }

  #wheel(e) {
    e.preventDefault();
    this.onStart?.();
    const pixels = e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1);
    // A trackpad pinch arrives as Ctrl + wheel, where spreading the fingers should zoom in
    const amount = THREE.MathUtils.clamp(e.ctrlKey ? pixels * 5 : -pixels, -300, 300);
    this.zoom(Math.exp(amount * 0.0015), e.clientX, e.clientY);
  }
}
