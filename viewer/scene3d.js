/* Realistic 3D replay scene (three.js r159, vendored; works offline from file://).
 *
 * World frame mapping: ENU (east, north, up) -> three.js (x = east, y = up, z = -north).
 * Exposes window.BallcatchScene.create(canvas) -> scene object with load(replay), update(state)
 * and render(). Returns null when WebGL is unavailable so the page can fall back.
 */
(function () {
  "use strict";
  if (!window.THREE) return;
  const T = window.THREE;
  const V = (p) => new T.Vector3(p[0], p[2], -p[1]);
  const G = 9.81;

  // ------------------------------------------------------------------ textures (procedural)
  function woodTexture() {
    const c = document.createElement("canvas"); c.width = 1024; c.height = 1024;
    const g = c.getContext("2d");
    const plankH = 64, rng = mulberry(7);
    for (let y = 0; y < c.height; y += plankH) {
      let x = -Math.floor(rng() * 400);
      while (x < c.width) {
        const len = 300 + rng() * 500, tone = 0.85 + rng() * 0.25;
        g.fillStyle = `rgb(${Math.round(196 * tone)},${Math.round(150 * tone)},${Math.round(98 * tone)})`;
        g.fillRect(x, y, len, plankH);
        for (let k = 0; k < 14; k++) { // grain
          g.strokeStyle = `rgba(110,70,35,${0.05 + rng() * 0.08})`; g.lineWidth = 1 + rng() * 1.5;
          const yy = y + rng() * plankH; g.beginPath(); g.moveTo(x, yy);
          g.bezierCurveTo(x + len * 0.3, yy + (rng() - 0.5) * 6, x + len * 0.6, yy + (rng() - 0.5) * 6, x + len, yy + (rng() - 0.5) * 4); g.stroke();
        }
        g.fillStyle = "rgba(60,35,15,0.55)"; g.fillRect(x, y, 2, plankH);
        x += len;
      }
      g.fillStyle = "rgba(60,35,15,0.5)"; g.fillRect(0, y, c.width, 2);
    }
    const tex = new T.CanvasTexture(c);
    tex.colorSpace = T.SRGBColorSpace; tex.wrapS = tex.wrapT = T.RepeatWrapping;
    tex.anisotropy = 8;
    return tex;
  }

  function netTexture() {
    const c = document.createElement("canvas"); c.width = c.height = 256;
    const g = c.getContext("2d");
    g.clearRect(0, 0, 256, 256); g.strokeStyle = "rgba(245,245,240,0.95)"; g.lineWidth = 3;
    for (let i = 0; i <= 256; i += 32) {
      g.beginPath(); g.moveTo(i, 0); g.lineTo(i, 256); g.stroke();
      g.beginPath(); g.moveTo(0, i); g.lineTo(256, i); g.stroke();
    }
    const tex = new T.CanvasTexture(c);
    tex.wrapS = tex.wrapT = T.RepeatWrapping; tex.repeat.set(8, 2);
    return tex;
  }

  function mulberry(a) {
    return function () { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  // ------------------------------------------------------------------ models
  function std(color, rough = 0.6, metal = 0.0, extra = {}) {
    return new T.MeshStandardMaterial({ color, roughness: rough, metalness: metal, ...extra });
  }

  function cylinderBetween(a, b, r, mat) {
    const dir = new T.Vector3().subVectors(b, a), len = dir.length();
    const m = new T.Mesh(new T.CylinderGeometry(r, r, len, 12), mat);
    m.position.copy(a).addScaledVector(dir, 0.5);
    m.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), dir.normalize());
    m.castShadow = true; return m;
  }

  function buildX500(netRadius, netOffset) {
    // Holybro X500-like frame: 500 mm motor-to-motor diagonal, carbon plates and arms,
    // 2-blade 13" props, rail landing gear, top GPS mast. Origin = vehicle center.
    const drone = new T.Group();
    const carbon = std(0x1d1f22, 0.45, 0.25), alu = std(0x9aa0a6, 0.35, 0.8), dark = std(0x2b2d30, 0.5, 0.6);
    const plate = (y) => { const m = new T.Mesh(new T.BoxGeometry(0.17, 0.004, 0.13), carbon); m.position.y = y; m.castShadow = true; return m; };
    drone.add(plate(0.018), plate(-0.012));
    const stack = new T.Mesh(new T.BoxGeometry(0.09, 0.026, 0.07), std(0x23262a, 0.6, 0.2)); stack.position.y = 0.003; drone.add(stack);
    const battery = new T.Mesh(new T.BoxGeometry(0.15, 0.045, 0.055), std(0x2f4f7f, 0.55, 0.1)); battery.position.y = -0.05; battery.castShadow = true; drone.add(battery);
    const strap = new T.Mesh(new T.BoxGeometry(0.02, 0.05, 0.06), std(0x111111, 0.9)); strap.position.y = -0.05; drone.add(strap);
    const mast = cylinderBetween(new T.Vector3(-0.04, 0.02, 0), new T.Vector3(-0.04, 0.12, 0), 0.004, alu); drone.add(mast);
    const gps = new T.Mesh(new T.CylinderGeometry(0.03, 0.03, 0.012, 24), std(0x202124, 0.5)); gps.position.set(-0.04, 0.126, 0); gps.castShadow = true; drone.add(gps);

    const props = [];
    const arm = 0.25;
    [[1, 1], [-1, 1], [-1, -1], [1, -1]].forEach(([sx, sz], k) => {
      const tip = new T.Vector3(sx * arm * Math.SQRT1_2, 0.004, sz * arm * Math.SQRT1_2);
      drone.add(cylinderBetween(new T.Vector3(sx * 0.05, 0.004, sz * 0.04), tip, 0.0115, carbon));
      const mount = new T.Mesh(new T.BoxGeometry(0.04, 0.012, 0.04), dark); mount.position.copy(tip); drone.add(mount);
      const front = sx > 0; // +x (east) arms marked like X500 front props
      const motor = new T.Mesh(new T.CylinderGeometry(0.021, 0.023, 0.028, 24), std(0x30343a, 0.35, 0.85));
      motor.position.set(tip.x, 0.025, tip.z); motor.castShadow = true; drone.add(motor);
      const bell = new T.Mesh(new T.CylinderGeometry(0.019, 0.021, 0.006, 24), std(front ? 0xc0392b : 0x7f8c8d, 0.3, 0.7));
      bell.position.set(tip.x, 0.042, tip.z); drone.add(bell);
      const hub = new T.Group(); hub.position.set(tip.x, 0.049, tip.z);
      const blade = new T.Mesh(new T.BoxGeometry(0.33, 0.003, 0.026), std(0x0f0f10, 0.4, 0.1));
      blade.castShadow = true; hub.add(blade);
      const disc = new T.Mesh(new T.CircleGeometry(0.165, 40), new T.MeshBasicMaterial({ color: 0x222222, transparent: true, opacity: 0.12, depthWrite: false, side: T.DoubleSide }));
      disc.rotation.x = -Math.PI / 2; hub.add(disc);
      hub.userData.dir = k % 2 ? 1 : -1;
      drone.add(hub); props.push(hub);
    });
    // landing gear: two vertical pairs into skid rails
    for (const sz of [-1, 1]) {
      for (const sx of [-1, 1]) drone.add(cylinderBetween(new T.Vector3(sx * 0.05, -0.012, sz * 0.05), new T.Vector3(sx * 0.07, -0.19, sz * 0.12), 0.006, alu));
      drone.add(cylinderBetween(new T.Vector3(-0.14, -0.19, sz * 0.12), new T.Vector3(0.14, -0.19, sz * 0.12), 0.007, std(0xdddddd, 0.5, 0.3)));
    }
    // net: hoop netOffset above center, shallow bag, four struts
    const net = new T.Group(); net.position.y = netOffset;
    const hoop = new T.Mesh(new T.TorusGeometry(netRadius, 0.009, 12, 96), std(0xf08c00, 0.45, 0.2));
    hoop.rotation.x = Math.PI / 2; hoop.castShadow = true; net.add(hoop);
    const bagGeom = new T.CylinderGeometry(netRadius, netRadius * 0.25, 0.09, 48, 1, true);
    const bag = new T.Mesh(bagGeom, new T.MeshStandardMaterial({ map: netTexture(), transparent: true, alphaTest: 0.3, side: T.DoubleSide, roughness: 0.9 }));
    bag.position.y = -0.045; bag.castShadow = true; net.add(bag);
    const base = new T.Mesh(new T.CircleGeometry(netRadius * 0.25, 24), bag.material); base.rotation.x = -Math.PI / 2; base.position.y = -0.09; net.add(base);
    drone.add(net);
    for (let i = 0; i < 4; i++) {
      const a = i * Math.PI / 2;
      drone.add(cylinderBetween(new T.Vector3(0.05 * Math.cos(a), 0.02, 0.05 * Math.sin(a)), new T.Vector3(netRadius * Math.cos(a), netOffset, netRadius * Math.sin(a)), 0.004, carbon));
    }
    drone.userData = { props, hoop };
    return drone;
  }

  function buildLauncher(launch, velocity) {
    const g = new T.Group();
    const body = std(0x34495e, 0.5, 0.3), trim = std(0xecf0f1, 0.6, 0.1);
    const base = new T.Mesh(new T.BoxGeometry(0.5, 0.06, 0.45), body); base.position.set(launch[0] - 0.1, 0.03, -launch[1]); base.castShadow = base.receiveShadow = true; g.add(base);
    const top = new T.Vector3(launch[0], launch[2], -launch[1]);
    g.add(cylinderBetween(new T.Vector3(launch[0] - 0.1, 0.06, -launch[1]), new T.Vector3(launch[0] - 0.1, launch[2] - 0.15, -launch[1]), 0.035, body));
    const dir = V(velocity).normalize();
    const barrel = cylinderBetween(top.clone().addScaledVector(dir, -0.35), top.clone().addScaledVector(dir, 0.02), 0.06, trim);
    g.add(barrel);
    const hopper = new T.Mesh(new T.CylinderGeometry(0.14, 0.09, 0.2, 24, 1, true), new T.MeshStandardMaterial({ color: 0xa3c4e0, transparent: true, opacity: 0.45, side: T.DoubleSide, roughness: 0.2 }));
    hopper.position.copy(top).addScaledVector(dir, -0.3).add(new T.Vector3(0, 0.2, 0)); g.add(hopper);
    return g;
  }

  function courtLines(court) {
    const g = new T.Group(), white = new T.MeshBasicMaterial({ color: 0xf5f5f0 }), blue = new T.MeshBasicMaterial({ color: 0x2c5aa0 });
    const strip = (x0, z0, x1, z1, w, mat) => {
      const len = Math.hypot(x1 - x0, z1 - z0);
      const m = new T.Mesh(new T.PlaneGeometry(len, w), mat);
      m.rotation.x = -Math.PI / 2; m.rotation.z = -Math.atan2(z1 - z0, x1 - x0);
      m.position.set((x0 + x1) / 2, 0.002, (z0 + z1) / 2); m.receiveShadow = true; g.add(m);
    };
    const [e0, e1] = court.east, [n0, n1] = court.north;
    strip(e0, -n0, e1, -n0, 0.06, white); strip(e0, -n1, e1, -n1, 0.06, white);
    strip(e0, -n0, e0, -n1, 0.06, white); strip(e1, -n0, e1, -n1, 0.06, white);
    strip((e0 + e1) / 2, -n0, (e0 + e1) / 2, -n1, 0.04, white);
    // spawn mark and catch zone painted blue
    const ring = new T.Mesh(new T.RingGeometry(court.net_radius - 0.03, court.net_radius, 48), blue);
    ring.rotation.x = -Math.PI / 2; ring.position.set(court.spawn[0], 0.003, -court.spawn[1]); g.add(ring);
    const key = new T.Mesh(new T.PlaneGeometry(1.2, 1.2), new T.MeshStandardMaterial({ color: 0x2c5aa0, transparent: true, opacity: 0.18, roughness: 0.5 }));
    key.rotation.x = -Math.PI / 2; key.position.set(court.spawn[0], 0.0015, -court.spawn[1]); key.receiveShadow = true; g.add(key);
    return g;
  }

  function buildHall(court) {
    const g = new T.Group();
    const cx = (court.east[0] + court.east[1]) / 2, W = 22, D = 16, H = 7;
    const floorTex = woodTexture(); floorTex.repeat.set(W / 4, D / 4);
    const floor = new T.Mesh(new T.PlaneGeometry(W, D), new T.MeshStandardMaterial({ map: floorTex, roughness: 0.38, metalness: 0.05 }));
    floor.rotation.x = -Math.PI / 2; floor.position.set(cx, 0, 0); floor.receiveShadow = true; g.add(floor);
    const wallMat = std(0xd9dee4, 0.92), padMat = std(0x1f3a5f, 0.8);
    const wall = (w, x, z, ry) => {
      const m = new T.Mesh(new T.PlaneGeometry(w, H), wallMat); m.position.set(x, H / 2, z); m.rotation.y = ry; m.receiveShadow = true; g.add(m);
      const p = new T.Mesh(new T.PlaneGeometry(w, 1.8), padMat); p.position.set(x, 0.9, z); p.rotation.y = ry; p.translateZ(0.01); g.add(p);
    };
    wall(W, cx, -D / 2, 0); wall(W, cx, D / 2, Math.PI); wall(D, cx - W / 2, 0, Math.PI / 2); wall(D, cx + W / 2, 0, -Math.PI / 2);
    const ceil = new T.Mesh(new T.PlaneGeometry(W, D), std(0x9aa3ad, 1)); ceil.rotation.x = Math.PI / 2; ceil.position.set(cx, H, 0); g.add(ceil);
    const panel = new T.MeshStandardMaterial({ color: 0xffffff, emissive: 0xfff6e8, emissiveIntensity: 2.2 });
    for (let i = -2; i <= 2; i++) for (const z of [-3.5, 0, 3.5]) {
      const m = new T.Mesh(new T.BoxGeometry(1.6, 0.05, 0.5), panel); m.position.set(cx + i * 4, H - 0.05, z); g.add(m);
    }
    return g;
  }

  // ------------------------------------------------------------------ scene
  function create(canvas) {
    let renderer;
    try { renderer = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance", preserveDrawingBuffer: true }); }
    catch (e) { return null; }
    renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFSoftShadowMap;
    renderer.toneMapping = T.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.0;
    renderer.outputColorSpace = T.SRGBColorSpace;

    const scene = new T.Scene();
    scene.background = new T.Color(0xc9d2db);
    scene.fog = new T.Fog(0xc9d2db, 18, 40);
    const camera = new T.PerspectiveCamera(45, 16 / 9, 0.05, 100);

    scene.add(new T.HemisphereLight(0xf4f7ff, 0x8a6a45, 1.4));
    const sun = new T.DirectionalLight(0xfff3e0, 2.6);
    sun.position.set(9, 12, 6); sun.target.position.set(6, 0, 0);
    sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -9, right: 9, top: 7, bottom: -7, near: 1, far: 30 });
    sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.02; sun.shadow.radius = 4;
    scene.add(sun, sun.target);
    const fill = new T.DirectionalLight(0xdde8ff, 0.6); fill.position.set(-6, 8, -8); scene.add(fill);

    const dynamic = new T.Group(); scene.add(dynamic);
    let R = null, drone = null, ball = null, ballShadow = null, trail = null, future = null, fcLine = null, fcDots = [], obsMesh = null, obsDrop = null, crossMark = null, accel = [];

    const self = {
      renderer, camera,
      cam: { yaw: -1.9, pitch: 0.3, dist: 9.5, target: new T.Vector3(6, 1.4, 0), mode: "orbit" },
      load(replay) {
        R = replay;
        dynamic.clear();
        const C = R.court;
        dynamic.add(buildHall(C), courtLines(C), buildLauncher(R.scenario.launch_position, R.scenario.launch_velocity));
        drone = buildX500(C.net_radius, C.net_offset); dynamic.add(drone);
        ball = new T.Mesh(new T.SphereGeometry(0.07, 32, 24), std(0xff6a13, 0.85, 0.0)); ball.castShadow = true; dynamic.add(ball);
        ballShadow = new T.Mesh(new T.CircleGeometry(0.09, 24), new T.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.25, depthWrite: false }));
        ballShadow.rotation.x = -Math.PI / 2; dynamic.add(ballShadow);

        const allPts = R.ball_truth.map((p) => V(p.slice(1)));
        future = new T.Line(new T.BufferGeometry().setFromPoints(allPts), new T.LineDashedMaterial({ color: 0xff6a13, dashSize: 0.12, gapSize: 0.1, transparent: true, opacity: 0.35 }));
        future.computeLineDistances(); dynamic.add(future);
        trail = new T.Line(new T.BufferGeometry().setFromPoints(allPts), new T.LineBasicMaterial({ color: 0xff6a13 }));
        trail.geometry.setDrawRange(0, 0); dynamic.add(trail);

        const ok = R.observations.filter((o) => o.available), bad = R.observations.filter((o) => !o.available);
        obsMesh = new T.InstancedMesh(new T.SphereGeometry(0.03, 12, 8), new T.MeshStandardMaterial({ color: 0x1c7ed6, roughness: 0.4, emissive: 0x0b3d75, emissiveIntensity: 0.6 }), Math.max(1, ok.length));
        obsMesh.userData.items = ok; dynamic.add(obsMesh);
        obsDrop = new T.InstancedMesh(new T.SphereGeometry(0.03, 10, 6), new T.MeshBasicMaterial({ color: 0x9aa0a6, wireframe: true }), Math.max(1, bad.length));
        obsDrop.userData.items = bad; dynamic.add(obsDrop);

        fcLine = new T.Line(new T.BufferGeometry(), new T.LineDashedMaterial({ color: 0x7048e8, dashSize: 0.1, gapSize: 0.07 }));
        dynamic.add(fcLine);
        fcDots = [0, 1, 2].map(() => { const m = new T.Mesh(new T.SphereGeometry(0.035, 16, 12), std(0x7048e8, 0.4, 0, { emissive: 0x3b1fa3, emissiveIntensity: 0.6 })); dynamic.add(m); return m; });

        crossMark = new T.Mesh(new T.RingGeometry(0.06, 0.09, 32), new T.MeshBasicMaterial({ color: 0xffffff, side: T.DoubleSide, transparent: true }));
        crossMark.rotation.x = -Math.PI / 2; crossMark.visible = false; dynamic.add(crossMark);

        // Horizontal acceleration from logged aircraft truth (drives body tilt; attitude is not logged).
        const F = R.frames; accel = F.map(() => [0, 0]);
        for (let k = 1; k + 1 < F.length; k++) {
          const dt0 = F[k].t - F[k - 1].t, dt1 = F[k + 1].t - F[k].t;
          if (dt0 <= 1e-6 || dt1 <= 1e-6) continue;
          for (let i = 0; i < 2; i++) {
            const v0 = (F[k].aircraft[i] - F[k - 1].aircraft[i]) / dt0, v1 = (F[k + 1].aircraft[i] - F[k].aircraft[i]) / dt1;
            accel[k][i] = (v1 - v0) / ((dt0 + dt1) / 2);
          }
        }
        for (let pass = 0; pass < 2; pass++) for (let k = 1; k + 1 < accel.length; k++) accel[k] = [0, 1].map((i) => (accel[k - 1][i] + 2 * accel[k][i] + accel[k + 1][i]) / 4);
      },

      update(s) {
        if (!R) return;
        const C = R.court;
        // ball
        ball.position.copy(V(s.ball)); ballShadow.position.set(s.ball[0], 0.004, -s.ball[1]);
        const sh = Math.max(0.15, 1 - s.ball[2] / 6); ballShadow.scale.setScalar(1 + s.ball[2] * 0.15); ballShadow.material.opacity = 0.3 * sh;
        trail.geometry.setDrawRange(0, Math.max(0, Math.min(R.ball_truth.length, Math.floor(s.t * 100) + 1)));
        // observations visible once delivered
        const dummy = new T.Object3D();
        for (const mesh of [obsMesh, obsDrop]) {
          mesh.userData.items.forEach((o, i) => {
            dummy.position.copy(V(o.position)); dummy.scale.setScalar(o.delivery <= s.t ? 1 : 0); dummy.updateMatrix(); mesh.setMatrixAt(i, dummy.matrix);
          });
          mesh.count = mesh.userData.items.length; mesh.instanceMatrix.needsUpdate = true;
        }
        // forecast
        if (s.forecast.length) {
          fcLine.geometry.setFromPoints([V(s.ball), ...s.forecast.map(V)]); fcLine.computeLineDistances(); fcLine.visible = true;
          fcDots.forEach((m, i) => { m.visible = i < s.forecast.length; if (m.visible) m.position.copy(V(s.forecast[i])); });
        } else { fcLine.visible = false; fcDots.forEach((m) => (m.visible = false)); }
        // drone pose: position from truth, tilt toward measured acceleration
        drone.position.copy(V(s.aircraft));
        const a = accel[Math.min(accel.length - 1, s.frameIndex)] || [0, 0];
        const A = new T.Vector3(a[0], 0, -a[1]), mag = A.length();
        if (mag > 1e-3) {
          const axis = new T.Vector3(0, 1, 0).cross(A).normalize();
          drone.quaternion.setFromAxisAngle(axis, Math.min(0.45, Math.atan(mag / G)));
        } else drone.quaternion.identity();
        const spin = performance.now() / 1000 * 140;
        drone.userData.props.forEach((p) => (p.rotation.y = spin * p.userData.dir));
        // outcome
        const hoopMat = drone.userData.hoop.material;
        if (s.ended) {
          hoopMat.color.set(R.event.outcome === "catch" ? 0x2f9e44 : 0xe03131);
          hoopMat.emissive.set(R.event.outcome === "catch" ? 0x1b5e20 : 0x7f1d1d);
          const b = R.event.before, f = R.event.after, x = R.event.crossing_fraction;
          if (b && f && x != null) {
            const p = b.ball_position.map((v, i) => v + (f.ball_position[i] - v) * x);
            crossMark.position.copy(V(p)); crossMark.visible = true;
          }
        } else { hoopMat.color.set(0xf08c00); hoopMat.emissive.set(0x000000); crossMark.visible = false; }
        // camera
        const c = this.cam;
        const goal = c.mode === "follow" ? V(s.aircraft).add(new T.Vector3(0, 0.3, 0)) : new T.Vector3(6, 1.4, 0);
        c.target.lerp(goal, c.mode === "follow" ? 0.15 : 1);
        const cp = Math.cos(c.pitch);
        camera.position.set(c.target.x + c.dist * cp * Math.cos(c.yaw), c.target.y + c.dist * Math.sin(c.pitch), c.target.z - c.dist * cp * Math.sin(c.yaw));
        camera.lookAt(c.target);
      },

      resize() {
        const w = canvas.clientWidth, h = Math.round(w * 0.56);
        canvas.style.height = h + "px";
        renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
        renderer.setSize(w, h, false);
        camera.aspect = w / h; camera.updateProjectionMatrix();
      },

      render() { renderer.render(scene, camera); },
    };
    return self;
  }

  window.BallcatchScene = { create };
})();
