/*!
 * panduan-3d.js — animasi 3D panduan pengambilan foto (AcneCare)
 * Membutuhkan Three.js (build UMD, mis. three.min.js r160) yang dimuat lebih dulu.
 *
 * Pemakaian:
 *   const guide = AcneGuide3D.mount(document.getElementById('guide3d'), {
 *     captionEl: document.getElementById('guide3d-caption')   // opsional
 *   });
 *   if (guide) { guide.start(); }   // null = WebGL tidak tersedia -> biarkan konten cadangan
 *   guide.stop() / guide.dispose()
 *
 * Seluruh model dibuat prosedural (tanpa file aset). Tidak ada teks di dalam kanvas;
 * keterangan langkah dikirim ke captionEl sebagai teks HTML.
 */
(function (global) {
  'use strict';

  var LOOP = 8.0;            // detik per putaran
  var YAW_MAX = 0.80;        // ~46 derajat
  var STEPS = [
    { t: 0.0, text: 'Pegang HP setinggi mata, jarak sekitar 30\u201340 cm.' },
    { t: 1.5, text: 'Miringkan wajah sekitar 45\u00b0 ke satu sisi.' },
    { t: 3.5, text: 'Sejajarkan hidung dengan garis tengah; satu pipi mengisi setengah oval.' },
    { t: 5.5, text: 'Jepret! Pastikan cahaya merata dan pipi terlihat jelas.' },
    { t: 7.0, text: 'Pegang HP setinggi mata, jarak sekitar 30\u201340 cm.' }
  ];

  function clamp(x, a, b) { return Math.min(b, Math.max(a, x)); }
  function smooth(a, b, x) { var t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }
  function backOut(x) { var c1 = 1.70158, c3 = c1 + 1; x = clamp(x, 0, 1); return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2); }

  function mount(container, opts) {
    opts = opts || {};
    var THREE = global.THREE;
    if (!THREE || !container) return null;

    var renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch (e) {
      return null;
    }
    renderer.setClearColor(0x000000, 0);
    renderer.autoClear = false;
    container.appendChild(renderer.domElement);
    var canvasEl = renderer.domElement;
    canvasEl.style.width = '100%';
    canvasEl.style.height = '100%';
    canvasEl.style.display = 'block';
    canvasEl.setAttribute('role', 'img');
    canvasEl.setAttribute('aria-label', 'Animasi 3D cara mengambil foto setengah wajah dengan kamera depan');

    /* ---------- bahan & pembantu ---------- */
    function mat(color, rough, metal) {
      return new THREE.MeshStandardMaterial({ color: color, roughness: rough == null ? 0.85 : rough, metalness: metal || 0 });
    }
    var SKIN = 0xf0c3a0, SKIN_SHADE = 0xe3ae88, HAIR = 0x2a2830, SHIRT = 0xf4f7f4, GREEN = 0x2d6a4f;
    var matSkin = mat(SKIN, 0.9), matHair = mat(HAIR, 0.8), matShirt = mat(SHIRT, 0.95);

    function limb(a, b, r1, r2, material) {
      var dir = new THREE.Vector3().subVectors(b, a);
      var len = dir.length();
      var geo = new THREE.CylinderGeometry(r2, r1, len, 20);
      var m = new THREE.Mesh(geo, material);
      m.position.copy(a).addScaledVector(dir, 0.5);
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().normalize());
      return m;
    }
    function ball(r, material, x, y, z, sx, sy, sz) {
      var m = new THREE.Mesh(new THREE.SphereGeometry(r, 24, 16), material);
      m.position.set(x, y, z);
      m.scale.set(sx || 1, sy || 1, sz || 1);
      return m;
    }

    /* ---------- adegan utama ---------- */
    var scene = new THREE.Scene();
    var hemi = new THREE.HemisphereLight(0xffffff, 0xcfe3d6, 1.5);
    scene.add(hemi);
    var key = new THREE.DirectionalLight(0xffffff, 2.2);
    key.position.set(3, 5, 6);
    scene.add(key);
    var fill = new THREE.DirectionalLight(0xdfffee, 0.7);
    fill.position.set(-4, 1, 3);
    scene.add(fill);

    var mainCam = new THREE.PerspectiveCamera(34, 1, 0.1, 100);
    var camTarget = new THREE.Vector3(1.0, 1.2, 1.4);
    mainCam.setViewOffset(1000, 1000, 70, -10, 1000, 1000);   // karakter bergeser ke kiri, ruang kanan untuk viewfinder
    var camBase = new THREE.Vector3(7.2, 3.0, 9.6);

    /* ---------- karakter ---------- */
    var character = new THREE.Group();
    scene.add(character);

    // badan
    var torso = new THREE.Mesh(new THREE.CapsuleGeometry(1.0, 1.1, 8, 32), matShirt);
    torso.scale.set(1.25, 1, 0.78);
    torso.position.set(0, -0.55, 0);
    character.add(torso);
    var neck = new THREE.Mesh(new THREE.CylinderGeometry(0.36, 0.4, 0.8, 24), matSkin);
    neck.position.set(0, 0.95, 0);
    character.add(neck);

    // kepala
    var head = new THREE.Group();
    head.position.set(0, 1.65, 0);
    character.add(head);
    var SK = { x: 0.95, y: 1.12, z: 1.0 };
    function surfZ(x, y) { return SK.z * Math.sqrt(Math.max(0, 1 - Math.pow(x / SK.x, 2) - Math.pow(y / SK.y, 2))); }

    var skull = ball(1, matSkin, 0, 0, 0, SK.x, SK.y, SK.z);
    head.add(skull);
    var hair = new THREE.Mesh(new THREE.SphereGeometry(1.04, 40, 24, 0, Math.PI * 2, 0, Math.PI * 0.56), matHair);
    hair.scale.set(SK.x * 1.0, SK.y * 1.02, SK.z * 1.02);
    hair.rotation.x = -0.42;
    head.add(hair);
    [-1, 1].forEach(function (s) {
      head.add(ball(0.17, matSkin, s * 0.93, -0.02, -0.05, 0.7, 1, 1));
      // mata
      var eye = ball(0.085, mat(0x1d1b22, 0.3), s * 0.34, 0.12, surfZ(0.34, 0.12) - 0.01, 1, 1.3, 0.6);
      head.add(eye);
      head.add(ball(0.022, new THREE.MeshBasicMaterial({ color: 0xffffff }), s * 0.34 + 0.03, 0.17, surfZ(0.34, 0.12) + 0.035, 1, 1, 1));
      // alis
      var brow = new THREE.Mesh(new THREE.CapsuleGeometry(0.03, 0.2, 4, 8), mat(0x3a2f2a, 0.9));
      brow.rotation.z = Math.PI / 2 + s * 0.08;
      brow.position.set(s * 0.34, 0.37, surfZ(0.34, 0.37) + 0.0);
      head.add(brow);
      // semu pipi
      var blush = ball(0.15, new THREE.MeshBasicMaterial({ color: 0xf29a8e, transparent: true, opacity: 0.28 }), s * 0.58, -0.22, surfZ(0.58, -0.22) - 0.01, 1, 0.8, 0.25);
      head.add(blush);
    });
    var nose = ball(0.15, matSkin, 0, -0.09, 1.04, 0.85, 1.05, 1.2);
    head.add(nose);
    var mouth = new THREE.Mesh(new THREE.TorusGeometry(0.2, 0.028, 8, 24, Math.PI * 0.62), mat(0xc0605a, 0.6));
    mouth.rotation.z = Math.PI + (Math.PI - Math.PI * 0.62) / 2;
    mouth.position.set(0, -0.36, surfZ(0, -0.46) - 0.0);
    head.add(mouth);

    // beberapa titik jerawat kecil di satu pipi (sisi yang menghadap HP)
    var dotMat = mat(0xc4504a, 0.7);
    [[-0.60, -0.10], [-0.48, -0.30], [-0.70, -0.28], [-0.52, 0.04], [-0.66, 0.10]].forEach(function (p) {
      head.add(ball(0.04, dotMat, p[0], p[1], surfZ(p[0], p[1]) + 0.005, 1, 1, 0.55));
    });

    // lengan
    var S = new THREE.Vector3(1.3, 0.45, 0.05);
    var E = new THREE.Vector3(1.75, -0.25, 1.25);
    var phoneP = new THREE.Vector3(0.35, 0.95, 3.45);

    /* ---------- HP ---------- */
    var phone = new THREE.Group();
    phone.position.copy(phoneP);
    phone.rotation.y = Math.PI;       // layar menghadap karakter (-z)
    character.add(phone);
    (function () {
      var w = 0.95, h = 1.9, r = 0.15, d = 0.09;
      var sh = new THREE.Shape();
      sh.moveTo(-w / 2 + r, -h / 2);
      sh.lineTo(w / 2 - r, -h / 2); sh.quadraticCurveTo(w / 2, -h / 2, w / 2, -h / 2 + r);
      sh.lineTo(w / 2, h / 2 - r); sh.quadraticCurveTo(w / 2, h / 2, w / 2 - r, h / 2);
      sh.lineTo(-w / 2 + r, h / 2); sh.quadraticCurveTo(-w / 2, h / 2, -w / 2, h / 2 - r);
      sh.lineTo(-w / 2, -h / 2 + r); sh.quadraticCurveTo(-w / 2, -h / 2, -w / 2 + r, -h / 2);
      var geo = new THREE.ExtrudeGeometry(sh, { depth: d, bevelEnabled: true, bevelSize: 0.025, bevelThickness: 0.025, bevelSegments: 3, curveSegments: 10 });
      geo.translate(0, 0, -d / 2);
      var body = new THREE.Mesh(geo, mat(0x20303a, 0.35, 0.25));
      phone.add(body);
      var screen = new THREE.Mesh(new THREE.PlaneGeometry(w - 0.12, h - 0.14), new THREE.MeshBasicMaterial({ color: 0xcfe8d8 }));
      screen.position.z = d / 2 + 0.03;
      phone.add(screen);
      var lens = new THREE.Mesh(new THREE.CircleGeometry(0.04, 16), new THREE.MeshBasicMaterial({ color: 0x20303a }));
      lens.position.set(0, h / 2 - 0.1, d / 2 + 0.032);
      phone.add(lens);
      // tonjolan kamera belakang
      var bump = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.42, 0.05), mat(0x2b3d49, 0.4, 0.2));
      bump.position.set(-0.2, h / 2 - 0.42, -d / 2 - 0.05);
      phone.add(bump);
      [[-0.1, 0.1], [0.1, -0.1]].forEach(function (o) {
        var l = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 0.04, 16), mat(0x0e1418, 0.2, 0.5));
        l.rotation.x = Math.PI / 2;
        l.position.set(-0.2 + o[0], h / 2 - 0.42 + o[1], -d / 2 - 0.09);
        phone.add(l);
      });
      // jari yang memegang sisi HP
      [-0.2, -0.45, -0.7].forEach(function (y) {
        var f = new THREE.Mesh(new THREE.CapsuleGeometry(0.075, 0.2, 4, 10), matSkin);
        f.rotation.x = Math.PI / 2;
        f.position.set(-0.5, y, -0.04);
        phone.add(f);
      });
      // telapak
      var palm = ball(0.34, matSkin, -0.02, -0.55, -0.3, 1, 1.2, 0.6);
      phone.add(palm);
      var thumb = new THREE.Mesh(new THREE.CapsuleGeometry(0.08, 0.28, 4, 10), matSkin);
      thumb.position.set(0.5, -0.2, 0.02);
      thumb.rotation.z = 0.15;
      phone.add(thumb);
    })();
    phone.updateMatrixWorld(true);
    var palmWorld = phone.localToWorld(new THREE.Vector3(-0.02, -0.55, -0.3));
    character.add(limb(S, E, 0.3, 0.26, matShirt));
    character.add(ball(0.3, matShirt, S.x, S.y, S.z));
    character.add(ball(0.26, matShirt, E.x, E.y, E.z));
    character.add(limb(E, palmWorld, 0.24, 0.2, matSkin));

    /* ---------- kamera HP (viewfinder) ---------- */
    var RT_W = 360, RT_H = 480;
    var rtOpts = { minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter };
    if (renderer.capabilities.isWebGL2) rtOpts.samples = 4;
    var rt = new THREE.WebGLRenderTarget(RT_W, RT_H, rtOpts);
    var phoneCam = new THREE.PerspectiveCamera(50, RT_W / RT_H, 0.3, 30);
    var lensWorld = phoneP.clone().add(new THREE.Vector3(0, 0.85, -0.12));
    phoneCam.position.copy(lensWorld);
    var phoneLook = new THREE.Vector3(0.55, 1.62, 0);
    phoneCam.lookAt(phoneLook);

    /* ---------- HUD (viewfinder di pojok) ---------- */
    var hudScene = new THREE.Scene();
    var hudCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 10);
    hudCam.position.z = 1;
    var VF_W = 0.78, VF_H = VF_W / 0.75;
    var vfCenter = new THREE.Vector2(0.56, 0.30);
    var vfPlane = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ map: rt.texture, side: THREE.DoubleSide, toneMapped: false }));
    vfPlane.scale.set(-VF_W, VF_H, 1);          // cermin, seperti pratinjau kamera depan
    vfPlane.position.set(vfCenter.x, vfCenter.y, 0);
    hudScene.add(vfPlane);

    var OV_W = 240, OV_H = 320;
    var ovCanvas = document.createElement('canvas');
    ovCanvas.width = OV_W; ovCanvas.height = OV_H;
    var ctx = ovCanvas.getContext('2d');
    var ovTex = new THREE.CanvasTexture(ovCanvas);
    ovTex.colorSpace = THREE.SRGBColorSpace;
    var ovPlane = new THREE.Mesh(new THREE.PlaneGeometry(VF_W, VF_H), new THREE.MeshBasicMaterial({ map: ovTex, transparent: true, toneMapped: false }));
    ovPlane.position.set(vfCenter.x, vfCenter.y, 0.1);
    hudScene.add(ovPlane);

    function drawOverlay(t) {
      ctx.clearRect(0, 0, OV_W, OV_H);
      var cy = OV_H * 0.47, h = OV_H * 0.8, ry = h / 2, rx = h * 0.5, x0 = OV_W * 0.30;   // sama dengan panduan di kamera aplikasi
      var a = smooth(3.4, 3.9, t) * (1 - smooth(6.9, 7.4, t));
      if (a > 0.01) {
        ctx.save();
        ctx.setLineDash([9, 8]);
        ctx.lineWidth = 3;
        ctx.strokeStyle = 'rgba(255,255,255,' + (0.95 * a) + ')';
        ctx.beginPath();
        ctx.moveTo(x0, cy - ry);
        ctx.ellipse(x0, cy, rx, ry, 0, -Math.PI / 2, Math.PI / 2, false);
        ctx.closePath();
        ctx.stroke();
        ctx.setLineDash([3, 6]);
        ctx.lineWidth = 2;
        ctx.strokeStyle = 'rgba(255,255,255,' + (0.7 * a) + ')';
        ctx.beginPath();
        ctx.moveTo(x0, cy - ry - 10);
        ctx.lineTo(x0, cy + ry + 10);
        ctx.stroke();
        ctx.restore();
      }
      // kilau hijau satu kali pada pipi
      var pulse = smooth(4.1, 4.7, t) * (1 - smooth(4.8, 5.4, t));
      if (pulse > 0.01) {
        var gx = x0 + rx * 0.5, gy = cy + ry * 0.08;
        var g = ctx.createRadialGradient(gx, gy, 4, gx, gy, 78);
        g.addColorStop(0, 'rgba(82,183,136,' + (0.55 * pulse) + ')');
        g.addColorStop(1, 'rgba(82,183,136,0)');
        ctx.fillStyle = g;
        ctx.fillRect(0, 0, OV_W, OV_H);
      }
      // kilatan rana
      var f = smooth(5.55, 5.65, t) * (1 - smooth(5.65, 5.95, t));
      if (f > 0.01) {
        ctx.fillStyle = 'rgba(255,255,255,' + (0.85 * f) + ')';
        ctx.fillRect(0, 0, OV_W, OV_H);
      }
      // lencana centang
      var s = backOut((t - 5.9) / 0.45) * (1 - smooth(7.0, 7.5, t));
      if (s > 0.02) {
        var bx = OV_W - 40, by = 42, br = 26 * s;
        ctx.fillStyle = '#2d6a4f';
        ctx.beginPath(); ctx.arc(bx, by, br, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 4 * s; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
        ctx.beginPath();
        ctx.moveTo(bx - 10 * s, by + 1 * s); ctx.lineTo(bx - 3 * s, by + 9 * s); ctx.lineTo(bx + 11 * s, by - 8 * s);
        ctx.stroke();
      }
      // bingkai
      ctx.lineWidth = 6;
      ctx.strokeStyle = '#ffffff';
      ctx.strokeRect(3, 3, OV_W - 6, OV_H - 6);
      ovTex.needsUpdate = true;
    }

    /* ---------- animasi ---------- */
    var lastStep = -1;
    function setCaption(t) {
      if (!opts.captionEl) return;
      var idx = 0;
      for (var i = 0; i < STEPS.length; i++) if (t >= STEPS[i].t) idx = i;
      if (idx !== lastStep) { opts.captionEl.textContent = STEPS[idx].text; lastStep = idx; }
    }

    function renderAt(time) {
      var t = ((time % LOOP) + LOOP) % LOOP;
      var yaw = YAW_MAX * (smooth(1.5, 3.3, t) - smooth(6.5, 7.9, t));
      head.rotation.y = yaw;
      head.rotation.x = 0.03 * Math.sin(t * 1.3);
      torso.scale.y = 1 + 0.01 * Math.sin(t * 2.0);

      var sway = Math.sin(t / LOOP * Math.PI * 2) * 0.07;
      mainCam.position.set(
        camTarget.x + (camBase.x - camTarget.x) * Math.cos(sway) + (camBase.z - camTarget.z) * Math.sin(sway),
        camBase.y,
        camTarget.z - (camBase.x - camTarget.x) * Math.sin(sway) + (camBase.z - camTarget.z) * Math.cos(sway)
      );
      mainCam.lookAt(camTarget);

      drawOverlay(t);
      setCaption(t);

      // CATATAN: jangan panggil renderer.setViewport() dengan ukuran piksel kanvas.
      // Three.js mengalikan nilainya dengan pixelRatio, jadi di layar HP (dpr 2)
      // viewport menjadi 2x lebih besar dan adegan terpotong. Viewport utama sudah
      // diatur otomatis oleh renderer.setSize(); render target memakai rt.viewport.
      // 1) pandangan kamera HP -> render target
      renderer.setClearColor(0xdcebe2, 1);
      renderer.setRenderTarget(rt);
      renderer.clear();
      renderer.render(scene, phoneCam);
      renderer.setRenderTarget(null);
      renderer.setClearColor(0x000000, 0);
      // 2) adegan utama
      renderer.clear();
      renderer.render(scene, mainCam);
      // 3) viewfinder + panduan
      renderer.clearDepth();
      renderer.render(hudScene, hudCam);
    }

    /* ---------- ukuran, loop, siklus hidup ---------- */
    function resize() {
      var w = Math.max(120, container.clientWidth || 300);
      var dpr = Math.min(global.devicePixelRatio || 1, 2);
      renderer.setPixelRatio(dpr);
      renderer.setSize(w, w, false);
    }
    resize();
    var ro = null;
    if (global.ResizeObserver) { ro = new ResizeObserver(resize); ro.observe(container); }

    var reduce = global.matchMedia && global.matchMedia('(prefers-reduced-motion: reduce)').matches;
    var raf = 0, t0 = 0, running = false;
    function frame(now) {
      if (!running) return;
      renderAt((now - t0) / 1000);
      raf = global.requestAnimationFrame(frame);
    }
    function start() {
      if (running) return;
      if (reduce) { renderAt(5.0); return; }   // pose statis bila pengguna meminta gerakan dikurangi
      running = true;
      t0 = performance.now();
      raf = global.requestAnimationFrame(frame);
    }
    function stop() { running = false; if (raf) global.cancelAnimationFrame(raf); raf = 0; }
    function onVis() { if (document.hidden) stop(); }
    document.addEventListener('visibilitychange', onVis);

    function dispose() {
      stop();
      document.removeEventListener('visibilitychange', onVis);
      if (ro) ro.disconnect();
      scene.traverse(function (o) {
        if (o.geometry) o.geometry.dispose();
        if (o.material) { (Array.isArray(o.material) ? o.material : [o.material]).forEach(function (m) { m.dispose(); }); }
      });
      rt.dispose(); ovTex.dispose(); renderer.dispose();
      if (canvasEl.parentNode) canvasEl.parentNode.removeChild(canvasEl);
    }

    renderAt(0.0);
    return { start: start, stop: stop, dispose: dispose, renderAt: renderAt };
  }

  global.AcneGuide3D = { mount: mount };
})(window);