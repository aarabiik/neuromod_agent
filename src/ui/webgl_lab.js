/* ==================== Blender 4.x Pure-WebGL 3D Physical Viewport (Zero CDN, 0% GPU when closed) ==================== */
window.initLabViewport = function initLabViewport(getServerAlive) {
  const pane = document.getElementById('labPane');
  const canvas = document.getElementById('labCanvas');
  const gizmoCanvas = document.getElementById('vpGizmo');
  if (!pane || !canvas || !gizmoCanvas) {
    return { open: false, openPane() {}, closePane() {}, pulse() {}, resize() {} };
  }
  const gctx = gizmoCanvas.getContext('2d');
  const btnToggle = document.getElementById('toggleLabBtn');
  const vpTitle = document.getElementById('vpTitle');
  const vpAction = document.getElementById('vpAction');
  const vpStats = document.getElementById('vpStats');

  let gl = null, meshProg = null, lineProg = null;
  let geoBox = null, geoSphere = null, geoCyl = null, geoRing = null, geoGrid = null, geoDynLineBuf = null;
  let labSource = null, rafId = 0, lastTs = 0;
  let latestFrame = null;
  const smoothPos = new Map();
  let smoothArm = [1.4, 1.8, 1.0];
  let smoothBeamTarget = [0, 0.25, 0];

  const cam = { yaw: 0.72, pitch: 0.46, dist: 5.2, target: [0.0, 0.35, 0.0] };
  function resetCam() { cam.yaw = 0.72; cam.pitch = 0.46; cam.dist = 5.2; cam.target = [0.0, 0.35, 0.0]; }

  function escapeH(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }
  function m4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
      o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
    return o;
  }
  function m4Persp(fovy, asp, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([f/asp,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
  }
  function v3Norm(v) { const l = Math.hypot(v[0],v[1],v[2]) || 1; return [v[0]/l, v[1]/l, v[2]/l]; }
  function v3Cross(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
  function v3Dot(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
  function m4LookAt(eye, ctr, up) {
    const z = v3Norm([eye[0]-ctr[0], eye[1]-ctr[1], eye[2]-ctr[2]]);
    const x = v3Norm(v3Cross(up, z));
    const y = v3Cross(z, x);
    return {
      m: new Float32Array([
        x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
        -v3Dot(x,eye), -v3Dot(y,eye), -v3Dot(z,eye), 1
      ]),
      x, y, z
    };
  }
  function m4TRS(p, s, ry = 0) {
    const c = Math.cos(ry), sn = Math.sin(ry);
    return new Float32Array([
      c*s[0], 0, -sn*s[0], 0,
      0, s[1], 0, 0,
      sn*s[2], 0, c*s[2], 0,
      p[0], p[1], p[2], 1
    ]);
  }
  function m4Segment(p1, p2, r) {
    const d = [p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]];
    const len = Math.hypot(d[0], d[1], d[2]);
    if (len < 1e-4) return null;
    const uy = [d[0]/len, d[1]/len, d[2]/len];
    const ref = Math.abs(uy[1]) < 0.92 ? [0,1,0] : [1,0,0];
    const ux = v3Norm(v3Cross(ref, uy));
    const uz = v3Cross(ux, uy);
    const mid = [(p1[0]+p2[0])*0.5, (p1[1]+p2[1])*0.5, (p1[2]+p2[2])*0.5];
    return {
      m: new Float32Array([
        ux[0]*r, ux[1]*r, ux[2]*r, 0,
        uy[0]*len, uy[1]*len, uy[2]*len, 0,
        uz[0]*r, uz[1]*r, uz[2]*r, 0,
        mid[0], mid[1], mid[2], 1
      ]),
      scale: [r, len, r]
    };
  }
  function compileShader(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    return sh;
  }
  function makeProgram(vs, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    return p;
  }
  function uploadMesh(pos, norm) {
    const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pos), gl.STATIC_DRAW);
    const nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(norm), gl.STATIC_DRAW);
    return { pb, nb, count: pos.length / 3 };
  }
  function buildBoxGeo() {
    const faces = [
      [[0,0,1],  [-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]],
      [[0,0,-1], [.5,-.5,-.5],[-.5,-.5,-.5],[-.5,.5,-.5],[.5,.5,-.5]],
      [[0,1,0],  [-.5,.5,.5],[.5,.5,.5],[.5,.5,-.5],[-.5,.5,-.5]],
      [[0,-1,0], [-.5,-.5,-.5],[.5,-.5,-.5],[.5,-.5,.5],[-.5,-.5,.5]],
      [[1,0,0],  [.5,-.5,.5],[.5,-.5,-.5],[.5,.5,-.5],[.5,.5,.5]],
      [[-1,0,0], [-.5,-.5,-.5],[-.5,-.5,.5],[-.5,.5,.5],[-.5,.5,-.5]],
    ];
    const pos = [], norm = [];
    for (const [n, a, b, c, d] of faces) for (const v of [a,b,c, a,c,d]) { pos.push(...v); norm.push(...n); }
    return uploadMesh(pos, norm);
  }
  function buildSphereGeo(segs = 18, rings = 12) {
    const pos = [], norm = [];
    for (let j = 0; j < rings; j++) {
      const t0 = Math.PI * j / rings, t1 = Math.PI * (j + 1) / rings;
      for (let i = 0; i < segs; i++) {
        const p0 = 2 * Math.PI * i / segs, p1 = 2 * Math.PI * (i + 1) / segs;
        const pt = (t, p) => [Math.sin(t)*Math.cos(p), Math.cos(t), Math.sin(t)*Math.sin(p)];
        const v00 = pt(t0,p0), v10 = pt(t1,p0), v11 = pt(t1,p1), v01 = pt(t0,p1);
        for (const v of [v00,v10,v11, v00,v11,v01]) { pos.push(v[0]*0.5, v[1]*0.5, v[2]*0.5); norm.push(...v); }
      }
    }
    return uploadMesh(pos, norm);
  }
  function buildCylGeo(segs = 20) {
    const pos = [], norm = [];
    for (let i = 0; i < segs; i++) {
      const a0 = 2 * Math.PI * i / segs, a1 = 2 * Math.PI * (i + 1) / segs;
      const c0 = Math.cos(a0), s0 = Math.sin(a0), c1 = Math.cos(a1), s1 = Math.sin(a1);
      const b0 = [c0*0.5,-0.5,s0*0.5], b1 = [c1*0.5,-0.5,s1*0.5], t0 = [c0*0.5,0.5,s0*0.5], t1 = [c1*0.5,0.5,s1*0.5];
      const n0 = [c0,0,s0], n1 = [c1,0,s1];
      pos.push(...b0,...b1,...t1, ...b0,...t1,...t0);
      norm.push(...n0,...n1,...n1, ...n0,...n1,...n0);
      pos.push(0,0.5,0, ...t0,...t1); norm.push(0,1,0, 0,1,0, 0,1,0);
      pos.push(0,-0.5,0, ...b1,...b0); norm.push(0,-1,0, 0,-1,0, 0,-1,0);
    }
    return uploadMesh(pos, norm);
  }
  function buildRingGeo(segs = 28, tube = 0.065) {
    const pos = [], norm = [], sides = 8, R = 0.5;
    for (let i = 0; i < segs; i++) {
      const u0 = 2*Math.PI*i/segs, u1 = 2*Math.PI*(i+1)/segs;
      for (let j = 0; j < sides; j++) {
        const v0 = 2*Math.PI*j/sides, v1 = 2*Math.PI*(j+1)/sides;
        const f = (u, v) => {
          const cu = Math.cos(u), su = Math.sin(u), cv = Math.cos(v), sv = Math.sin(v);
          return { p: [(R + tube*cv)*cu, tube*sv, (R + tube*cv)*su], n: [cv*cu, sv, cv*su] };
        };
        const a = f(u0,v0), b = f(u1,v0), c = f(u1,v1), d = f(u0,v1);
        for (const k of [a,b,c, a,c,d]) { pos.push(...k.p); norm.push(...k.n); }
      }
    }
    return uploadMesh(pos, norm);
  }
  function buildBlenderGrid() {
    const data = [];
    const pushSeg = (x1,y1,z1, x2,y2,z2, r,g,b,a) => data.push(x1,y1,z1,r,g,b,a, x2,y2,z2,r,g,b,a);
    const extent = 6;
    for (let k = -24; k <= 24; k++) {
      const v = k * 0.25;
      if (k === 0) continue;
      const major = (k % 4 === 0);
      const col = major ? [0.36,0.37,0.39,0.75] : [0.24,0.25,0.27,0.42];
      pushSeg(v, 0, -extent, v, 0, extent, ...col);
      pushSeg(-extent, 0, v, extent, 0, v, ...col);
    }
    pushSeg(-extent, 0.002, 0, extent, 0.002, 0, 0.88, 0.28, 0.30, 0.92);
    pushSeg(0, 0.002, -extent, 0, 0.002, extent, 0.38, 0.76, 0.30, 0.92);
    pushSeg(0, 0, 0, 0, 2.2, 0, 0.28, 0.56, 0.96, 0.52);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
    return { buf, count: data.length / 7 };
  }
  function initGL() {
    if (gl) return true;
    gl = canvas.getContext('webgl', { antialias: true, alpha: true, powerPreference: 'low-power' });
    if (!gl) { if (vpAction) vpAction.textContent = 'WebGL недоступен.'; return false; }
    meshProg = makeProgram(`
      attribute vec3 aPos;
      attribute vec3 aNorm;
      uniform mat4 uVP;
      uniform mat4 uModel;
      uniform vec3 uInvScale;
      varying vec3 vWorldPos;
      varying vec3 vNorm;
      void main() {
        vec4 wp = uModel * vec4(aPos, 1.0);
        vWorldPos = wp.xyz;
        vNorm = normalize(mat3(uModel) * (aNorm * uInvScale));
        gl_Position = uVP * wp;
      }
    `, `
      precision mediump float;
      varying vec3 vWorldPos;
      varying vec3 vNorm;
      uniform vec3 uCamPos;
      uniform vec3 uColor;
      uniform float uAlpha;
      uniform float uGlow;
      uniform float uHeat;
      void main() {
        vec3 N = normalize(vNorm);
        vec3 V = normalize(uCamPos - vWorldPos);
        vec3 L1 = normalize(vec3(0.55, 0.88, 0.48));
        vec3 L2 = normalize(vec3(-0.65, 0.32, -0.58));
        float d1 = max(dot(N, L1), 0.0);
        float d2 = max(dot(N, L2), 0.0);
        vec3 H = normalize(L1 + V);
        float spec = pow(max(dot(N, H), 0.0), 38.0) * 0.42;
        float rim = pow(1.0 - max(dot(N, V), 0.0), 2.7) * 0.34;
        float hemi = 0.24 + 0.14 * (N.y * 0.5 + 0.5);
        vec3 lit = uColor * (hemi + d1 * 0.72 + d2 * 0.26) + vec3(spec) + mix(uColor, vec3(0.7,0.88,1.0), 0.5) * rim;
        lit += uColor * uGlow * 0.65;
        vec3 heatCol = mix(vec3(1.0, 0.42, 0.05), vec3(1.0, 0.12, 0.06), uHeat);
        lit = mix(lit, heatCol * 1.25, uHeat * 0.75);
        gl_FragColor = vec4(lit, uAlpha);
      }
    `);
    lineProg = makeProgram(`
      attribute vec3 aPos;
      attribute vec4 aCol;
      uniform mat4 uVP;
      varying vec4 vCol;
      void main() { vCol = aCol; gl_Position = uVP * vec4(aPos, 1.0); }
    `, `
      precision mediump float;
      varying vec4 vCol;
      void main() { gl_FragColor = vCol; }
    `);
    geoBox = buildBoxGeo(); geoSphere = buildSphereGeo(); geoCyl = buildCylGeo();
    geoRing = buildRingGeo(); geoGrid = buildBlenderGrid(); geoDynLineBuf = gl.createBuffer();
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    return true;
  }
  function resize() {
    if (!gl || !api.open) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const w = Math.max(1, Math.floor(pane.clientWidth * dpr));
    const h = Math.max(1, Math.floor(pane.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w; canvas.height = h;
      gl.viewport(0, 0, w, h);
    }
  }
  function drawMesh(geo, vp, model, scale, color, alpha, glow, heat) {
    gl.useProgram(meshProg);
    const aPos = gl.getAttribLocation(meshProg, 'aPos');
    const aNorm = gl.getAttribLocation(meshProg, 'aNorm');
    gl.bindBuffer(gl.ARRAY_BUFFER, geo.pb); gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, geo.nb); gl.enableVertexAttribArray(aNorm); gl.vertexAttribPointer(aNorm, 3, gl.FLOAT, false, 0, 0);
    gl.uniformMatrix4fv(gl.getUniformLocation(meshProg, 'uVP'), false, vp);
    gl.uniformMatrix4fv(gl.getUniformLocation(meshProg, 'uModel'), false, model);
    gl.uniform3f(gl.getUniformLocation(meshProg, 'uInvScale'), 1/Math.max(1e-4,scale[0]), 1/Math.max(1e-4,scale[1]), 1/Math.max(1e-4,scale[2]));
    gl.uniform3f(gl.getUniformLocation(meshProg, 'uColor'), color[0], color[1], color[2]);
    gl.uniform1f(gl.getUniformLocation(meshProg, 'uAlpha'), alpha);
    gl.uniform1f(gl.getUniformLocation(meshProg, 'uGlow'), glow);
    gl.uniform1f(gl.getUniformLocation(meshProg, 'uHeat'), heat);
    gl.drawArrays(gl.TRIANGLES, 0, geo.count);
  }
  function drawLines(buf, count, vp) {
    if (!count) return;
    gl.useProgram(lineProg);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    const aPos = gl.getAttribLocation(lineProg, 'aPos');
    const aCol = gl.getAttribLocation(lineProg, 'aCol');
    gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(aCol); gl.vertexAttribPointer(aCol, 4, gl.FLOAT, false, 28, 12);
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, 'uVP'), false, vp);
    gl.drawArrays(gl.LINES, 0, count);
  }
  function drawGizmo(basis) {
    gctx.clearRect(0, 0, 156, 156);
    const cx = 78, cy = 78, rad = 46;
    const axes = [
      { l: 'X', v: [1,0,0], col: '#e5484d' },
      { l: 'Y', v: [0,1,0], col: '#3b82f6' },
      { l: 'Z', v: [0,0,1], col: '#46a758' },
    ].map(a => ({ ...a, x: cx + v3Dot(a.v, basis.x)*rad, y: cy - v3Dot(a.v, basis.y)*rad, z: v3Dot(a.v, basis.z) }))
     .sort((a, b) => a.z - b.z);
    gctx.beginPath(); gctx.arc(cx, cy, 58, 0, Math.PI * 2); gctx.fillStyle = 'rgba(20,21,24,0.34)'; gctx.fill();
    for (const a of axes) {
      gctx.beginPath(); gctx.moveTo(cx, cy); gctx.lineTo(a.x, a.y); gctx.strokeStyle = a.col; gctx.lineWidth = 3; gctx.stroke();
      gctx.beginPath(); gctx.arc(a.x, a.y, 13, 0, Math.PI * 2); gctx.fillStyle = a.col; gctx.fill();
      gctx.fillStyle = '#111'; gctx.font = 'bold 13px sans-serif'; gctx.textAlign = 'center'; gctx.textBaseline = 'middle';
      gctx.fillText(a.l, a.x, a.y + 0.5);
    }
  }
  function render(ts) {
    if (!api.open || !gl) return;
    rafId = requestAnimationFrame(render);
    const dt = Math.min(0.05, (ts - (lastTs || ts)) / 1000);
    lastTs = ts;
    resize();
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const eye = [cam.target[0] + cam.dist*cp*Math.sin(cam.yaw), cam.target[1] + cam.dist*sp, cam.target[2] + cam.dist*cp*Math.cos(cam.yaw)];
    const proj = m4Persp(0.76, canvas.width / Math.max(1, canvas.height), 0.1, 60.0);
    const view = m4LookAt(eye, cam.target, [0, 1, 0]);
    const vp = m4Mul(proj, view.m);
    drawGizmo(view);
    gl.useProgram(meshProg);
    gl.uniform3f(gl.getUniformLocation(meshProg, 'uCamPos'), eye[0], eye[1], eye[2]);
    drawLines(geoGrid.buf, geoGrid.count, vp);
    const f = latestFrame;
    if (!f) return;

    const lerp = Math.min(1, dt * 16);
    const bodyMap = new Map();
    for (const b of (f.bodies || [])) {
      let sp0 = smoothPos.get(b.id);
      if (!sp0) sp0 = [...b.pos];
      else { sp0[0] += (b.pos[0]-sp0[0])*lerp; sp0[1] += (b.pos[1]-sp0[1])*lerp; sp0[2] += (b.pos[2]-sp0[2])*lerp; }
      smoothPos.set(b.id, sp0);
      bodyMap.set(b.id, { b, p: sp0 });
    }
    if (f.arm && f.arm.pos) {
      for (let k = 0; k < 3; k++) {
        smoothArm[k] += (f.arm.pos[k] - smoothArm[k]) * lerp;
        if (f.arm.beam_target) smoothBeamTarget[k] += (f.arm.beam_target[k] - smoothBeamTarget[k]) * lerp;
      }
    }
    const dynLines = [];
    const addL = (p1, p2, col) => dynLines.push(p1[0],p1[1],p1[2],...col, p2[0],p2[1],p2[2],...col);
    const fld = f.fields || {};
    if (fld.saw_active) {
      const k = fld.saw_freq || 3.14, ph = fld.saw_phase || 0, N = 18, span = 1.05, y0 = 0.265;
      for (let i = 0; i <= N; i++) {
        const u = -span + (2 * span * i) / N;
        for (let j = 0; j < N; j++) {
          const v0 = -span + (2 * span * j) / N, v1 = -span + (2 * span * (j + 1)) / N;
          const h0 = 0.042 * Math.cos(2*k*u + ph) * Math.cos(2*k*v0 + ph);
          const h1 = 0.042 * Math.cos(2*k*u + ph) * Math.cos(2*k*v1 + ph);
          const glowA = 0.25 + 0.45 * Math.abs(h0 / 0.042);
          addL([u, y0 + h0, v0], [u, y0 + h1, v1], [0.22, 0.85, 0.96, glowA]);
          const hx0 = 0.042 * Math.cos(2*k*v0 + ph) * Math.cos(2*k*u + ph);
          const hx1 = 0.042 * Math.cos(2*k*v1 + ph) * Math.cos(2*k*u + ph);
          addL([v0, y0 + hx0, u], [v1, y0 + hx1, u], [0.22, 0.85, 0.96, glowA]);
        }
      }
    }
    if (fld.magnetic_b && Math.hypot(...fld.magnetic_b) > 0.05) {
      const bdir = v3Norm(fld.magnetic_b);
      for (let gx = -1; gx <= 1; gx++) for (let gz = -1; gz <= 1; gz++) {
        const base = [gx * 0.75, 0.35, gz * 0.75];
        addL(base, [base[0]+bdir[0]*0.7, base[1]+bdir[1]*0.7, base[2]+bdir[2]*0.7], [0.68, 0.45, 1.0, 0.48]);
      }
    }
    if (smoothPos.size > bodyMap.size + 4) {
      for (const id of smoothPos.keys()) { if (!bodyMap.has(id)) smoothPos.delete(id); }
    }
    if ((fld.dipole_strength || 0) > 0.05 || (fld.morph_target && fld.morph_target !== 'none')) {
      const dynItems = [];
      for (const it of bodyMap.values()) { if (!it.b.fixed) dynItems.push(it); }
      for (let i = 0; i < dynItems.length; i++) {
        const pi = dynItems[i].p;
        for (let j = i + 1; j < dynItems.length; j++) {
          const pj = dynItems[j].p;
          const d = Math.hypot(pi[0]-pj[0], pi[1]-pj[1], pi[2]-pj[2]);
          if (d < 0.42) addL(pi, pj, [0.48, 0.78, 1.0, 0.25 + 0.65 * (1 - d / 0.42)]);
        }
      }
    }
    for (const sp of (f.springs || [])) {
      const a = bodyMap.get(sp.a), b = bodyMap.get(sp.b);
      if (a && b) addL(a.p, b.p, [0.95, 0.82, 0.38, 0.95]);
    }
    if (dynLines.length > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, geoDynLineBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dynLines), gl.DYNAMIC_DRAW);
      drawLines(geoDynLineBuf, dynLines.length / 7, vp);
    }

    const opaque = [], trans = [];
    for (const item of bodyMap.values()) {
      if (item.b.alpha < 0.95 || item.b.shape === 'fluid') trans.push(item); else opaque.push(item);
    }
    const pickGeo = (shape) => shape === 'sphere' ? geoSphere : (shape === 'cylinder' || shape === 'coil' || shape === 'laser') ? geoCyl : geoBox;
    const renderBody = ({ b, p }) => {
      const heatRatio = Math.max(0, (b.temp_k - 360) / Math.max(80, b.max_temp_k - 360));
      const pulse = b.overheated ? (0.72 + 0.28 * Math.sin(ts * 0.014)) : Math.min(1, heatRatio);
      drawMesh(pickGeo(b.shape), vp, m4TRS(p, b.size), b.size, b.color, b.alpha, b.glow, b.overheated ? pulse : heatRatio * 0.7);
    };
    for (const it of opaque) renderBody(it);

    const anchorTop = [0.0, 3.05, -1.75];
    const elbow = [(anchorTop[0]+smoothArm[0])*0.5, Math.max(anchorTop[1],smoothArm[1])+0.32, (anchorTop[2]+smoothArm[2])*0.5-0.28];
    const seg1 = m4Segment(anchorTop, elbow, 0.055), seg2 = m4Segment(elbow, smoothArm, 0.042);
    drawMesh(geoCyl, vp, m4TRS(anchorTop, [0.22,0.12,0.22]), [0.22,0.12,0.22], [0.28,0.31,0.36], 1.0, 0.05, 0);
    if (seg1) drawMesh(geoCyl, vp, seg1.m, seg1.scale, [0.34,0.38,0.44], 1.0, 0.08, 0);
    drawMesh(geoSphere, vp, m4TRS(elbow, [0.13,0.13,0.13]), [0.13,0.13,0.13], [0.22,0.72,0.88], 1.0, 0.35, 0);
    if (seg2) drawMesh(geoCyl, vp, seg2.m, seg2.scale, [0.42,0.46,0.52], 1.0, 0.1, 0);
    drawMesh(geoSphere, vp, m4TRS(smoothArm, [0.16,0.16,0.16]), [0.16,0.16,0.16], [0.22,0.92,0.78], 1.0, 0.95, 0);
    drawMesh(geoRing, vp, m4TRS(smoothArm, [0.28,0.28,0.28], ts * 0.0018), [0.28,0.28,0.28], [0.30,0.78,1.0], 0.95, 0.75, 0);

    gl.depthMask(false);
    for (const { b, p } of opaque) {
      if (!b.fixed && p[1] > 0.05) {
        const s = b.size[0] * 1.15;
        drawMesh(geoCyl, vp, m4TRS([p[0],0.005,p[2]], [s,0.004,s]), [s,0.004,s], [0.02,0.02,0.03], 0.38, 0, 0);
      }
    }
    if (f.arm && f.arm.beam_active && !fld.laser_active) {
      const bm = m4Segment(smoothArm, smoothBeamTarget, 0.018);
      if (bm) drawMesh(geoCyl, vp, bm.m, bm.scale, [0.28,0.92,0.98], 0.42, 1.2, 0);
    }
    if (fld.laser_active && fld.laser_origin && fld.laser_target) {
      const core = m4Segment(fld.laser_origin, fld.laser_target, 0.024);
      const halo = m4Segment(fld.laser_origin, fld.laser_target, 0.068);
      if (core) drawMesh(geoCyl, vp, core.m, core.scale, [1.0,0.88,0.82], 0.92, 1.5, 0.6);
      if (halo) drawMesh(geoCyl, vp, halo.m, halo.scale, [1.0,0.20,0.12], 0.34, 1.4, 0.9);
      const hs = 0.14 + 0.04 * Math.sin(ts * 0.02);
      drawMesh(geoSphere, vp, m4TRS(fld.laser_target, [hs,hs,hs]), [hs,hs,hs], [1.0,0.45,0.12], 0.65, 1.5, 1.0);
    }
    for (const it of trans) renderBody(it);
    gl.depthMask(true);
  }
  function updateHud(f) {
    if (!f) return;
    if (vpTitle) vpTitle.textContent = f.title || '3D Физический верстак';
    if (vpAction) vpAction.textContent = (f.arm && f.arm.action_note) ? f.arm.action_note : 'Наблюдение за стендом';
    const m = f.metrics || {}, fld = f.fields || {}, tags = [];
    if (fld.saw_active) tags.push('SAW');
    if (fld.laser_active) tags.push(`Лазер ${Math.round(fld.laser_power_w || 0)} Вт`);
    if (fld.magnetic_b && Math.hypot(...fld.magnetic_b) > 0.05) tags.push('B-поле');
    if (fld.morph_target && fld.morph_target !== 'none') tags.push(`Материя: ${fld.morph_target}`);
    else if ((fld.dipole_strength || 0) > 0.05) tags.push('Диполи');
    if (fld.env_name) tags.push(fld.env_name);
    const overHtml = (m.overheated_count || 0) > 0 ? ` | <span class="warn">ПЕРЕГРЕВ: ${m.overheated_count}</span>` : '';
    if (vpStats) vpStats.innerHTML = `Тел: ${m.total_bodies ?? 0} | T: ${Math.round(m.max_temp_k || 300)} K | Стабильность: ${Math.round((m.trap_stability ?? 1) * 100)}%${overHtml}${tags.length ? ' · ' + escapeH(tags.join(' · ')) : ''}`;
  }
  function connectLabStream() {
    if (labSource) { try { labSource.close(); } catch {} }
    labSource = new EventSource('/api/lab-stream');
    labSource.addEventListener('lab', (ev) => {
      if (!api.open || !getServerAlive()) return;
      try { latestFrame = JSON.parse(ev.data); updateHud(latestFrame); } catch {}
    });
  }

  let dragMode = null, lastX = 0, lastY = 0;
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('mousedown', (e) => { dragMode = (e.button === 2 || e.shiftKey) ? 'pan' : 'orbit'; lastX = e.clientX; lastY = e.clientY; });
  window.addEventListener('mousemove', (e) => {
    if (!dragMode || !api.open) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    if (dragMode === 'orbit') { cam.yaw -= dx * 0.008; cam.pitch = Math.max(-1.25, Math.min(1.42, cam.pitch + dy * 0.008)); }
    else {
      const sp = cam.dist * 0.0018, rx = Math.cos(cam.yaw), rz = -Math.sin(cam.yaw);
      cam.target[0] -= dx * sp * rx; cam.target[2] -= dx * sp * rz; cam.target[1] += dy * sp;
    }
  });
  window.addEventListener('mouseup', () => { dragMode = null; });
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); cam.dist = Math.max(1.8, Math.min(14.0, cam.dist * (1 + Math.sign(e.deltaY) * 0.1))); }, { passive: false });
  canvas.addEventListener('dblclick', resetCam);
  document.getElementById('vpResetBtn')?.addEventListener('click', resetCam);
  document.getElementById('vpFullBtn')?.addEventListener('click', () => { pane.classList.toggle('fullscreen'); setTimeout(resize, 40); });
  document.getElementById('vpCloseBtn')?.addEventListener('click', () => api.closePane());

  const api = {
    open: false,
    openPane() {
      if (api.open) return;
      api.open = true;
      pane.classList.add('open');
      if (btnToggle) { btnToggle.classList.add('active'); btnToggle.classList.remove('pulse'); }
      if (!initGL()) return;
      connectLabStream();
      fetch('/api/lab').then(r => r.json()).then(d => { latestFrame = d; updateHud(d); }).catch(() => {});
      lastTs = performance.now();
      setTimeout(resize, 30);
      rafId = requestAnimationFrame(render);
    },
    closePane() {
      api.open = false;
      pane.classList.remove('open', 'fullscreen');
      if (btnToggle) btnToggle.classList.remove('active');
      if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
      if (labSource) { try { labSource.close(); } catch {} labSource = null; }
    },
    pulse() { if (!api.open && btnToggle) btnToggle.classList.add('pulse'); },
    resize
  };
  return api;
};