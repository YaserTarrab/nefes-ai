/* Parçacık sahnesi: nefes alan akciğer -> röntgen -> 3B ısı kabartması.
   Koordinatlar CSS pikselidir; z = 0 düzlemi ekranla birebir çakışır. */
const Particles = (() => {
  const COLS = 340, ROWS = 236, N = COLS * ROWS, CAMERA = 1500;
  const canvas = document.getElementById("gl"), gl = canvas.getContext("webgl2", {alpha: true, antialias: false, premultipliedAlpha: true});
  const calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
  const s = {morph: 0, lift: 0, alpha: 1, rx: 0, ry: 0, scan: 0}, goal = {...s};
  const off = {ok: false, s, goal, image() {}, heat() {}, frame() {}};   // WebGL2 yoksa düz görünüm kullanılır
  if (!gl) return off;

  const VS = `#version 300 es
  in vec3 aLung; in vec2 aUv; in vec2 aRnd;
  uniform vec2 uView; uniform vec4 uRect; uniform vec3 uLung; uniform float uTime,uMorph,uLift,uAlpha,uDpr,uScan,uCam,uInvert; uniform vec2 uTilt;
  uniform sampler2D uImg,uHeat; out vec4 vCol;
  mat3 rx(float a){float c=cos(a),s=sin(a);return mat3(1,0,0, 0,c,s, 0,-s,c);}
  mat3 ry(float a){float c=cos(a),s=sin(a);return mat3(c,0,-s, 0,1,0, s,0,c);}
  vec3 ramp(float v){return v<.5?mix(vec3(.22,.32,1.),vec3(1.,.42,.2),v*2.):mix(vec3(1.,.42,.2),vec3(1.,.9,.5),v*2.-1.);}
  void main(){
    float breath=sin(uTime*1.25);
    vec3 l=aLung; l.xz*=1.+.055*breath; l.y*=1.+.03*breath; l+=.012*sin(uTime*.7+aRnd.x*40.+l.yzx*5.);
    l=ry(sin(uTime*.22)*.42)*l; vec3 a=vec3(uLung.xy,0.)+l*uLung.z;
    float lum=texture(uImg,aUv).r; lum=mix(lum,1.-lum,uInvert); float h=texture(uHeat,aUv).r;
    vec3 b=vec3((aUv-.5)*uRect.zw,h*uLift*uRect.w*.34); b=rx(uTilt.x)*ry(uTilt.y)*b; b.xy+=uRect.xy;
    float d=aRnd.x*.45, m=smoothstep(d,d+.55,uMorph), fly=sin(m*3.14159);
    vec3 p=mix(a,b,m); float w=aRnd.y*6.283+m*4.; p+=fly*vec3(cos(w)*90.,sin(w)*70.,(aRnd.x-.3)*520.);
    float k=uCam/(uCam-p.z);
    vec2 c=(p.xy-uView*.5)*k; gl_Position=vec4(c.x/uView.x*2.,-c.y/uView.y*2.,0.,1.);
    float dim=1.-.52*uLift; float cell=max(uRect.z/${COLS}.,uRect.w/${ROWS}.);
    gl_PointSize=uDpr*k*mix(.9+aRnd.y*1.5,cell*(1.12-.22*uLift),m);
    float glow=clamp(uLung.z/280.,.38,1.);   // Küçük ekranda parçacıklar üst üste binip parlamasın
    vec3 lc=mix(vec3(.38,.62,1.),vec3(.93,.97,1.),pow(aRnd.y,2.))*(.2+.5*aRnd.y+.12*breath)*glow;
    float line=uScan>0.?exp(-pow((aUv.y-fract(uTime*.42)*1.3+.15)*16.,2.)):0.;
    vec3 ic=vec3(.93,.97,1.)*pow(lum,1.15+.7*uLift)*.95*dim; ic=mix(ic,ramp(h)*(.2+.5*lum),uLift*smoothstep(.08,.5,h)); ic+=line*vec3(.35,.6,1.)*(.3+lum);
    vCol=vec4(mix(lc,ic,m)+fly*vec3(.05,.1,.25),1.)*uAlpha;
  }`;
  const FS = `#version 300 es
  precision highp float; in vec4 vCol; uniform float uMorph; out vec4 o;
  void main(){vec2 q=gl_PointCoord-.5; float r=dot(q,q)*4.; float a=uMorph>.97?1.:smoothstep(1.,.3,r); vec3 c=vCol.rgb*a; o=vec4(c,max(c.r,max(c.g,c.b)));}`;
  const prog = gl.createProgram();
  for (const [t, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
    const sh = gl.createShader(t); gl.shaderSource(sh, src); gl.compileShader(sh);
    gl.attachShader(prog, sh);
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { console.error("Parçacık sahnesi başlatılamadı:", gl.getProgramInfoLog(prog)); return off; }
  gl.useProgram(prog);
  const U = new Proxy({}, {get: (c, n) => c[n] ??= gl.getUniformLocation(prog, n)});

  /* Akciğer: soluk borusu, dallanan bronşlar ve dış yüzey */
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const radius = t => {                        // Yuvarlak tepe, geniş taban
    const dome = t < .6 ? Math.sqrt(1 - (1 - t / .6) ** 2) : 1 - .1 * ((t - .6) / .4) ** 2;
    return dome * (.66 + .36 * t) * (t > .93 ? Math.sqrt(Math.max(0, 1 - ((t - .93) / .07) ** 2)) : 1);
  };
  function lobe(side, t, a, f) {
    const r = radius(t) * f, out = Math.cos(a); let x = out * .47 * r;
    if (out < 0) x *= side > 0 && t > .45 ? .5 : .74;     // Mediastinum ve kalp boşluğu
    const base = Math.max(0, (t - .62) / .38) ** 1.6;     // Diyafram: iç taraf yukarıda
    return [side * (.56 + x), -.98 + t * 1.86 - base * .34 * (1 - (out * f + 1) / 2) + base * .1 * out * f, Math.sin(a) * .4 * r];
  }
  const lines = [], add = (p, q, w) => lines.push([p, q, w, Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) * (w * 30 + .7)]);
  add([0, -1.36, 0], [0, -.62, 0], .05); lines[0][3] *= 2.4;
  for (const side of [-1, 1]) {
    const hub = [side * .3, -.32, 0]; add([0, -.62, 0], hub, .038); lines[lines.length - 1][3] *= 2;
    for (let i = 0; i < 10; i++) {
      const seg = lobe(side, .16 + .76 * (i + rnd() * .6) / 10, rnd() * 6.283, .58); add(hub, seg, .017);
      for (let j = 0; j < 7; j++) {
        const e = lobe(side, .06 + .9 * rnd(), rnd() * 6.283, .82), sub = seg.map((v, k) => v + (e[k] - v) * .56); add(seg, sub, .009);
        for (let n = 0; n < 6; n++) { const f = lobe(side, .04 + .93 * rnd(), rnd() * 6.283, .97); add(sub, sub.map((v, k) => v + (f[k] - v) * .6), .004); }
      }
    }
  }
  const total = lines.reduce((t, l) => t + l[3], 0); let acc = 0; const cum = lines.map(l => acc += l[3] / total);
  const pick = () => { const r = rnd(); let a = 0, b = cum.length - 1; while (a < b) { const m = a + b >> 1; cum[m] < r ? a = m + 1 : b = m; } return lines[a]; };
  const data = new Float32Array(N * 7);
  for (let i = 0; i < N; i++) {
    let p, bright; const u = rnd();
    if (u < .5) { const [a, b, w] = pick(), t = rnd(), g = () => (rnd() + rnd() - 1) * w; p = a.map((v, k) => v + (b[k] - v) * t + g()); bright = .35 + rnd() * .65; }
    else { p = lobe(rnd() < .5 ? -1 : 1, .01 + .98 * rnd(), rnd() * 6.283, u < .86 ? 1 : Math.sqrt(rnd())); bright = rnd() * .42; }
    data.set([...p, ((i % COLS) + .5) / COLS, (Math.floor(i / COLS) + .5) / ROWS, rnd(), bright], i * 7);
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  [["aLung", 3, 0], ["aUv", 2, 12], ["aRnd", 2, 20]].forEach(([n, c, o]) => { const l = gl.getAttribLocation(prog, n); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, c, gl.FLOAT, false, 28, o); });

  function texture(unit) {
    gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(4));
  }
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); texture(0); texture(1);
  gl.uniform1i(U.uImg, 0); gl.uniform1i(U.uHeat, 1); gl.uniform1f(U.uCam, CAMERA);
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);

  let last = 0, clear = false;
  return {
    ok: true, s, goal, calm,
    image(img) {
      const c = document.createElement("canvas"); c.width = COLS; c.height = ROWS;
      const x = c.getContext("2d"); x.imageSmoothingQuality = "high"; x.drawImage(img, 0, 0, COLS, ROWS);
      gl.activeTexture(gl.TEXTURE0); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, c);
    },
    heat(grid, n) { gl.activeTexture(gl.TEXTURE1); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, n, n, 0, gl.RED, gl.UNSIGNED_BYTE, grid || new Uint8Array(n * n)); },
    frame(now, rect, lung, invert) {
      const dt = Math.min(.05, (now - last) / 1000); last = now;
      for (const k in s) {
        if (calm) s[k] = goal[k];
        else if (k === "morph") { const step = dt / 1.7; s.morph += Math.max(-step, Math.min(step, goal.morph - s.morph)); }
        else s[k] += (goal[k] - s[k]) * (1 - Math.exp(-dt * (k === "alpha" ? 5 : 7)));
      }
      if (s.alpha < .01 && goal.alpha === 0) { if (!clear) { gl.clear(gl.COLOR_BUFFER_BIT); clear = true; } return; }
      clear = false;
      const r = Math.min(2, devicePixelRatio || 1), w = innerWidth, h = innerHeight;
      if (canvas.width !== Math.round(w * r) || canvas.height !== Math.round(h * r)) { canvas.width = Math.round(w * r); canvas.height = Math.round(h * r); gl.viewport(0, 0, canvas.width, canvas.height); }
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform2f(U.uView, w, h); gl.uniform4f(U.uRect, ...rect); gl.uniform3f(U.uLung, ...lung);
      gl.uniform1f(U.uTime, calm ? 0 : now / 1000); gl.uniform1f(U.uMorph, s.morph); gl.uniform1f(U.uLift, s.lift); gl.uniform1f(U.uAlpha, s.alpha);
      gl.uniform1f(U.uDpr, r); gl.uniform1f(U.uScan, calm ? 0 : goal.scan); gl.uniform1f(U.uInvert, +invert); gl.uniform2f(U.uTilt, s.rx, s.ry);
      gl.drawArrays(gl.POINTS, 0, N);
    }
  };
})();
