"use strict";

(() => {
  const PAD = 24;

  const VERTEX = `#version 300 es
in vec2 aPosition;
void main() {
  gl_Position = vec4(aPosition, 0.0, 1.0);
}`;

  const FRAGMENT = `#version 300 es
precision highp float;
uniform vec2 uCenter;
uniform vec2 uHalf;
uniform float uRadius;
uniform float uPx;
uniform float uSpot;
uniform vec2 uEntry;
uniform vec3 uLineColor;
uniform vec3 uBaseColor;
uniform float uIntensity;
uniform vec2 uWindow;
uniform float uThickness;
uniform float uGlow;
out vec4 outColor;

float roundedBox(vec2 p, vec2 b, float r) {
  vec2 q = abs(p) - b + r;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

float loopPosition(vec2 p, vec2 b, float r) {
  vec2 inner = b - r;
  float arc = 1.5707963 * r;
  float quarter = inner.x + inner.y + arc;
  vec2 a = abs(p);
  vec2 q = a - inner;
  float s = q.x > 0.0 && q.y > 0.0
    ? inner.y + atan(q.y, q.x) * r
    : (q.x > q.y ? min(a.y, inner.y) : inner.y + arc + inner.x - min(a.x, inner.x));
  if (p.x < 0.0) s = p.y >= 0.0 ? 2.0 * quarter - s : 2.0 * quarter + s;
  else if (p.y < 0.0) s = 4.0 * quarter - s;
  return s / max(4.0 * quarter, 0.0001);
}

float lobe(float position, float center) {
  float gap = abs(fract(position - center + 0.5) - 0.5);
  return 1.0 - smoothstep(uWindow.x, uWindow.x + uWindow.y, gap);
}

void main() {
  vec2 p = gl_FragCoord.xy - uCenter;
  float d = roundedBox(p, uHalf, uRadius);
  float position = loopPosition(p, uHalf, uRadius);
  float key = lobe(position, uSpot);
  float back = lobe(position, uSpot + 0.5);
  float streak = key + back * 0.45;
  float width = max(uThickness * uPx * mix(1.0, max(key, back), 0.6), 0.35);
  float band = smoothstep(-width - 0.6, -width + 0.6, d) * (1.0 - smoothstep(-0.6, 0.6, d));
  float hair = smoothstep(-uPx - 0.6, -uPx + 0.6, d) * (1.0 - smoothstep(-0.6, 0.6, d));
  float inside = 1.0 - smoothstep(-0.6, 0.6, d);
  vec2 pool = (p - uEntry) / (uHalf.y * vec2(1.6, 1.1));
  float glow = streak * 0.2 * exp(-abs(d + width * 0.5) / (5.0 * uPx)) + inside * 0.08 * exp(-dot(pool, pool));
  float light = clamp((band * streak + glow * uGlow) * uIntensity, 0.0, 1.0);
  vec4 base = vec4(uBaseColor, 1.0) * hair * 0.6;
  outColor = vec4(uLineColor, 1.0) * light + base * (1.0 - light);
}`;

  const UNIFORMS = [
    "uCenter",
    "uHalf",
    "uRadius",
    "uPx",
    "uSpot",
    "uEntry",
    "uLineColor",
    "uBaseColor",
    "uIntensity",
    "uWindow",
    "uThickness",
    "uGlow",
  ];

  const wrap = (v) => v - Math.floor(v);

  const loopPosition = (x, y, halfX, halfY, r) => {
    const innerX = halfX - r;
    const innerY = halfY - r;
    const arc = (Math.PI / 2) * r;
    const quarter = innerX + innerY + arc;
    const ax = Math.abs(x);
    const ay = Math.abs(y);
    const qx = ax - innerX;
    const qy = ay - innerY;
    let s;
    if (qx > 0 && qy > 0) s = innerY + Math.atan2(qy, qx) * r;
    else if (qx > qy) s = Math.min(ay, innerY);
    else s = innerY + arc + innerX - Math.min(ax, innerX);
    if (x < 0) s = y >= 0 ? 2 * quarter - s : 2 * quarter + s;
    else if (y < 0) s = 4 * quarter - s;
    return wrap(s / Math.max(4 * quarter, 0.0001));
  };

  const rimPoint = (position, halfX, halfY, r) => {
    const innerX = halfX - r;
    const innerY = halfY - r;
    const arc = (Math.PI / 2) * r;
    const quarter = innerX + innerY + arc;
    let s = wrap(position) * 4 * quarter;
    let signX = 1;
    let signY = 1;
    if (s > 3 * quarter) {
      s = 4 * quarter - s;
      signY = -1;
    } else if (s > 2 * quarter) {
      s -= 2 * quarter;
      signX = -1;
      signY = -1;
    } else if (s > quarter) {
      s = 2 * quarter - s;
      signX = -1;
    }
    let x = innerX - (s - innerY - arc);
    let y = halfY;
    if (s <= innerY) {
      x = halfX;
      y = s;
    } else if (s <= innerY + arc) {
      const angle = (s - innerY) / Math.max(r, 0.0001);
      x = innerX + Math.cos(angle) * r;
      y = innerY + Math.sin(angle) * r;
    }
    return [x * signX, y * signY];
  };

  const compile = (gl, type, source) => {
    const shader = gl.createShader(type);
    if (!shader) return null;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (gl.getShaderParameter(shader, gl.COMPILE_STATUS)) return shader;
    gl.deleteShader(shader);
    return null;
  };

  const link = (gl) => {
    const vertex = compile(gl, gl.VERTEX_SHADER, VERTEX);
    const fragment = compile(gl, gl.FRAGMENT_SHADER, FRAGMENT);
    const program = gl.createProgram();
    if (!vertex || !fragment || !program) return null;
    gl.attachShader(program, vertex);
    gl.attachShader(program, fragment);
    gl.bindAttribLocation(program, 0, "aPosition");
    gl.linkProgram(program);
    gl.deleteShader(vertex);
    gl.deleteShader(fragment);
    if (gl.getProgramParameter(program, gl.LINK_STATUS)) return program;
    gl.deleteProgram(program);
    return null;
  };

  const isDarkTheme = () => {
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta?.content === "dark") return true;
    if (meta?.content === "light") return false;
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
  };

  const getThemePalette = () => {
    if (isDarkTheme()) {
      return {
        lineColor: "#FF806A",
        baseColor: "#A52E36",
        idleIntensity: 0.62,
        hoverIntensity: 0.95,
        glow: 0.9,
      };
    }
    return {
      lineColor: "#E25454",
      baseColor: "#FFB29D",
      idleIntensity: 0.52,
      hoverIntensity: 0.85,
      glow: 0.55,
    };
  };

  const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  const colorCache = new Map();
  const toRgb = (value) => {
    if (colorCache.has(value)) return colorCache.get(value);
    let rgb = [1, 0.5, 0.42];
    if (probe) {
      probe.clearRect(0, 0, 1, 1);
      probe.fillStyle = "#000000";
      probe.fillStyle = value;
      probe.fillRect(0, 0, 1, 1);
      const [r, g, b] = probe.getImageData(0, 0, 1, 1).data;
      rgb = [r / 255, g / 255, b / 255];
    }
    colorCache.set(value, rgb);
    return rgb;
  };

  function attachSpecularCard(card) {
    const canvas = document.createElement("canvas");
    canvas.className = "specular-card__light";
    canvas.setAttribute("aria-hidden", "true");
    card.prepend(canvas);

    const gl = canvas.getContext("webgl2", {
      alpha: true,
      premultipliedAlpha: true,
      antialias: false,
      depth: false,
      stencil: false,
    });
    if (!gl) {
      canvas.remove();
      return;
    }

    const program = link(gl);
    if (!program) {
      canvas.remove();
      return;
    }

    const uniforms = {};
    for (const name of UNIFORMS) uniforms[name] = gl.getUniformLocation(program, name);

    const buffer = gl.createBuffer();
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
    const view = { width: 1, height: 1, ratio: 1 };
    const state = { level: 0.62, hovered: false };
    let raf = 0;
    let last = 0;
    let visible = true;

    const getRadius = () => {
      const parsed = parseFloat(getComputedStyle(card).borderTopLeftRadius) || 10;
      return Math.min(parsed, view.width / 2, view.height / 2);
    };

    const restSpot = () => {
      const r = getRadius();
      const inset = r * (1 - Math.SQRT1_2);
      return loopPosition(
        inset - view.width / 2,
        view.height / 2 - inset,
        view.width / 2,
        view.height / 2,
        r
      );
    };

    const draw = () => {
      const palette = getThemePalette();
      const { width, height } = view;
      const scaleX = canvas.width / (width + PAD * 2);
      const scaleY = canvas.height / (height + PAD * 2);
      const r = getRadius();
      const spot = restSpot();
      const [rimX, rimY] = rimPoint(spot, width / 2, height / 2, r);
      const pull =
        1 - Math.min(0.35 * (height / 2), Math.hypot(rimX, rimY)) / Math.max(Math.hypot(rimX, rimY), 0.0001);

      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(program);
      gl.uniform2f(uniforms.uCenter, (PAD + width / 2) * scaleX, (PAD + height / 2) * scaleY);
      gl.uniform2f(uniforms.uHalf, (width / 2) * scaleX, (height / 2) * scaleY);
      gl.uniform1f(uniforms.uRadius, r * scaleX);
      gl.uniform1f(uniforms.uPx, view.ratio);
      gl.uniform1f(uniforms.uSpot, spot);
      gl.uniform2f(uniforms.uEntry, rimX * pull * scaleX, rimY * pull * scaleY);
      gl.uniform3fv(uniforms.uLineColor, toRgb(palette.lineColor));
      gl.uniform3fv(uniforms.uBaseColor, toRgb(palette.baseColor));
      gl.uniform1f(uniforms.uIntensity, state.level);
      gl.uniform2f(uniforms.uWindow, 14 / 360, 42 / 360);
      gl.uniform1f(uniforms.uThickness, 1.35);
      gl.uniform1f(uniforms.uGlow, palette.glow);
      gl.bindVertexArray(vao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
    };

    const frame = (now) => {
      raf = 0;
      if (!visible) return;
      const palette = getThemePalette();
      const target = state.hovered ? palette.hoverIntensity : palette.idleIntensity;
      const dt = last ? Math.min(0.05, (now - last) / 1000) : 1 / 60;
      last = now;
      if (reduceMotion) {
        state.level = target;
        draw();
        last = 0;
        return;
      }
      state.level += (target - state.level) * (1 - Math.exp(-dt * 8));
      draw();
      if (Math.abs(target - state.level) > 0.002) {
        raf = requestAnimationFrame(frame);
      } else {
        state.level = target;
        draw();
        last = 0;
      }
    };

    const wake = () => {
      if (!raf && visible) raf = requestAnimationFrame(frame);
    };

    const measure = (entry) => {
      const box = entry?.borderBoxSize?.[0];
      view.width = Math.max(1, box ? box.inlineSize : card.offsetWidth);
      view.height = Math.max(1, box ? box.blockSize : card.offsetHeight);
      view.ratio = Math.min(window.devicePixelRatio || 1, 3);
      canvas.width = Math.max(1, Math.round((view.width + PAD * 2) * view.ratio));
      canvas.height = Math.max(1, Math.round((view.height + PAD * 2) * view.ratio));
      draw();
    };

    card.addEventListener("pointerenter", () => {
      state.hovered = true;
      wake();
    });
    card.addEventListener("pointerleave", () => {
      state.hovered = false;
      wake();
    });

    new ResizeObserver((entries) => measure(entries[entries.length - 1])).observe(card);
    new IntersectionObserver((entries) => {
      visible = entries.some((entry) => entry.isIntersecting);
      if (visible) wake();
    }).observe(card);

    return wake;
  }

  function initSpecularCards() {
    const cards = document.querySelectorAll(".panel[data-specular='true']");
    if (!cards.length) return;
    const wakes = [];
    for (const card of cards) {
      const wake = attachSpecularCard(card);
      if (wake) wakes.push(wake);
    }

    const refreshAll = () => {
      for (const wake of wakes) wake();
    };

    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) {
      new MutationObserver(refreshAll).observe(meta, { attributes: true, attributeFilter: ["content"] });
    }
    window.matchMedia?.("(prefers-color-scheme: dark)").addEventListener("change", refreshAll);
  }

  initSpecularCards();
})();
