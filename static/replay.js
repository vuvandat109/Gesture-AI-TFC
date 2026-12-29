'use strict';
window.gestureReplay = (() => {
  const canvas = document.getElementById('signalReplay');
  const art = document.getElementById('gestureArt');
  const icon = document.getElementById('gestureImage');
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const colors = ['#386bc9', '#168566', '#b36521'];
  const directions = {up:[0,-10], down:[0,10], left:[-10,0], right:[10,0]};
  let frame, motion, signal, key;

  function stop() {
    cancelAnimationFrame(frame);
    motion?.cancel();
    canvas.hidden = true;
  }
  function clear() {
    stop();
    signal = null;
    for (const attr of ['role','tabindex','aria-label','title']) art.removeAttribute(attr);
  }

  function draw(fraction) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (w < 140 || h < 54) return;
    const ctx = canvas.getContext('2d');
    const ratio = Math.min(devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w*ratio) || canvas.height !== Math.round(h*ratio)) {
      canvas.width = Math.round(w*ratio);
      canvas.height = Math.round(h*ratio);
    }
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,w,h);
    const n = signal[0].length, last = Math.floor(fraction*(n-1));
    const x = i => 4 + i*(w-8)/(n-1);
    const compact = h < 100;
    const groups = compact ? [fraction < .5 ? 0 : 1] : [0,1];
    const band = Math.min(88, h / groups.length);
    const cursor = compact ? Math.min(1, fraction*2-groups[0]) : fraction;
    const end = compact ? Math.floor(cursor*(n-1)) : last;
    ctx.font = '600 11px system-ui';
    groups.forEach((group, slot) => {
      const top = (h-band*groups.length)/2 + slot*band;
      const mid = top + band/2 + 8;
      ctx.fillStyle = '#486384';
      ctx.fillText(group ? 'Con quay' : 'Gia tốc', 4, top+13);
      ctx.fillText((end+1)+' / '+n, w-58, top+13);
      ctx.fillStyle = '#dce6f1';
      ctx.fillRect(4,mid,w-8,1);
      const axes = signal.slice(group*3,group*3+3);
      const peak = Math.max(.001,...axes.flat().map(Math.abs));
      axes.forEach((axis,c) => {
        ctx.strokeStyle = ctx.fillStyle = colors[c];
        ctx.fillText('XYZ'[c], 71+c*16, top+13);
        const y = i => mid-axis[i]/peak*(band/2-14);
        ctx.lineWidth = 1.35;
        ctx.beginPath();
        for (let i=0;i<=end;i++) ctx.lineTo(x(i),y(i));
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(x(end),y(end),2.4,0,2*Math.PI);
        ctx.fill();
      });
    });
  }

  function play() {
    if (!signal) return;
    stop();
    canvas.hidden = false;
    if (reduce.matches) { draw(1); return; }
    const [dx,dy] = directions[key] || [0,0];
    const points = key === 'circle'
      ? [[0,0],[8,0],[6,6],[0,8],[-6,6],[-8,0],[-6,-6],[0,-8],[6,-6],[8,0],[0,0]]
      : [[0,0],[-dx*.6,-dy*.6],[dx,dy],[dx,dy],[0,0]];
    motion = icon.animate(points.map(([x,y]) => ({
      transform: 'translate('+x+'%, '+y+'%) scale(.84)'
    })), {duration:1450, iterations:2, easing:'ease-in-out'});
    const start = performance.now();
    function tick(now) {
      const elapsed = Math.max(0,now-start);
      if (elapsed >= 4700) { stop(); return; }
      draw(Math.min(1,elapsed/3400));
      frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
  }
  function toggle() { if (canvas.hidden) play(); else stop(); }
  art.addEventListener('click',toggle);
  art.addEventListener('keydown',event => {
    if (signal && ['Enter',' '].includes(event.key)) { event.preventDefault(); toggle(); }
  });
  function show(gesture, data) {
    if (!Array.isArray(data) || data.length !== 6 ||
        !data.every(a => Array.isArray(a) && a.length === 178 && a.every(Number.isFinite))) return;
    signal = data;
    key = gesture;
    art.setAttribute('role','button');
    art.tabIndex = 0;
    art.title = 'Phát lại hoặc dừng tín hiệu cảm biến';
    art.setAttribute('aria-label',icon.alt+'. '+art.title);
    if (!reduce.matches) play();
  }
  return {show,clear};
})();
