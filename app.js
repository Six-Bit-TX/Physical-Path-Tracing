'use strict';
const $ = id => document.getElementById(id);
const observed = JSON.parse($('observations').textContent);
const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
const numeric = n => n.toLocaleString('en-US');

// Keep every film unloaded until the user plays it. A browser may advertise
// AV1 support yet fail to decode Main 10, so also handle errors during playback.
function bindRecording(video, unavailable) {
  const {src, fallback} = video.dataset;
  let url = fallback && !video.canPlayType('video/mp4; codecs="av01.0.08M.10"') ? fallback : src;
  let request=0;
  function start(seconds) {
    const token=++request;
    if(video.getAttribute('src')!==url) video.src=url;
    video.currentTime=seconds;
    video.play().catch(e=>{
      if(token===request && !video.hidden && e.name!=='AbortError') {
        if(e.name==='NotSupportedError') failed();
        else unavailable();
      }
    });
  }
  function failed() {
    if(video.hidden) return;
    if(!fallback || url===fallback) return unavailable();
    url=fallback;
    start(video.currentTime || 0);
  }
  video.addEventListener('error',failed);
  return start;
}

function bindFilm() {
  const play = $('player'), preview = $('preview');
  const shade = document.querySelector('.shade'), trigger = $('sample');
  let preferAV1 = !!preview.canPlayType('video/mp4; codecs="av01.0.05M.10"');
  function resetPreview() {
    preview.pause();
    preview.hidden = true;
    trigger.textContent = 'Excerpts · 9 s';
  }
  function restore() {
    play.hidden = true;
    play.controls = false;
    shade.hidden = false;
    $('watch').focus({preventScroll:true});
  }
  function unavailable() {
    if (play.hidden) return;
    restore();
    $('film-error').hidden = false;
    play.removeAttribute('src');
    play.load();
  }
  const playFilm=bindRecording(play,unavailable);
  function previewFailed() {
    if (preview.hidden) return;
    if (!preferAV1) return resetPreview();
    preferAV1 = false;
    startPreview();
  }
  function startPreview() {
    const src = preferAV1 ? preview.dataset.av1 : preview.dataset.src;
    if (preview.getAttribute('src')!==src) preview.src=src;
    preview.hidden=false;
    preview.currentTime=0;
    preview.play().catch(e => {
      if (e.name !== 'AbortError' && preview.getAttribute('src')===src) previewFailed();
    });
  }
  trigger.addEventListener('click', () => {
    if (!preview.hidden) return resetPreview();
    trigger.textContent = 'Stop preview';
    preview.loop = !reduced.matches;
    startPreview();
  });
  preview.addEventListener('ended',resetPreview);
  preview.addEventListener('error',previewFailed);
  $('watch').addEventListener('click', () => {
    resetPreview();
    $('film-error').hidden = true;
    shade.hidden = true;
    play.controls = true;
    play.hidden=false;
    playFilm(0);
    play.focus({preventScroll:true});
  });
  play.addEventListener('ended', restore);
  play.addEventListener('keydown', e => {
    if (e.key === 'Escape') {play.pause(); restore();}
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) resetPreview();
  });
}

function lane(id) {
  const data = observed[id];
  const svg = $(id);
  // Distances in metres. One scale for both coordinate axes and both runs.
  const xy = p => [70+5*p[0], 205-5*p[1]];
  const letter = ['A','B','C'];
  const palette = ['pa','pb','pc'];
  const layer = kind => palette.map((c,i) =>
     kind === 'line' ? '<polyline class="trail '+c+'" />' :
     '<g class="orb '+c+'"><circle r="12.5"/><text text-anchor="middle" y="5">'+letter[i]+'</text></g>'
  ).join('');
  svg.innerHTML = '<rect x="0" y="0" width="375" height="475" fill="#f3f6f6"/>' +
    '<path d="M211 0V475 M0 173H375" stroke-width="62" stroke="#fff"/>' +
    '<path d="M211 0V142 M211 204V475 M0 173H180 M242 173H375" stroke-dasharray="8 6" stroke="#bfd1d0" stroke-width="2"/>' +
    '<path d="M168 142v61m86-61v61M181 130h61M181 216h61" stroke="#d8e1e0" stroke-width="10" stroke-dasharray="4 4"/>' +
    '<path fill="#dae6e5" d="M10 10H64V130H10z M75 10H168V64H75z M75 76H168V130H75z M254 10H365V75H254z M254 86H365V130H254z M10 218H99V316H10z M110 218H168V316H110z M10 328H168V382H10z M10 393H168V465H10z M254 218H365V287H254z M254 299H365V390H254z M254 402H365V465H254z"/>' +
    '<rect x="0" y="205" width="375" height="270" fill="#53736f" opacity=".089"/>' +
    '<path d="M0 205H375" stroke="#8d9d9b" stroke-width="1" stroke-dasharray="4 4"/>' +
    '<g text-anchor="middle"><text x="88" y="246">Hidden</text><text x="88" y="265">approach</text>' +
    '<text x="309" y="38">North ↑</text><path d="M284 49v5h50v-5" stroke="#526c67" stroke-width="2" fill="none"/><text x="309" y="70">10 m</text></g>' +
    layer('line') + layer('orb');
  const traces = svg.querySelectorAll('.trail');
  const dots = svg.querySelectorAll('.orb');
  const status = $(id+'-info');
  const paths = letter.map((l,i) =>
    data.points.map(row=>row[i] ? xy(row[i]).map(v=>v.toFixed(2)).join(','):''));
  const marks = Object.values(data.events);
  return function update(t) {
    const row=data.points[t];
    for(let i=0; i<3; i++){
      const pos = row[i];
      dots[i].setAttribute('visibility',pos?'visible':'hidden');
      const pts = paths[i].filter((p,k) => p && k<=t && (k===t || k%10===0 || marks.includes(k)));
      traces[i].setAttribute('points',pts.join(' '));
      if(pos) dots[i].setAttribute('transform','translate('+xy(pos).join(' ')+')');
    }
    let short = 'A heads east';
    if (t >= data.events.BC) short = 'C hits B offscreen';
    if (t >= data.events.query) short = 'PPT recovers the hit';
    if (t >= observed.hit.events.AB) short = (id === 'hit' ? 'A turns north' : 'A continues east');
    if (t === data.events.AB) short = 'B hits A';
    const damage = numeric(row[3])+' detached sites';
    status.innerHTML = '<strong>'+short+'</strong>'+damage;
    svg.setAttribute('aria-label',(id==='hit'?'Original':'Delayed')+' run at '+(t/30).toFixed(2)+' seconds. '+short+'. '+damage+'.');
  };
}

function bindExperiment() {
  const hit=lane('hit'), late=lane('late');
  const slider=$('time'), play=$('toggle');
  let running=false, begin, frame;
  function update(t) {
    slider.value=String(t);
    const label = (t/30).toFixed(2)+' s';
    slider.setAttribute('aria-valuetext',label);
    $('seconds').textContent=label;
    hit(t);
    late(t);
  }
  function state(active){
    running=active;
    play.textContent=active?'Pause':'Play';
    play.setAttribute('aria-label',play.textContent+' crossing');
    if(!active) cancelAnimationFrame(frame);
  }
  function tick(now) {
    const t = Math.max(0,Math.min(900,Math.round((now-begin)*.03)));
    if(+slider.value!==t) update(t);
    if(t===900) state(false);
    else frame=requestAnimationFrame(tick);
  }
  play.addEventListener('click',()=>{
    if(running) return state(false);
    if(+slider.value===900) update(0);
    begin=performance.now()-slider.value/.03;
    state(true);
    frame=requestAnimationFrame(tick);
  });
  slider.addEventListener('input', () => {state(false); update(+slider.value);});
  for(const b of document.querySelectorAll('[data-tick]')){
    b.addEventListener('click',()=>{state(false); update(+b.dataset.tick);});
  }
  document.addEventListener('visibilitychange',()=>{if(document.hidden)state(false);});
  update(+slider.value);
}

function bindTimings(){
  const paths=observed.views, selector=$('camera');
  for(const p of paths) selector.add(new Option(p.name,p.id));
  const legend = [['full','Full simulation'],['region','Fixed region'],['deadline','Planned PPT']];
  function change() {
    const p=paths.find(v=>v.id===selector.value);
    $('footprint').textContent=numeric(p.streets)+' streets · '+numeric(p.width)+' × '+numeric(p.height)+' pixels';
    $('bars').replaceChildren();
    for(const [key,method] of legend){
      const row=document.createElement('div');
      row.className='bar';
      const ms=p.ms[key];
      const y=ms.toLocaleString('en-US',{minimumFractionDigits:1,maximumFractionDigits:1})+' ms';
      const dots=p.trials[key].map((v,i)=>'<span class="point" title="Run '+(i+1)+' · '+v.toFixed(1)+' ms" style="left:'+v/20+'%;margin-top:'+((i%2)*9-4.5)+'px"></span>').join('');
      row.innerHTML='<label>'+method+'</label><div class="track"><div class="value" style="width:'+ms/20+'%"></div>'+dots+'</div><strong>'+y+'</strong>';
      $('bars').append(row);
    }
    $('ratio').innerHTML='Planned PPT speedup &nbsp; <strong>'+(p.ms.full/p.ms.deadline).toFixed(2)+'×</strong> over full and <strong>'+(p.ms.region/p.ms.deadline).toFixed(2)+'×</strong> over the fixed region.';
  }
  selector.addEventListener('change', change);
  change();
}

function bindCitation() {
  $('copy').addEventListener('click',async()=>{
    const src=$('bib'), response=$('copied');
    try {
      await navigator.clipboard.writeText(src.textContent);
      response.textContent='Copied';
    } catch {
      const sel=window.getSelection();
      const range=document.createRange();
      range.selectNodeContents(src);
      sel.removeAllRanges();
      sel.addRange(range);
      response.textContent='Selected. Use your device’s copy command.';
    }
  });
}
bindFilm();
bindExperiment();
bindTimings();
bindCitation();

function bindReadbacks(){
  const controls=document.querySelectorAll('button[data-epoch]');
  const descriptions={
    4:'At tick 64, the chase camera sees A in the same position in all three runs.',
    5:'At tick 80, B enters the junction only in the original run. The two delayed views still agree.',
    6:'At tick 96, blue B reaches orange A only in the first run.',
    7:'At tick 112, A has left the bottom of the first frame. In the middle frame the ivory fragment has missed B.',
    8:'At tick 128, the camera returns to the tether. The last fragment has just come free.',
    12:'At tick 192, the three views retain the break at the tether. The dark square marks its original location.'
  };
  for (const control of controls) {
    control.addEventListener('click',()=>{
      const k=+control.dataset.epoch;
      for(const b of controls) b.setAttribute('aria-pressed',String(b===control));
      for(const img of document.querySelectorAll('img[data-delay]')){
        img.src='disks/launch-'+img.dataset.delay+'-'+k+'.png';
        img.alt='Tick '+(16*k)+' after a '+img.dataset.delay+' tick launch delay';
      }
      $('sample-explanation').textContent=descriptions[k];
    });
  }
}
bindReadbacks();

function bindDemos() {
  const choices = Array.from(document.querySelectorAll('[data-demo]'));
  const demos = Array.from(document.querySelectorAll('.demo'));
  function choose(active) {
    for (const button of choices) {
      const panel = $(button.getAttribute('aria-controls'));
      button.setAttribute('aria-pressed', String(button === active));
      if (button !== active) panel.querySelector('video').pause();
      panel.hidden = button !== active;
    }
  }
  choices.forEach(button=>button.addEventListener('click',()=>choose(button)));
  choose(choices[0]);
  for (const demo of demos) {
    const movie = demo.querySelector('video');
    const start = demo.querySelector('.start-demo');
    const error = demo.querySelector('.demo-error');
    const jumps = Array.from(demo.querySelectorAll('[data-seek]'));
    function restore(failed=false) {
      movie.pause();
      movie.hidden = true;
      start.hidden = false;
      error.hidden = !failed;
      if(failed) {
        movie.removeAttribute('src');
        movie.load();
      }
      if (!demo.hidden) start.focus({preventScroll:true});
    }
    const playMovie=bindRecording(movie,()=>restore(true));
    function playAt(seconds) {
      start.hidden = error.hidden = true;
      movie.hidden = false;
      playMovie(seconds);
      movie.focus({preventScroll:true});
    }
    movie.addEventListener('keydown',e=>{ if(e.key==='Escape') restore(); });
    start.addEventListener('click',()=>playAt(0));
    jumps.forEach(button=>button.addEventListener('click',()=>playAt(+button.dataset.seek)));
  }
  // Never play two soundtracks at once, including the hero and its preview.
  for (const video of document.querySelectorAll('video')) {
    video.addEventListener('play',()=>{
      for (const other of document.querySelectorAll('video')) {
        if (video!==other && !other.paused) other.pause();
      }
      if (video!==$('preview') && !$('preview').hidden) $('sample').click();
    });
  }
}
bindDemos();

function bindFigures() {
  const viewer = $('figure-viewer');
  if (!viewer.showModal) return;
  const image = new Image();
  const original = viewer.querySelector('a');
  viewer.append(image);
  viewer.querySelector('button').addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', event => {
    if (event.target === viewer) viewer.close();
  });
  // Preserve direct access through Full size, modified clicks and the original links without JS.
  for (const link of document.querySelectorAll('article a[href$=".png"]:not(.plate figcaption a)')) {
    link.setAttribute('aria-haspopup', 'dialog');
    link.addEventListener('click', event => {
      if (event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      image.alt = link.querySelector('img')?.alt || link.innerText;
      image.src = original.href = link.getAttribute('href');
      viewer.showModal();
    });
  }
}
bindFigures();
