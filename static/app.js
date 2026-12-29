'use strict';
const $=id=>document.getElementById(id);
let username=window.__INITIAL_USER__, selectedFile=null, mode='login', csrf=document.querySelector('meta[name="csrf-token"]').content;
function setUser(name){$('demoMenu').classList.toggle('hidden',!name);username=name;$('userName').textContent=name||'Khách';$('avatar').textContent=name?name.slice(0,2).toUpperCase():'GD';$('loginMenu').classList.toggle('hidden',!!name);$('registerMenu').classList.toggle('hidden',!!name);$('logoutMenu').classList.toggle('hidden',!name)}
setUser(username);
$('accountToggle').onclick=()=>{$('accountMenu').classList.toggle('hidden')};
document.addEventListener('click',e=>{if(!e.target.closest('.user-area'))$('accountMenu').classList.add('hidden')});
function authOpen(next){mode=next;$('authOverlay').classList.remove('hidden');$('accountMenu').classList.add('hidden');$('authError').textContent='';authTab(next);$('authUsername').focus()}
function authTab(tab){mode=tab;$('loginTab').classList.toggle('active',tab==='login');$('registerTab').classList.toggle('active',tab==='register');$('authTitle').textContent=tab==='login'?'Đăng nhập Gesture AI':'Tạo tài khoản Gesture AI';$('authSubmit').textContent=tab==='login'?'Đăng nhập':'Đăng ký';$('authPassword').autocomplete=tab==='login'?'current-password':'new-password'}
$('loginMenu').onclick=()=>authOpen('login');$('registerMenu').onclick=()=>authOpen('register');$('loginTab').onclick=()=>authTab('login');$('registerTab').onclick=()=>authTab('register');$('closeAuth').onclick=()=>{$('authOverlay').classList.add('hidden')};$('authOverlay').onclick=e=>{if(e.target===$('authOverlay'))$('authOverlay').classList.add('hidden')};
async function api(path,data,isFile=false,signal){let response=await fetch(path,{method:'POST',signal,headers:{'X-CSRF-Token':csrf,...(isFile?{}:{'Content-Type':'application/json'})},body:isFile?data:JSON.stringify(data)});let result=await response.json().catch(()=>({error:'Không đọc được phản hồi của máy chủ.'}));if(!response.ok)throw new Error(result.error||'Yêu cầu thất bại');if(result.csrf){csrf=result.csrf;document.querySelector('meta[name="csrf-token"]').content=csrf}return result}
$('authForm').onsubmit=async e=>{
  e.preventDefault();
  const submittedMode=mode;
  $('authError').textContent='';
  $('authSubmit').disabled=true;
  try{
    const result=await api('/api/'+(submittedMode==='login'?'login':'register'),{
      username:$('authUsername').value,password:$('authPassword').value
    });
    $('authPassword').value='';
    if(submittedMode==='register'){
      setUser(null);
      authTab('login');
      $('authUsername').value=result.username;
      $('authError').style.color='#348968';
      $('authError').textContent='Đăng ký thành công. Vui lòng đăng nhập.';
      $('authPassword').focus();
    }else{
      setUser(result.username);
      $('authOverlay').classList.add('hidden');
      setMessage('Đăng nhập thành công.',false);
    }
  }catch(err){
    $('authError').style.color='#b54747';
    $('authError').textContent=err.message;
  }finally{
    $('authSubmit').disabled=false;
  }
};
$('logoutMenu').onclick=async()=>{try{stopRun();await api('/api/logout',{});setUser(null);$('accountMenu').classList.add('hidden');setMessage('Đã đăng xuất.',false)}catch(err){setMessage(err.message,true)}};
function useFile(file,automatic=false){if(!file)return;if(!/\.(csv|txt|zip)$/i.test(file.name)){setMessage('Chỉ hỗ trợ CSV, TXT hoặc ZIP Sensor Logger.',true);return}if(file.size>5*1024*1024){setMessage('File vượt quá 5 MB.',true);return}if(!automatic)stopRun();selectedFile=file;resetResult();
$('dropzone').classList.remove('accepted');void $('dropzone').offsetWidth;
$('dropzone').classList.add('accepted');
$('fileLabel').textContent=file.name;$('fileHint').textContent=(file.size/1024).toFixed(1)+' KB';$('uploadedName').textContent='';setMessage('',false);progress(0,'Sẵn sàng','Chọn “Chạy dự đoán” để xử lý file.')}
$('chooseBtn').onclick=()=>$('fileInput').click();$('dropzone').onclick=()=>$('fileInput').click();$('dropzone').onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();$('fileInput').click()}};$('fileInput').onchange=e=>useFile(e.target.files[0]);for(let evt of ['dragenter','dragover'])$('dropzone').addEventListener(evt,e=>{e.preventDefault();$('dropzone').classList.add('drag')});for(let evt of ['dragleave','drop'])$('dropzone').addEventListener(evt,e=>{e.preventDefault();$('dropzone').classList.remove('drag')});$('dropzone').addEventListener('drop',e=>useFile(e.dataTransfer.files[0]));
function setMessage(s,error){$('message').textContent=s;$('message').style.color=error?'#b54747':'#348968'}
function progress(amount,status,description,type=''){ $('progressBar').style.width=amount+'%';$('progressValue').textContent=amount+'%';$('stateText').textContent=status;$('stateDetail').lastElementChild.textContent=description;$('stateBanner').classList.remove('processing','error');if(type)$('stateBanner').classList.add(type)}
const GESTURE_ICONS = new Set(['right','left','up','down','circle']);
function percent(value) {
  return Number.isFinite(value) ? value.toFixed(2).replace('.', ',') + '%' : '--%';
}
function resetResult() {
  clearCount();
  if (voiceOn) window.speechSynthesis.cancel();
  window.gestureReplay?.clear();
  $('prediction').textContent = 'Chưa có';
  $('confidence').textContent = '--%';
  $('gestureImage').src = '/static/gestures/none.svg';
  $('gestureImage').alt = 'Chưa có cử chỉ được dự đoán';
  const note = document.createElement('p');
  note.className = 'result-placeholder';
  note.textContent = 'Nhấn Chạy dự đoán để xem kết quả.';
  $('probabilities').replaceChildren(note);
}
function renderResult(result){
  window.gestureReplay?.clear();
  $('prediction').textContent = result.prediction;
  countConfidence(result.confidence);
  const key = GESTURE_ICONS.has(result.gesture_key) ? result.gesture_key : 'none';
  const icon = $('gestureImage');
  icon.src = '/static/gestures/' + key + '.svg';
  icon.alt = 'Hình minh họa cử chỉ ' + result.prediction;
  icon.classList.remove('gesture-enter');
  void icon.offsetWidth;
  icon.classList.add('gesture-enter');
  $('probabilities').replaceChildren();
  result.probabilities.forEach((p,i)=>{
    let row=document.createElement('div');row.className='prob-row'+(i===0?' primary':'');
    let name=document.createElement('span');name.className='prob-name';name.textContent=p.label;
    let track=document.createElement('div');track.className='prob-track';
    let fill=document.createElement('div');fill.className='prob-fill';
    fill.style.animationDelay=(i*65)+'ms';
    fill.style.width=Math.max(0,Math.min(100,p.probability))+'%';track.appendChild(fill);
    let value=document.createElement('span');value.className='prob-value';value.textContent=percent(p.probability);
    row.append(name,track,value);$('probabilities').append(row);
  });
  window.gestureReplay?.show(key, result.signal);
}

const reduced = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? true;
let counter, voiceOn = false, run = null;

function clearCount() {
  if (counter) cancelAnimationFrame(counter);
  counter = null;
}
function countConfidence(value) {
  clearCount();
  const output = $('confidence');
  if (reduced() || !Number.isFinite(value)) {
    output.textContent = percent(value);
    return;
  }
  const start = performance.now();
  output.textContent = percent(0);
  function tick(now) {
    const t = Math.max(0,Math.min(1,(now-start)/750));
    output.textContent = percent(value * (1 - (1-t)**3));
    if (t < 1) counter = requestAnimationFrame(tick);
  }
  counter = requestAnimationFrame(tick);
}

function speak(text) {
  if (!voiceOn) return;
  const synth = window.speechSynthesis;
  synth.cancel();
  const line = new SpeechSynthesisUtterance(text);
  line.lang = 'vi-VN';
  const vi = synth.getVoices().find(v => /^vi(-|$)/i.test(v.lang));
  if (vi) line.voice = vi;
  line.onerror = event => {
    if (voiceOn && !['interrupted','canceled'].includes(event.error)) {
      setMessage('Không phát được tiếng Việt trên thiết bị này.',true);
    }
  };
  synth.speak(line);
}
$('voiceMenu').onclick = () => {
  $('accountMenu').classList.add('hidden');
  if (!window.speechSynthesis || !window.SpeechSynthesisUtterance) {
    setMessage('Trình duyệt chưa hỗ trợ giọng đọc.',true);
    return;
  }
  voiceOn = !voiceOn;
  $('voiceMenu').textContent = voiceOn ? 'Giọng đọc · Bật' : 'Giọng đọc · Tắt';
  $('voiceMenu').setAttribute('aria-pressed',String(voiceOn));
  if (voiceOn) speak('Đã bật giọng đọc tiếng Việt.');
  else window.speechSynthesis.cancel();
};

function busy(active) {
  document.querySelector('.model-panel').classList.toggle('inferring',active);
  $('predictBtn').disabled = active && !run?.demo;
}
function finish() {
  run = null;
  busy(false);
  $('predictBtn').lastElementChild.textContent = 'Chạy dự đoán';
  $('demoMenu').textContent = 'Demo 5 cử chỉ';
}
function stopRun() {
  if (!run) return;
  run.controller.abort();
  clearTimeout(run.timer);
  run.resume?.();
  finish();
  resetResult();
  setMessage('',false);
  progress(0,'Sẵn sàng','Đã dừng. Có thể chọn tệp khác.');
}
async function predict(job, file, index) {
  const data = new FormData();
  data.append('file',file);
  data.append('preview','1');
  resetResult();
  setMessage('',false);
  busy(true);
  const prefix = job.demo ? 'Demo '+index+'/5 · ' : '';
  progress(35,'Đang xử lý',prefix+'Đang chờ mô hình dự đoán…','processing');
  const result = await api('/api/predict',data,true,job.controller.signal);
  if (job !== run) return;
  busy(false);
  renderResult(result);
  progress(100,'Đã hoàn tất',prefix+'Đã có kết quả.');
  const ms = result.inference_ms.toLocaleString('vi-VN',{maximumFractionDigits:2});
  setMessage(prefix+'Mô hình xử lý trong '+ms+' ms',false);
  const number = result.confidence.toFixed(2).replace('.', ' phẩy ');
  speak(result.prediction + ', độ tin cậy ' + number + ' phần trăm.');
}
async function start(demo) {
  if (run?.demo) { stopRun(); return; }
  if (run || $('predictBtn').disabled) return;
  if (!username) { authOpen('login'); return; }
  if (!demo && !selectedFile) { setMessage('Vui lòng chọn file CSV/TXT trước.',true); return; }
  const job = {demo, controller:new AbortController()};
  run = job;
  try {
    if (!demo) { await predict(job,selectedFile); return; }
    $('predictBtn').lastElementChild.textContent = 'Dừng demo';
    $('demoMenu').textContent = 'Dừng demo';
    for (let i=1;i<=5 && job===run;i++) {
      const response = await fetch('/static/demo/'+i+'.csv',{signal:job.controller.signal});
      if (!response.ok) throw new Error('Không tải được mẫu demo '+i+'.');
      const blob = await response.blob();
      if (run!==job) return;
      const file = new File([blob],'Demo-'+i+'.csv',{type:'text/csv'});
      useFile(file,true);
      $('uploadedName').textContent = 'Mẫu mô phỏng '+i+' / 5';
      await predict(job,file,i);
      if (run!==job) return;
      if (i<5) await new Promise(resolve => {
        job.resume = resolve;
        job.timer = setTimeout(resolve,voiceOn ? 6500 : 5100);
      });
    }
  } catch(error) {
    if (run===job) {
      resetResult();
      progress(0,'Có lỗi',error.message,'error');
    }
  } finally {
    if (run===job) finish();
  }
}
$('predictBtn').onclick = () => start(false);
$('demoMenu').onclick = () => {
  $('accountMenu').classList.add('hidden');
  start(true);
};
document.addEventListener('keydown',event => {
  if (event.key==='Escape' && run?.demo) stopRun();
});
