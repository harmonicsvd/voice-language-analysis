/* ---------- language code -> name (VoxLingua107's 107 classes) ---------- */
const LANGS = {
"ab":"Abkhazian","af":"Afrikaans","am":"Amharic","ar":"Arabic","as":"Assamese","az":"Azerbaijani",
"ba":"Bashkir","be":"Belarusian","bg":"Bulgarian","bn":"Bengali","bo":"Tibetan","br":"Breton",
"bs":"Bosnian","ca":"Catalan","ceb":"Cebuano","cs":"Czech","cy":"Welsh","da":"Danish","de":"German",
"el":"Greek","en":"English","eo":"Esperanto","es":"Spanish","et":"Estonian","eu":"Basque",
"fa":"Persian","fi":"Finnish","fo":"Faroese","fr":"French","gl":"Galician","gn":"Guarani",
"gu":"Gujarati","gv":"Manx","ha":"Hausa","haw":"Hawaiian","hi":"Hindi","hr":"Croatian",
"ht":"Haitian","hu":"Hungarian","hy":"Armenian","ia":"Interlingua","id":"Indonesian",
"is":"Icelandic","it":"Italian","iw":"Hebrew","ja":"Japanese","jw":"Javanese","ka":"Georgian",
"kk":"Kazakh","km":"Central Khmer","kn":"Kannada","ko":"Korean","la":"Latin","lb":"Luxembourgish",
"ln":"Lingala","lo":"Lao","lt":"Lithuanian","lv":"Latvian","mg":"Malagasy","mi":"Maori",
"mk":"Macedonian","ml":"Malayalam","mn":"Mongolian","mr":"Marathi","ms":"Malay","mt":"Maltese",
"my":"Burmese","ne":"Nepali","nl":"Dutch","nn":"Norwegian Nynorsk","no":"Norwegian",
"oc":"Occitan","pa":"Panjabi","pl":"Polish","ps":"Pushto","pt":"Portuguese","ro":"Romanian",
"ru":"Russian","sa":"Sanskrit","sco":"Scots","sd":"Sindhi","si":"Sinhala","sk":"Slovak",
"sl":"Slovenian","sn":"Shona","so":"Somali","sq":"Albanian","sr":"Serbian","su":"Sundanese",
"sv":"Swedish","sw":"Swahili","ta":"Tamil","te":"Telugu","tg":"Tajik","th":"Thai","tk":"Turkmen",
"tl":"Tagalog","tr":"Turkish","tt":"Tatar","uk":"Ukrainian","ur":"Urdu","uz":"Uzbek",
"vi":"Vietnamese","war":"Waray","yi":"Yiddish","yo":"Yoruba","zh":"Chinese"};

/* ---------- state ---------- */
let audioFile = null;
let mediaRecorder = null, recChunks = [], recStream = null;
let recTimer = null, recStart = 0;
let objectUrl = null, clipDuration = null;

const $ = id => document.getElementById(id);
const dropzone = $('dropzone'), fileInput = $('fileInput');
const analyzeBtn = $('analyzeBtn'), errorBox = $('errorBox');
const player = $('player');

/* ---------- file selection ---------- */
function setFile(file) {
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) { showError('File too large — max 10 MB.'); return; }
  audioFile = file; hideError();
  $('clipName').textContent = file.name;
  $('clipMeta').textContent = (file.size / 1024).toFixed(0) + ' KB';
  $('clipCard').classList.add('show');
  analyzeBtn.disabled = false;
  clipDuration = null;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
  player.onloadedmetadata = () => { clipDuration = player.duration; };
  player.src = objectUrl; player.classList.add('show');
}

dropzone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', e => setFile(e.target.files[0]));
['dragover','dragleave','drop'].forEach(ev =>
  dropzone.addEventListener(ev, e => {
    e.preventDefault();
    dropzone.classList.toggle('drag', ev === 'dragover');
    if (ev === 'drop') setFile(e.dataTransfer.files[0]);
  }));
$('clipRemove').addEventListener('click', () => {
  audioFile = null; analyzeBtn.disabled = true; clipDuration = null;
  $('clipCard').classList.remove('show');
  player.pause(); player.removeAttribute('src'); player.classList.remove('show');
  fileInput.value = '';
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
});

/* ---------- recording ---------- */
let ws = null;
let audioContext = null;
let scriptProcessor = null;
let sourceNode = null;

$('recBtn').addEventListener('click', async () => {
  if (audioContext) { stopRec(); return; }
  try {
    recStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    
    // Connect WebSocket for streaming
    ws = new WebSocket('ws://' + window.location.host + '/stream');
    ws.onopen = () => {
      console.log('WebSocket connected');
    };
    ws.onmessage = (e) => {
      console.log('WebSocket message received:', e.data);
      const pred = JSON.parse(e.data);
      renderResult({
        language: pred.language,
        audio_quality: pred.audio_quality,
        processing_ms: 0,
      });
    };
    ws.onerror = (e) => {
      console.error('WebSocket error:', e);
    };
    ws.onclose = (e) => {
      console.log('WebSocket closed, code:', e.code, 'reason:', e.reason);
    };

    // Web Audio API for PCM streaming
    audioContext = new AudioContext({ sampleRate: 16000 });
    sourceNode = audioContext.createMediaStreamSource(recStream);
    scriptProcessor = audioContext.createScriptProcessor(4096, 1, 1);
    
    scriptProcessor.onaudioprocess = (e) => {
      const pcmData = e.inputBuffer.getChannelData(0); // float32 array
      // Convert to bytes and send via WebSocket
      if (ws && ws.readyState === WebSocket.OPEN) {
        const buffer = new Float32Array(pcmData);
        ws.send(buffer.buffer);
      }
    };

    sourceNode.connect(scriptProcessor);
    scriptProcessor.connect(audioContext.destination);

    recStart = Date.now();
    $('recBtn').classList.add('recording'); $('recBtn').textContent = '■';
    $('recPanel').classList.add('rec-on');
    $('recTime').classList.add('rec');
    $('recHint').style.display = 'none';
    recTimer = setInterval(() => {
      const s = Math.floor((Date.now() - recStart) / 1000);
      $('recTime').textContent = Math.floor(s/60) + ':' + String(s%60).padStart(2,'0');
    }, 500);
  } catch (e) { showError('Microphone access denied.'); }
});

function stopRec() {
  if (scriptProcessor) {
    scriptProcessor.disconnect();
    sourceNode.disconnect();
    scriptProcessor = null;
    sourceNode = null;
  }
  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }
  if (recStream) {
    recStream.getTracks().forEach(t => t.stop());
    recStream = null;
  }
  clearInterval(recTimer);
  $('recBtn').classList.remove('recording'); $('recBtn').textContent = '●';
  $('recPanel').classList.remove('rec-on');
  $('recTime').classList.remove('rec');
  $('recHint').style.display = '';
  if (ws) {
    ws.close();
    ws = null;
  }
}
/* ---------- analyze ---------- */
analyzeBtn.addEventListener('click', async () => {
  if (!audioFile) return;
  analyzeBtn.disabled = true; analyzeBtn.classList.add('busy');
  analyzeBtn.textContent = 'Analyzing…'; hideError();
  const fd = new FormData();
  fd.append('audio', audioFile);
  try {
    const res = await fetch('/analyze', { method: 'POST', body: fd });
    const data = await res.json();
    renderResult(data);
  } catch (e) {
    showError('Request failed — is the server running?');
  } finally {
    analyzeBtn.classList.remove('busy');
    analyzeBtn.textContent = 'Analyze audio';
    analyzeBtn.disabled = false;
  }
});

/* ---------- render ---------- */
function fmtDur(sec) {
  if (!sec || !isFinite(sec)) return '—';
  const s = Math.round(sec);
  return Math.floor(s/60) + ':' + String(s%60).padStart(2,'0');
}

function renderResult(d) {
  const lang = d.language || {};
  const code = lang.prediction || 'unknown';
  const conf = lang.confidence || 0;
  const isUnknown = code === 'unknown';
  const body = $('resultBody');

  $('resultEmpty').style.display = 'none';
  body.classList.add('show');
  body.classList.toggle('res-unknown', isUnknown);

  $('rName').textContent = isUnknown ? 'Unknown' : (LANGS[code] || code.toUpperCase());
  $('rCode').textContent = isUnknown
    ? 'below confidence threshold'
    : `[ ${code} ] · top of ${Object.keys(LANGS).length} languages`;

  $('rConf').textContent = conf.toFixed(2);
  const bar = $('rBar');
  bar.classList.toggle('low', conf < 0.6);
  bar.style.width = '0%';
  requestAnimationFrame(() => requestAnimationFrame(() => { bar.style.width = (conf*100) + '%'; }));

  const alts = lang.alternatives;
  if (Array.isArray(alts) && alts.length) {
    $('altsBox').style.display = 'block';
    $('alts').innerHTML = alts.map(a =>
      `<div class="alt-row"><span>${LANGS[a.prediction] || a.prediction}<span class="code">${a.prediction}</span></span><span class="pct">${(a.confidence*100).toFixed(0)}%</span></div>`
    ).join('');
  } else {
    $('altsBox').style.display = 'none';
  }

  const q = d.audio_quality || 'insufficient';
  const qEl = $('rQuality');
  qEl.textContent = q;
  qEl.className = 'v q-' + q;
  $('rDur').textContent = fmtDur(clipDuration);
  $('rMs').textContent = (d.processing_ms ?? 0) + ' ms';

  $('resultPanel').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function showError(msg) { errorBox.textContent = msg; errorBox.classList.add('show'); }
function hideError() { errorBox.classList.remove('show'); }
