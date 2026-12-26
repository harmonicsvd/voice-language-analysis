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

// Smoothing for real-time predictions (time-based sliding window)
let predHistory = [];                 // {lang, conf, t}
const WINDOW_MS = 5000;               // consider predictions from last 5s
const MIN_SAMPLES = 10;               // need at least this many predictions in window
const MIN_COUNT = 10;                 // best language must appear at least this often
const MIN_CONFIDENCE = 0.70;          // avg confidence of best language
const SWITCH_HOLD_MS = 500;          // challenger must lead this long before display switches
let candidateLang = null;
let candidateSince = 0;
let lastRenderedLang = null;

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
  // Reset analyzing state
  $('resultAnalyzing').style.display = 'none';
  $('resultEmpty').style.display = 'flex';
  $('resultBody').style.display = 'none';
  lastRenderedLang = null;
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
  // Reset analyzing state
  $('resultAnalyzing').style.display = 'none';
  $('resultEmpty').style.display = 'flex';
  $('resultBody').style.display = 'none';
  lastRenderedLang = null;
});

/* ---------- recording ---------- */
let ws = null;
let audioContext = null;
let workletNode = null;
let sourceNode = null;

$('recBtn').addEventListener('click', async () => {
  if (audioContext) { stopRec(); return; }
  try {
    recStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    
    // Connect WebSocket for streaming — wss:// when the page is served
    // over HTTPS (e.g. Railway), ws:// only for local http://localhost.
    const wsScheme = window.location.protocol === 'https:' ? 'wss' : 'ws';
    ws = new WebSocket(wsScheme + '://' + window.location.host + '/stream');
    ws.onopen = () => {
      // console.log('WebSocket connected');  // keep browser console clean for users
    };
    ws.onmessage = (e) => {
      const pred = JSON.parse(e.data);
      const lang = pred.language?.prediction || 'unknown';
      const conf = pred.language?.confidence || 0;

      const now = performance.now();

      // Sliding time window of recent predictions
      predHistory.push({ lang, conf, t: now });
      predHistory = predHistory.filter(p => now - p.t <= WINDOW_MS);

      // Exclude 'unknown' (silence/no-speech) from the vote — it is not a
      // competing language, just a gap in the signal.
      const active = predHistory.filter(p => p.lang !== 'unknown');

      // Most frequent language among real predictions
      const counts = {};
      active.forEach(p => { counts[p.lang] = (counts[p.lang] || 0) + 1; });
      let bestLang = 'unknown', maxCount = 0;
      for (const [l, c] of Object.entries(counts)) {
        if (c > maxCount) { maxCount = c; bestLang = l; }
      }

      // Eligibility: enough data, enough occurrences, confidence, not unknown
      const bestPreds = active.filter(p => p.lang === bestLang);
      const avgConf = bestPreds.length
        ? bestPreds.reduce((s, p) => s + p.conf, 0) / bestPreds.length : 0;
      const eligible = bestLang !== 'unknown'
        && active.length >= MIN_SAMPLES
        && maxCount >= MIN_COUNT
        && avgConf >= MIN_CONFIDENCE;

      // Ineligible frames (silence, low confidence, thin window) pause the
      // hold timer instead of resetting it — gaps shouldn't restart the count.
      if (!eligible) return;

      // Already displaying this language
      if (bestLang === lastRenderedLang) { candidateLang = null; return; }

      // Hysteresis: challenger must stay on top continuously before switching
      if (bestLang !== candidateLang) { candidateLang = bestLang; candidateSince = now; }
      if (now - candidateSince < SWITCH_HOLD_MS) return;

      // Total time from first eligible prediction of this language to display
      const latencyMs = Math.round(now - candidateSince);
      candidateLang = null;
      lastRenderedLang = bestLang;
      $('resultAnalyzing').style.display = 'none';
      $('resultBody').style.display = '';  // Clear inline style to allow CSS class to work
      renderResult({
        language: { prediction: bestLang, confidence: avgConf },
        audio_quality: pred.audio_quality,
        processing_ms: latencyMs,
      });
      // console.log('UI displayed:', bestLang, avgConf.toFixed(3));  // browser console stays clean for users
      // Notify backend that this language was rendered
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'rendered', language: bestLang, confidence: avgConf }));
      }
    };
    ws.onerror = (e) => {
      // console.error('WebSocket error:', e);  // browser console stays clean for users
    };
    ws.onclose = (e) => {
      // console.log('WebSocket closed, code:', e.code, 'reason:', e.reason);
      // Unexpected drop mid-recording: surface it instead of freezing on "Analyzing…"
      if (recStream) {
        showError('Live connection lost — please try again.');
        stopRec();
      }
    };

    // Web Audio API with AudioWorklet for PCM streaming
    audioContext = new AudioContext({ sampleRate: 16000 });
    await audioContext.audioWorklet.addModule('/static/audio-processor.js');
    
    sourceNode = audioContext.createMediaStreamSource(recStream);
    workletNode = new AudioWorkletNode(audioContext, 'audio-processor');
    
    // Receive audio data from worklet and send to WebSocket
    workletNode.port.onmessage = (e) => {
      if (e.data.type === 'audioData' && ws && ws.readyState === WebSocket.OPEN) {
        ws.send(e.data.buffer);
      }
    };

    // Connect source to worklet for processing (NOT to destination to avoid playback)
    sourceNode.connect(workletNode);

    recStart = Date.now();
    $('recBtn').classList.add('recording'); $('recBtn').textContent = '■';
    $('recPanel').classList.add('rec-on');
    $('recTime').classList.add('rec');
    $('recHint').style.display = 'none';
    
    // Show analyzing state
    $('resultEmpty').style.display = 'none';
    $('resultAnalyzing').style.display = 'flex';
    $('resultBody').style.display = 'none';
    recTimer = setInterval(() => {
      const s = Math.floor((Date.now() - recStart) / 1000);
      $('recTime').textContent = Math.floor(s/60) + ':' + String(s%60).padStart(2,'0');
    }, 500);
  } catch (e) { showError('Microphone access denied.'); }
});

function stopRec() {
  if (workletNode) {
    workletNode.disconnect();
    sourceNode.disconnect();
    workletNode = null;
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
  // Reset analyzing state — keep a rendered result visible; only fall back
  // to the empty state if nothing was ever displayed (avoids stacking both).
  $('resultAnalyzing').style.display = 'none';
  const body = $('resultBody');
  const hasResult = body.classList.contains('show') && body.style.display !== 'none';
  if (!hasResult) $('resultEmpty').style.display = 'flex';
  // Reset smoothing state
  predHistory = [];
  candidateLang = null;
  candidateSince = 0;
  lastRenderedLang = null;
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
  body.style.display = '';  // clear inline display:none set by setFile()/rec order
  body.classList.toggle('res-unknown', isUnknown);

  const langName = isUnknown ? 'Unknown' : (LANGS[code] || code.toUpperCase());
  const langCode = isUnknown
    ? 'below confidence threshold'
    : `[ ${code} ] · top of ${Object.keys(LANGS).length} languages`;

  $('rName').textContent = langName;
  $('rCode').textContent = langCode;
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
