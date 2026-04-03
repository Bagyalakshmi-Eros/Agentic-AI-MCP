// Session id is only set from server response so the backend store always has it
const state = {
  messages: [],
  files: [],
  sessionId: null,
  pipelineMode: 'manual',  // 'auto' | 'manual'
};

const faceSwap = {
  active: false,
  step: null,        // 'awaiting_images' | 'mapping' | 'confirming'
  sourcePath: '',
  targetPath: '',
  sourceCount: 0,
  targetCount: 0,
  sourcePreviews: [],
  targetPreviews: [],
  mappings: {},
  pendingMapping: null, // { src: <number>, tgt: <number> } while awaiting yes/no
};

function indexToLetter(i) {
  return String.fromCharCode(65 + i);
}

function letterToIndex(letter) {
  return letter.toUpperCase().charCodeAt(0) - 65;
}

function isFaceSwapIntent(text) {
  var lower = (text || '').toLowerCase().trim();
  return /\bface\s*swap\b/.test(lower)
    || /\bswap\s*face/.test(lower)
    || /\bfaceswap\b/.test(lower)
    || /\bface\s+swapping\b/.test(lower)
    || /\bswap\s+my\s+face/.test(lower)
    || /\bput\s+my\s+face/.test(lower)
    || /\breplace\s+face/.test(lower);
}

function parseMappingInput(text) {
  var t = text.trim();
  var m;

  m = t.match(/(?:source\s+)?([A-Za-z])\s*(?:to|→|➜|->|=>|–|—)\s*(?:target\s+)?([A-Za-z])/i);
  if (m) return { src: letterToIndex(m[1]), tgt: letterToIndex(m[2]) };

  m = t.match(/^([A-Za-z])\s+([A-Za-z])$/i);
  if (m) return { src: letterToIndex(m[1]), tgt: letterToIndex(m[2]) };

  m = t.match(/^add\s+([A-Za-z])\s+([A-Za-z])$/i);
  if (m) return { src: letterToIndex(m[1]), tgt: letterToIndex(m[2]) };

  m = t.match(/^add\s+(\d+)\s+(\d+)$/);
  if (m) return { src: parseInt(m[1], 10), tgt: parseInt(m[2], 10) };

  return null;
}

var _VIDEO_KEYWORDS = [
  'generate a video', 'create a video', 'make a video',
  'generate video', 'create video', 'make video',
  'video of', 'scene of', 'sequence of',
  'animate a scene', 'generate a scene',
];

function _looksLikeVideoPrompt(text) {
  var lower = (text || '').toLowerCase();
  for (var i = 0; i < _VIDEO_KEYWORDS.length; i++) {
    if (lower.indexOf(_VIDEO_KEYWORDS[i]) !== -1) return true;
  }
  return false;
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 180) + 'px';
  const hasText = el.value.trim() !== '';
  document.getElementById('send-btn').disabled = !hasText && state.files.length === 0;

  var toggle = document.getElementById('pipeline-mode-toggle');
  if (toggle) {
    if (_looksLikeVideoPrompt(el.value)) {
      toggle.classList.add('visible');
    } else {
      toggle.classList.remove('visible');
    }
  }
}

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
}

function quickPrompt(text) {
  var input = document.getElementById('chat-input');
  input.value = text;
  input.focus();
  autoResize(input);
  var toggle = document.getElementById('pipeline-mode-toggle');
  if (toggle) {
    if (_looksLikeVideoPrompt(text)) {
      toggle.classList.add('visible');
    } else {
      toggle.classList.remove('visible');
    }
  }
}

function setPipelineMode(mode) {
  state.pipelineMode = mode;
  var manualBtn = document.getElementById('mode-btn-manual');
  var autoBtn = document.getElementById('mode-btn-auto');
  if (mode === 'auto') {
    autoBtn.classList.add('active');
    manualBtn.classList.remove('active');
  } else {
    manualBtn.classList.add('active');
    autoBtn.classList.remove('active');
  }
}

function handleFiles(files) {
  Array.from(files).forEach(file => {
    state.files.push(file);
    renderFileTag(file);
  });
  document.getElementById('send-btn').disabled = false;
}

function renderFileTag(file) {
  const strip = document.getElementById('file-strip');
  const tag = document.createElement('div');
  tag.className = 'file-tag';
  tag.dataset.name = file.name;

  if (file.type.startsWith('image/')) {
    const reader = new FileReader();
    reader.onload = e => {
      tag.innerHTML = `
        <img src="${e.target.result}" class="file-tag-thumb" alt="Preview" />
        <span>${file.name}</span>
        <button class="file-tag-remove" type="button" onclick="removeFile('${file.name}', this.parentElement)">
          ✕
        </button>`;
    };
    reader.readAsDataURL(file);
  } else {
    tag.innerHTML = `
      <span>🔊</span>
      <span>${file.name}</span>
      <button class="file-tag-remove" type="button" onclick="removeFile('${file.name}', this.parentElement)">
        ✕
      </button>`;
  }
  strip.appendChild(tag);
}

function removeFile(name, el) {
  state.files = state.files.filter(f => f.name !== name);
  el.remove();
  const input = document.getElementById('chat-input');
  document.getElementById('send-btn').disabled = input.value.trim() === '' && state.files.length === 0;
}

function showChat() {
  document.getElementById('welcome-screen').style.display = 'none';
  document.getElementById('messages').style.display = 'block';
}

function addMessage(role, content, extras = {}) {
  showChat();
  const msgs = document.getElementById('messages');

  const row = document.createElement('div');
  row.className = `msg-row ${role}`;

  const avatarEl = document.createElement('div');
  avatarEl.className = `msg-avatar ${role}`;
  avatarEl.textContent = role === 'bot' ? 'E' : 'R';

  const contentEl = document.createElement('div');
  contentEl.className = 'msg-content';

  const nameEl = document.createElement('div');
  nameEl.className = 'msg-name';
  nameEl.textContent = role === 'bot' ? 'Eros AI' : 'You';
  contentEl.appendChild(nameEl);

  if (extras.resultImage) {
    const imgWrap = document.createElement('div');
    imgWrap.className = 'result-image';
    imgWrap.innerHTML = `
      <img src="${extras.resultImage}" alt="Result" />
      <div class="result-image-footer">
        <span>Output</span>
        <a class="dl-btn" href="${extras.resultImage}" download target="_blank" rel="noopener">Download</a>
      </div>`;
    contentEl.appendChild(imgWrap);
  }
  if (extras.resultAudio) {
    const audioWrap = document.createElement('div');
    audioWrap.className = 'result-audio';
    audioWrap.innerHTML = `
      <audio controls src="${extras.resultAudio}" preload="metadata"></audio>
      <div class="result-image-footer">
        <span>Output</span>
        <a class="dl-btn" href="${extras.resultAudio}" download target="_blank" rel="noopener">Download</a>
      </div>`;
    contentEl.appendChild(audioWrap);
  }
  if (extras.resultVideo) {
    const videoWrap = document.createElement('div');
    videoWrap.className = 'result-video';
    videoWrap.innerHTML = `
      <video controls preload="metadata" src="${extras.resultVideo}"></video>
      <div class="result-image-footer">
        <span>Output</span>
        <a class="dl-btn" href="${extras.resultVideo}" download target="_blank" rel="noopener">Download</a>
      </div>`;
    contentEl.appendChild(videoWrap);
  }

  const bubbleEl = document.createElement('div');
  bubbleEl.className = 'msg-bubble';
  bubbleEl.innerHTML = content || '&nbsp;';
  contentEl.appendChild(bubbleEl);

  row.appendChild(avatarEl);
  row.appendChild(contentEl);
  msgs.appendChild(row);
  scrollBottom();

  return { contentEl, bubbleEl };
}

function scrollBottom() {
  const area = document.getElementById('chat-area');
  setTimeout(() => { area.scrollTop = area.scrollHeight; }, 40);
}

async function sendMessage() {
  const input = document.getElementById('chat-input');
  const text = input.value.trim();

  if (faceSwap.active) {
    if (faceSwap.step === 'awaiting_images') {
      const imgs = state.files.filter(f => f.type.startsWith('image/'));
      if (imgs.length < 2) {
        if (imgs.length === 0 && !text) return;
        addMessage('user', text || '(file uploaded)');
        addMessage('bot', 'Please upload <b>2 images</b> together &mdash; the <b>source</b> (face to use) and the <b>target</b> (image to swap into).');
        input.value = '';
        input.style.height = 'auto';
        return;
      }
      input.value = '';
      input.style.height = 'auto';
      await faceSwapDetect();
      return;
    }
    if ((faceSwap.step === 'mapping' || faceSwap.step === 'confirming') && text) {
      input.value = '';
      input.style.height = 'auto';
      document.getElementById('send-btn').disabled = true;
      handleFaceSwapCommand(text);
      return;
    }
  }

  if (!text && state.files.length === 0) return;

  if (!faceSwap.active && isFaceSwapIntent(text)) {
    input.value = '';
    input.style.height = 'auto';
    document.getElementById('send-btn').disabled = true;
    addMessage('user', text);
    startFaceSwap();
    return;
  }

  addMessage('user', text || '(file uploaded)');

  input.value = '';
  input.style.height = 'auto';
  const sentFiles = [...state.files];
  document.getElementById('file-strip').innerHTML = '';
  state.files = [];
  document.getElementById('send-btn').disabled = true;
  var modeToggle = document.getElementById('pipeline-mode-toggle');
  if (modeToggle) modeToggle.classList.remove('visible');

  const formData = new FormData();
  formData.append('message', text || '(file attached)');
  if (state.sessionId) formData.append('session_id', state.sessionId);
  if (sentFiles.length > 0) formData.append('file', sentFiles[0]);
  formData.append('pipeline_mode', state.pipelineMode);

  try {
    const res = await fetch('/api/chat', { method: 'POST', body: formData });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      addMessage('bot', 'Error: ' + (data.detail || res.statusText));
      return;
    }
    state.sessionId = data.session_id || state.sessionId;
    if (data.face_swap_start) {
      startFaceSwap(data.response_text);
      return;
    }
    if (data.pipeline_started && data.pipeline_id) {
      onPipelineStarted(data.pipeline_id, data.response_text, data.pipeline_mode || state.pipelineMode);
      return;
    }
    const firstImage = data.output_images && data.output_images[0];
    const firstAudio = data.output_audios && data.output_audios[0];
    const firstVideo = data.output_videos && data.output_videos[0];
    const extras = {};
    if (firstImage) extras.resultImage = firstImage;
    if (firstAudio) extras.resultAudio = firstAudio;
    if (firstVideo) extras.resultVideo = firstVideo;
    addMessage('bot', data.response_text || 'Done.', extras);
  } catch (err) {
    addMessage('bot', 'Error: ' + (err.message || 'Network error'));
  } finally {
    document.getElementById('send-btn').disabled = false;
  }
}

// ── Face Swap interactive flow ────────────────────────────────────────────────

function startFaceSwap(customMessage) {
  faceSwap.active = true;
  faceSwap.step = 'awaiting_images';
  faceSwap.mappings = {};
  faceSwap.pendingMapping = null;
  showChat();
  addMessage('bot',
    customMessage || (
      '<div class="fs-start-panel">' +
      '<h3>Face Swap</h3>' +
      '<p>Please upload your <b>source image</b> and <b>target image</b>.</p>' +
      '<ol>' +
      '<li><b>Source image</b> &mdash; the face you want to use</li>' +
      '<li><b>Target image</b> &mdash; the image where you want to place that face</li>' +
      '</ol>' +
      '<p class="fs-hint">Select both files at once, then click Send.</p>' +
      '</div>'
    )
  );
}

function buildPreviewGrid(label, urls) {
  var html = '<div class="fs-preview-section"><div class="fs-preview-label">' + label + '</div><div class="fs-preview-row">';
  urls.forEach(function(url, i) {
    var letter = indexToLetter(i);
    html += '<div class="fs-preview-card"><img src="' + url + '" alt="' + label + ' ' + letter + '" /><span class="fs-index-badge">' + letter + '</span></div>';
  });
  html += '</div></div>';
  return html;
}

function buildFaceSwapPanel(data) {
  var html = '<div class="fs-panel">';
  html += '<div class="fs-panel-header">Faces Detected</div>';
  html += buildPreviewGrid('Source Faces', data.source_preview_urls);
  html += buildPreviewGrid('Target Faces', data.target_preview_urls);
  html += '<div class="fs-instructions">' +
    '<div class="fs-instructions-title">Which face do you want to swap?</div>' +
    '<p style="color:var(--text-sub);font-size:13px;margin-bottom:8px;">Tell me the mapping using letters:</p>' +
    '<ul>' +
    '<li><code>Source A to Target B</code></li>' +
    '<li><code>A to B</code> (shorthand)</li>' +
    '<li><code>A B</code></li>' +
    '<li><code>A -&gt; B</code></li>' +
    '</ul>' +
    '<p style="color:var(--text-muted);font-size:12px;margin-top:8px;">Other commands: <code>remove B</code>, <code>list</code>, <code>swap</code>, <code>cancel</code></p>' +
    '</div>';
  html += '<div id="fs-mappings" class="fs-mappings"><div class="fs-mapping-empty">No mappings yet</div></div>';
  html += '</div>';
  return html;
}

async function faceSwapDetect() {
  const imageFiles = state.files.filter(function(f) { return f.type.startsWith('image/'); });
  addMessage('user', 'Uploaded source and target images for face swap');
  document.getElementById('file-strip').innerHTML = '';
  const sentFiles = imageFiles.slice(0, 2);
  state.files = [];
  document.getElementById('send-btn').disabled = true;

  var ref = addMessage('bot', '<div class="fs-loading">Detecting faces in both images&hellip;</div>');

  var formData = new FormData();
  formData.append('source', sentFiles[0]);
  formData.append('target', sentFiles[1]);

  try {
    var res = await fetch('/api/face-swap/detect', { method: 'POST', body: formData });
    var data = await res.json();
    if (!res.ok || !data.success) {
      ref.bubbleEl.innerHTML = '<span class="fs-error">' + (data.error || 'Face detection failed') + '</span>';
      faceSwap.active = false;
      faceSwap.step = null;
      return;
    }
    faceSwap.sourcePath = data.source_path;
    faceSwap.targetPath = data.target_path;
    faceSwap.sourceCount = data.source_faces;
    faceSwap.targetCount = data.target_faces;
    faceSwap.sourcePreviews = data.source_preview_urls;
    faceSwap.targetPreviews = data.target_preview_urls;
    faceSwap.step = 'mapping';
    faceSwap.mappings = {};
    ref.bubbleEl.innerHTML = buildFaceSwapPanel(data);
    scrollBottom();
  } catch (err) {
    ref.bubbleEl.innerHTML = '<span class="fs-error">Error: ' + err.message + '</span>';
    faceSwap.active = false;
    faceSwap.step = null;
  } finally {
    document.getElementById('send-btn').disabled = false;
  }
}

function renderFsMappings() {
  var el = document.getElementById('fs-mappings');
  if (!el) return;
  var entries = Object.entries(faceSwap.mappings);
  if (entries.length === 0) {
    el.innerHTML = '<div class="fs-mapping-empty">No mappings yet</div>';
    return;
  }
  entries.sort(function(a, b) { return parseInt(a[0]) - parseInt(b[0]); });
  var html = '<div class="fs-mapping-header">Current Mappings</div>';
  entries.forEach(function(pair) {
    html += '<div class="fs-mapping-row">Source Face <b>' + indexToLetter(parseInt(pair[1])) + '</b> &rarr; Target Face <b>' + indexToLetter(parseInt(pair[0])) + '</b></div>';
  });
  el.innerHTML = html;
}

function buildConfirmPanel(srcIdx, tgtIdx) {
  var srcLetter = indexToLetter(srcIdx);
  var tgtLetter = indexToLetter(tgtIdx);
  var srcUrl = faceSwap.sourcePreviews[srcIdx] || '';
  var tgtUrl = faceSwap.targetPreviews[tgtIdx] || '';
  return '<div class="fs-confirm-panel">' +
    '<div class="fs-confirm-faces">' +
    '<div class="fs-confirm-face"><img src="' + srcUrl + '" alt="Source ' + srcLetter + '" /><span>Source ' + srcLetter + '</span></div>' +
    '<div class="fs-confirm-arrow">&rarr;</div>' +
    '<div class="fs-confirm-face"><img src="' + tgtUrl + '" alt="Target ' + tgtLetter + '" /><span>Target ' + tgtLetter + '</span></div>' +
    '</div>' +
    '<p>You want to swap Source Face <b>' + srcLetter + '</b> onto Target Face <b>' + tgtLetter + '</b> &mdash; is this correct? <b>(yes/no)</b></p>' +
    '</div>';
}

function handleFaceSwapCommand(text) {
  var trimmed = text.trim();
  var lower = trimmed.toLowerCase();

  addMessage('user', trimmed);

  if (faceSwap.step === 'confirming') {
    if (lower === 'yes' || lower === 'y') {
      var pm = faceSwap.pendingMapping;
      var replaced = pm.tgt in faceSwap.mappings;
      faceSwap.mappings[pm.tgt] = pm.src;
      var sl = indexToLetter(pm.src);
      var tl = indexToLetter(pm.tgt);
      addMessage('bot',
        (replaced ? 'Updated' : 'Saved') + ': Source Face <b>' + sl + '</b> &rarr; Target Face <b>' + tl + '</b>' +
        '<br><br>Add another mapping, or type <code>swap</code> to execute.'
      );
      renderFsMappings();
      faceSwap.step = 'mapping';
      faceSwap.pendingMapping = null;
    } else if (lower === 'no' || lower === 'n') {
      addMessage('bot', 'Mapping discarded. Enter a new mapping or type <code>swap</code> to execute.');
      faceSwap.step = 'mapping';
      faceSwap.pendingMapping = null;
    } else {
      addMessage('bot', 'Please type <b>yes</b> or <b>no</b> to confirm the mapping.');
    }
    document.getElementById('send-btn').disabled = false;
    return;
  }

  var cmd = lower.split(/\s+/)[0];

  if (cmd === 'swap' || cmd === 'run' || cmd === 'go') {
    executeFaceSwap();
    return;
  }
  if (cmd === 'cancel' || cmd === 'quit' || cmd === 'exit') {
    cancelFaceSwap();
    document.getElementById('send-btn').disabled = false;
    return;
  }
  if (cmd === 'list') {
    var ents = Object.entries(faceSwap.mappings);
    if (ents.length === 0) {
      addMessage('bot', 'No mappings set yet. Enter a mapping like <code>A to B</code>.');
    } else {
      var msg = '<b>' + ents.length + ' mapping(s):</b><br>';
      ents.sort(function(a, b) { return parseInt(a[0]) - parseInt(b[0]); });
      ents.forEach(function(p) {
        msg += 'Source Face <b>' + indexToLetter(parseInt(p[1])) + '</b> &rarr; Target Face <b>' + indexToLetter(parseInt(p[0])) + '</b><br>';
      });
      addMessage('bot', msg);
    }
    document.getElementById('send-btn').disabled = false;
    return;
  }
  if (cmd === 'remove') {
    var parts = trimmed.split(/\s+/);
    if (parts.length !== 2) {
      addMessage('bot', 'Usage: <code>remove &lt;target_letter&gt;</code> &mdash; e.g. <code>remove B</code>');
      document.getElementById('send-btn').disabled = false;
      return;
    }
    var rLetter = parts[1].toUpperCase();
    var ri = letterToIndex(rLetter);
    if (/^\d+$/.test(parts[1])) ri = parseInt(parts[1], 10);
    if (!(ri in faceSwap.mappings)) {
      addMessage('bot', 'No mapping for Target Face <b>' + (isNaN(letterToIndex(rLetter)) ? parts[1] : rLetter) + '</b>.');
      document.getElementById('send-btn').disabled = false;
      return;
    }
    delete faceSwap.mappings[ri];
    addMessage('bot', 'Removed mapping for Target Face <b>' + indexToLetter(ri) + '</b>.');
    renderFsMappings();
    document.getElementById('send-btn').disabled = false;
    return;
  }
  if (cmd === 'help') {
    addMessage('bot',
      '<div class="fs-instructions">' +
      '<div class="fs-instructions-title">Commands</div>' +
      '<ul>' +
      '<li><code>Source A to Target B</code> or <code>A to B</code> &mdash; map a face</li>' +
      '<li><code>remove B</code> &mdash; remove mapping for target face</li>' +
      '<li><code>list</code> &mdash; show current mappings</li>' +
      '<li><code>swap</code> &mdash; execute the face swap</li>' +
      '<li><code>cancel</code> &mdash; exit face swap mode</li>' +
      '</ul></div>'
    );
    document.getElementById('send-btn').disabled = false;
    return;
  }

  var mapping = parseMappingInput(trimmed);
  if (mapping) {
    if (mapping.src < 0 || mapping.src >= faceSwap.sourceCount) {
      addMessage('bot', 'Source face must be between <b>A</b> and <b>' + indexToLetter(faceSwap.sourceCount - 1) + '</b>.');
      document.getElementById('send-btn').disabled = false;
      return;
    }
    if (mapping.tgt < 0 || mapping.tgt >= faceSwap.targetCount) {
      addMessage('bot', 'Target face must be between <b>A</b> and <b>' + indexToLetter(faceSwap.targetCount - 1) + '</b>.');
      document.getElementById('send-btn').disabled = false;
      return;
    }
    faceSwap.pendingMapping = mapping;
    faceSwap.step = 'confirming';
    addMessage('bot', buildConfirmPanel(mapping.src, mapping.tgt));
    document.getElementById('send-btn').disabled = false;
    return;
  }

  addMessage('bot',
    'I didn\'t understand that. Try something like <code>A to B</code> or type <code>help</code> for commands.'
  );
  document.getElementById('send-btn').disabled = false;
}

async function executeFaceSwap() {
  var entries = Object.entries(faceSwap.mappings);
  if (entries.length === 0) {
    addMessage('bot', 'No mappings defined. Enter a mapping like <code>A to B</code> first.');
    document.getElementById('send-btn').disabled = false;
    return;
  }

  var ref = addMessage('bot', '<div class="fs-loading">Swapping ' + entries.length + ' face(s)&hellip; This may take a moment.</div>');

  var mappingsObj = {};
  entries.forEach(function(p) { mappingsObj[p[0]] = p[1]; });

  var formData = new FormData();
  formData.append('source_path', faceSwap.sourcePath);
  formData.append('target_path', faceSwap.targetPath);
  formData.append('mappings', JSON.stringify(mappingsObj));

  try {
    var res = await fetch('/api/face-swap/execute', { method: 'POST', body: formData });
    var data = await res.json();
    if (!res.ok || !data.success) {
      ref.bubbleEl.innerHTML = '<span class="fs-error">' + (data.error || 'Face swap failed') + '</span>';
      return;
    }
    ref.bubbleEl.innerHTML = 'Face swap complete!';
    var imgWrap = document.createElement('div');
    imgWrap.className = 'result-image';
    imgWrap.innerHTML =
      '<img src="' + data.output_url + '" alt="Face swap result" />' +
      '<div class="result-image-footer">' +
      '<span>Face Swap Output</span>' +
      '<a class="dl-btn" href="' + data.output_url + '" download target="_blank" rel="noopener">Download</a>' +
      '</div>';
    ref.contentEl.insertBefore(imgWrap, ref.bubbleEl);

    faceSwap.active = false;
    faceSwap.step = null;
    scrollBottom();
  } catch (err) {
    ref.bubbleEl.innerHTML = '<span class="fs-error">Error: ' + err.message + '</span>';
  } finally {
    document.getElementById('send-btn').disabled = false;
  }
}

function cancelFaceSwap() {
  faceSwap.active = false;
  faceSwap.step = null;
  faceSwap.mappings = {};
  faceSwap.pendingMapping = null;
  addMessage('bot', 'Face swap cancelled.');
}

function newChat() {
  document.getElementById('messages').innerHTML = '';
  document.getElementById('messages').style.display = 'none';
  document.getElementById('welcome-screen').style.display = 'flex';
  document.getElementById('file-strip').innerHTML = '';
  state.files = [];
  state.messages = [];
  state.sessionId = null;
  faceSwap.active = false;
  faceSwap.step = null;
  faceSwap.mappings = {};
  faceSwap.pendingMapping = null;
  if (pipeline.pollTimer) { clearInterval(pipeline.pollTimer); pipeline.pollTimer = null; }
  pipeline.id = null;
  pipeline.approvedSet = new Set();
  pipeline.mode = 'manual';
  var pp = document.getElementById('pipeline-panel');
  if (pp) { pp.style.display = 'none'; pp.innerHTML = ''; }
  const input = document.getElementById('chat-input');
  input.value = '';
  input.style.height = 'auto';
  document.getElementById('send-btn').disabled = true;
  var modeToggleReset = document.getElementById('pipeline-mode-toggle');
  if (modeToggleReset) modeToggleReset.classList.remove('visible');
  setPipelineMode('manual');
}

function clearChat() {
  newChat();
}

function sleep(ms) {
  return new Promise(r => setTimeout(r, ms));
}

// ── Agentic Video Pipeline UI ─────────────────────────────────────────────────

var pipeline = {
  id: null,
  pollTimer: null,
  approvedSet: new Set(),
  mode: 'manual',
};

function onPipelineStarted(pipelineId, responseText, mode) {
  pipeline.id = pipelineId;
  pipeline.approvedSet = new Set();
  pipeline.mode = mode || 'manual';
  showChat();
  addMessage('bot', responseText || 'Planning scenes... Generating images now.');
  renderPipelineLoadingState();
  pipeline.pollTimer = setInterval(function() { pollPipelineStatus(pipelineId); }, 2000);
}

async function pollPipelineStatus(pipelineId) {
  try {
    var res = await fetch('/pipeline/' + pipelineId + '/status');
    if (!res.ok) return;
    var pState = await res.json();

    if (pState.status === 'images_ready' && pipeline.mode === 'manual') {
      clearInterval(pipeline.pollTimer);
      pipeline.pollTimer = null;
      renderReviewPanel(pState);
    } else if (pState.status === 'images_ready' && pipeline.mode === 'auto') {
      renderAutoProgress('Images generated. Running quality checks...');
    } else if (pState.status === 'qa_checking') {
      renderAutoProgress('Running character consistency QA checks...');
    } else if (pState.status === 'qa_passed') {
      renderAutoProgress('QA passed. Generating video clips — this may take a few minutes...');
    } else if (pState.status === 'approved' || pState.status === 'clips_ready') {
      var doneClips = (pState.scenes || []).filter(function(s) { return s.status === 'clip_ready'; }).length;
      var totalScenes = (pState.scenes || []).length;
      renderAutoProgress('Generating video clips... (' + doneClips + '/' + totalScenes + ' done)');
    } else if (pState.status === 'done') {
      clearInterval(pipeline.pollTimer);
      pipeline.pollTimer = null;
      renderFinalVideo(pState);
    } else if (pState.status === 'failed') {
      clearInterval(pipeline.pollTimer);
      pipeline.pollTimer = null;
      renderPipelineError('Something went wrong. Please try again.');
    }
  } catch (err) {
    console.error('[Pipeline] poll error:', err);
  }
}

function getPipelinePanel() {
  return document.getElementById('pipeline-panel');
}

function renderPipelineLoadingState() {
  var panel = getPipelinePanel();
  panel.style.display = 'block';
  if (pipeline.mode === 'auto') {
    panel.innerHTML =
      '<div class="auto-progress-wrap">' +
      '<div class="auto-progress-header">Auto Mode</div>' +
      '<div class="auto-progress-step active" id="auto-step-images">Generating scene images...</div>' +
      '<div class="auto-progress-step" id="auto-step-qa">Character consistency QA</div>' +
      '<div class="auto-progress-step" id="auto-step-video">Generating video clips</div>' +
      '<div class="auto-progress-step" id="auto-step-merge">Merging final video</div>' +
      '</div>';
  } else {
    panel.innerHTML = '<div class="pipeline-status-msg">Generating scene images, please wait...</div>';
  }
  scrollBottom();
}

function renderAutoProgress(message) {
  var panel = getPipelinePanel();
  if (!panel || panel.style.display === 'none') return;

  var stepImages = document.getElementById('auto-step-images');
  var stepQa = document.getElementById('auto-step-qa');
  var stepVideo = document.getElementById('auto-step-video');
  var stepMerge = document.getElementById('auto-step-merge');

  if (!stepImages) {
    panel.innerHTML = '<div class="pipeline-status-msg">' + escapeHtml(message) + '</div>';
    return;
  }

  // Update steps based on message content
  if (message.indexOf('quality checks') !== -1 || message.indexOf('QA check') !== -1) {
    stepImages.className = 'auto-progress-step done';
    stepImages.textContent = 'Images generated';
    stepQa.className = 'auto-progress-step active';
    stepQa.textContent = message;
  } else if (message.indexOf('QA passed') !== -1) {
    stepImages.className = 'auto-progress-step done';
    stepImages.textContent = 'Images generated';
    stepQa.className = 'auto-progress-step done';
    stepQa.textContent = 'QA passed';
    stepVideo.className = 'auto-progress-step active';
    stepVideo.textContent = message;
  } else if (message.indexOf('video clips') !== -1) {
    stepImages.className = 'auto-progress-step done';
    stepImages.textContent = 'Images generated';
    stepQa.className = 'auto-progress-step done';
    stepQa.textContent = 'QA passed';
    stepVideo.className = 'auto-progress-step active';
    stepVideo.textContent = message;
  } else if (message.indexOf('Merging') !== -1) {
    stepImages.className = 'auto-progress-step done';
    stepQa.className = 'auto-progress-step done';
    stepVideo.className = 'auto-progress-step done';
    stepMerge.className = 'auto-progress-step active';
    stepMerge.textContent = message;
  }
  scrollBottom();
}

function buildSceneCardHTML(sceneId, imageUrl, promptText) {
  return (
    '<img src="' + imageUrl + '" alt="Scene ' + sceneId + '" />' +
    '<p class="scene-prompt">' + escapeHtml(promptText) + '</p>' +
    '<div class="scene-actions">' +
    '<button class="btn-approve" onclick="toggleApprove(' + sceneId + ', this)">Approve</button>' +
    '<button class="btn-scene-regen" onclick="regenerateScene(' + sceneId + ')">Regenerate</button>' +
    '<button class="btn-scene-edit" onclick="showEditInput(' + sceneId + ')">Edit</button>' +
    '</div>' +
    '<div class="scene-edit-box" id="edit-box-' + sceneId + '" style="display:none;">' +
    '<textarea class="scene-edit-input" id="edit-input-' + sceneId + '" placeholder="Describe your edit (e.g. change the shoe color to pink for the man)" rows="2"></textarea>' +
    '<div class="scene-edit-actions">' +
    '<button class="btn-edit-submit" onclick="submitSceneEdit(' + sceneId + ')">Apply Edit</button>' +
    '<button class="btn-edit-cancel" onclick="cancelEditInput(' + sceneId + ')">Cancel</button>' +
    '</div>' +
    '</div>'
  );
}

function renderReviewPanel(state) {
  pipeline.approvedSet = new Set();
  var panel = getPipelinePanel();

  var cards = state.scenes.map(function(scene) {
    if (scene.status === 'failed') {
      return (
        '<div class="scene-card scene-failed" id="scene-card-' + scene.id + '" data-prompt="' + escapeHtml(scene.prompt) + '">' +
        '<div class="scene-fail-msg">Image generation failed.<br/>' +
        '<button class="btn-scene-regen" onclick="regenerateScene(' + scene.id + ')">Retry</button>' +
        '</div>' +
        '<p class="scene-prompt">' + escapeHtml(scene.prompt) + '</p>' +
        '</div>'
      );
    }
    return (
      '<div class="scene-card" id="scene-card-' + scene.id + '" data-prompt="' + escapeHtml(scene.prompt) + '">' +
      buildSceneCardHTML(scene.id, scene.image_url, scene.prompt) +
      '</div>'
    );
  }).join('');

  panel.innerHTML =
    '<div class="review-header">' +
    '<h3>Review your scenes</h3>' +
    '<p>Approve the ones you want in the final video.</p>' +
    '</div>' +
    '<div class="scene-grid">' + cards + '</div>' +
    '<div class="review-footer">' +
    '<button class="btn-proceed-all" onclick="approveAll()">Proceed with all</button>' +
    '<button class="btn-proceed-selected" onclick="approveSelected()">Proceed with approved</button>' +
    '</div>';

  scrollBottom();
}

function escapeHtml(str) {
  return (str || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function toggleApprove(sceneId, btn) {
  var card = document.getElementById('scene-card-' + sceneId);
  if (pipeline.approvedSet.has(sceneId)) {
    pipeline.approvedSet.delete(sceneId);
    btn.textContent = 'Approve';
    if (card) card.classList.remove('approved');
  } else {
    pipeline.approvedSet.add(sceneId);
    btn.textContent = 'Approved';
    if (card) card.classList.add('approved');
  }
}

function approveAll() {
  var allIds = Array.from(document.querySelectorAll('.scene-card'))
    .map(function(el) { return parseInt(el.id.replace('scene-card-', ''), 10); })
    .filter(function(id) { return !isNaN(id); });
  if (allIds.length === 0) {
    addMessage('bot', 'No scenes available to approve.');
    return;
  }
  submitApproval(allIds);
}

function approveSelected() {
  if (pipeline.approvedSet.size === 0) {
    addMessage('bot', 'Please approve at least one scene first.');
    return;
  }
  submitApproval(Array.from(pipeline.approvedSet));
}

async function submitApproval(approvedIds) {
  var panel = getPipelinePanel();
  panel.innerHTML = '<div class="pipeline-status-msg">Generating video clips... this may take a few minutes.</div>';

  try {
    await fetch('/pipeline/' + pipeline.id + '/approve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ approved_scene_ids: approvedIds }),
    });
  } catch (err) {
    renderPipelineError('Failed to submit approval: ' + err.message);
    return;
  }

  // Resume polling — waiting for 'done' status
  pipeline.pollTimer = setInterval(function() { pollPipelineStatus(pipeline.id); }, 3000);
}

async function regenerateScene(sceneId) {
  var card = document.getElementById('scene-card-' + sceneId);
  if (card) card.innerHTML = '<div class="scene-regen-msg">Regenerating...</div>';

  try {
    await fetch('/pipeline/' + pipeline.id + '/regenerate/' + sceneId, { method: 'POST' });
  } catch (err) {
    if (card) card.innerHTML = '<div class="scene-fail-msg">Regeneration request failed.</div>';
    return;
  }

  // Poll just this scene until it's generated
  var checkTimer = setInterval(async function() {
    try {
      var res = await fetch('/pipeline/' + pipeline.id + '/status');
      var state = await res.json();
      var scene = (state.scenes || []).find(function(s) { return s.id === sceneId; });
      if (!scene) return;
      if (scene.status === 'generated' && scene.image_url) {
        clearInterval(checkTimer);
        var card2 = document.getElementById('scene-card-' + sceneId);
        if (card2) {
          card2.className = 'scene-card';
          var promptText = card2.dataset.prompt || scene.prompt || '';
          card2.setAttribute('data-prompt', escapeHtml(promptText));
          card2.innerHTML = buildSceneCardHTML(sceneId, scene.image_url, promptText);
        }
      } else if (scene.status === 'failed') {
        clearInterval(checkTimer);
        var card3 = document.getElementById('scene-card-' + sceneId);
        if (card3) {
          card3.className = 'scene-card scene-failed';
          card3.innerHTML =
            '<div class="scene-fail-msg">Failed again.<br/>' +
            '<button class="btn-scene-regen" onclick="regenerateScene(' + sceneId + ')">Retry</button>' +
            '</div>' +
            '<p class="scene-prompt">' + escapeHtml(scene.prompt) + '</p>';
        }
      }
    } catch (err) {
      console.error('[Pipeline] regen poll error:', err);
    }
  }, 2000);
}

function showEditInput(sceneId) {
  var box = document.getElementById('edit-box-' + sceneId);
  if (box) {
    box.style.display = 'block';
    var input = document.getElementById('edit-input-' + sceneId);
    if (input) input.focus();
  }
}

function cancelEditInput(sceneId) {
  var box = document.getElementById('edit-box-' + sceneId);
  if (box) box.style.display = 'none';
}

async function submitSceneEdit(sceneId) {
  var inputEl = document.getElementById('edit-input-' + sceneId);
  var editPrompt = inputEl ? inputEl.value.trim() : '';
  if (!editPrompt) return;

  var box = document.getElementById('edit-box-' + sceneId);
  if (box) box.innerHTML = '<div class="scene-edit-loading">Applying edit\u2026 this may take a moment.</div>';

  try {
    var res = await fetch('/pipeline/' + pipeline.id + '/edit/' + sceneId, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ edit_prompt: editPrompt }),
    });
    var data = await res.json();
    if (!res.ok || !data.success) {
      var errBox = document.getElementById('edit-box-' + sceneId);
      if (errBox) errBox.innerHTML = '<div class="scene-fail-msg">' + escapeHtml(data.error || 'Edit failed') + '</div>';
      return;
    }
    var card = document.getElementById('scene-card-' + sceneId);
    if (card) {
      var promptText = card.dataset.prompt || '';
      card.className = 'scene-card';
      // Remove previous approval if any
      pipeline.approvedSet.delete(sceneId);
      card.innerHTML = buildSceneCardHTML(sceneId, data.image_url, promptText);
    }
  } catch (err) {
    var errBox2 = document.getElementById('edit-box-' + sceneId);
    if (errBox2) errBox2.innerHTML = '<div class="scene-fail-msg">Error: ' + escapeHtml(err.message) + '</div>';
  }
}

function renderFinalVideo(state) {
  var panel = getPipelinePanel();
  var videoUrl = state.final_video_url || ('/api/output?file=final_' + pipeline.id + '.mp4');
  panel.innerHTML =
    '<div class="final-video-wrap">' +
    '<h3>Your video is ready!</h3>' +
    '<video controls src="' + videoUrl + '" style="max-width:100%;border-radius:8px;"></video>' +
    '<div class="result-image-footer">' +
    '<span>Final Video</span>' +
    '<a class="dl-btn" href="' + videoUrl + '" download target="_blank" rel="noopener">Download</a>' +
    '</div>' +
    '</div>';
  scrollBottom();
}

function renderPipelineError(msg) {
  var panel = getPipelinePanel();
  panel.innerHTML = '<div class="pipeline-error-msg">' + escapeHtml(msg || 'Something went wrong. Please try again.') + '</div>';
}

// ── End Agentic Video Pipeline UI ─────────────────────────────────────────────

