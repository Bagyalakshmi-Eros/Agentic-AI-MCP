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

function _generatingHTML(text) {
  return '<div class="generating-indicator">' +
    '<div class="generating-spinner"></div>' +
    '<span class="generating-text">' + (text || 'Generating') +
    '<span class="generating-dots"><span></span><span></span><span></span></span>' +
    '</span></div>';
}

function _pipelineLoadingHTML(text) {
  return '<div class="pipeline-loading-indicator">' +
    '<div class="pipeline-spinner"></div>' +
    '<div class="pipeline-loading-text">' + (text || 'Processing') +
    '<span class="generating-dots"><span></span><span></span><span></span></span>' +
    '</div></div>';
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

  var typingRef = addMessage('bot', _generatingHTML('Processing your request'));

  const formData = new FormData();
  formData.append('message', text || '(file attached)');
  if (state.sessionId) formData.append('session_id', state.sessionId);
  if (sentFiles.length > 0) formData.append('file', sentFiles[0]);
  formData.append('pipeline_mode', state.pipelineMode);

  try {
    const res = await fetch('/api/chat', { method: 'POST', body: formData });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      typingRef.bubbleEl.innerHTML = 'Error: ' + (data.detail || res.statusText);
      return;
    }
    state.sessionId = data.session_id || state.sessionId;
    if (data.face_swap_start) {
      if (typingRef.bubbleEl.parentElement) typingRef.bubbleEl.parentElement.parentElement.remove();
      startFaceSwap(data.response_text);
      return;
    }
    if (data.pipeline_started && data.pipeline_id) {
      if (typingRef.bubbleEl.parentElement) typingRef.bubbleEl.parentElement.parentElement.remove();
      onPipelineStarted(data.pipeline_id, data.response_text, data.pipeline_mode || state.pipelineMode);
      return;
    }
    const firstImage = data.output_images && data.output_images[0];
    const firstAudio = data.output_audios && data.output_audios[0];
    const firstVideo = data.output_videos && data.output_videos[0];
    if (firstImage || firstAudio || firstVideo) {
      if (typingRef.bubbleEl.parentElement) typingRef.bubbleEl.parentElement.parentElement.remove();
      const extras = {};
      if (firstImage) extras.resultImage = firstImage;
      if (firstAudio) extras.resultAudio = firstAudio;
      if (firstVideo) extras.resultVideo = firstVideo;
      addMessage('bot', data.response_text || 'Done.', extras);
    } else {
      typingRef.bubbleEl.innerHTML = data.response_text || 'Done.';
    }
  } catch (err) {
    typingRef.bubbleEl.innerHTML = 'Error: ' + (err.message || 'Network error');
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

  var ref = addMessage('bot', _generatingHTML('Detecting faces in both images'));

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

  var ref = addMessage('bot', _generatingHTML('Swapping ' + entries.length + ' face(s) — this may take a moment'));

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
  pipeline.startMsgRow = null;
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
  clipApprovedSet: new Set(),
  mode: 'manual',
  startMsgRow: null,
};

function _removePipelineStartMsg() {
  if (pipeline.startMsgRow) {
    try { pipeline.startMsgRow.remove(); } catch (e) {}
    pipeline.startMsgRow = null;
  }
}

function onPipelineStarted(pipelineId, responseText, mode) {
  pipeline.id = pipelineId;
  pipeline.approvedSet = new Set();
  pipeline.mode = mode || 'manual';
  showChat();
  var ref = addMessage('bot', responseText || 'Planning scenes... Generating images now.');
  pipeline.startMsgRow = ref.bubbleEl.parentElement ? ref.bubbleEl.parentElement.parentElement : null;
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
    } else if (pState.status === 'approved' && pipeline.mode === 'manual') {
      var doneClips = (pState.scenes || []).filter(function(s) { return s.status === 'clip_ready'; }).length;
      var totalScenes = (pState.scenes || []).length;
      var panel = getPipelinePanel();
      panel.innerHTML = _pipelineLoadingHTML('Generating video clips (' + doneClips + '/' + totalScenes + ' done)');
    } else if (pState.status === 'clips_ready' && pipeline.mode === 'manual') {
      clearInterval(pipeline.pollTimer);
      pipeline.pollTimer = null;
      renderClipReviewPanel(pState);
    } else if (pState.status === 'approved' || pState.status === 'clips_ready') {
      var doneClips2 = (pState.scenes || []).filter(function(s) { return s.status === 'clip_ready'; }).length;
      var totalScenes2 = (pState.scenes || []).length;
      renderAutoProgress('Generating video clips... (' + doneClips2 + '/' + totalScenes2 + ' done)');
    } else if (pState.status === 'merging') {
      if (pipeline.mode === 'manual') {
        var panel2 = getPipelinePanel();
        panel2.innerHTML = _pipelineLoadingHTML('Merging clips into final video');
      } else {
        renderAutoProgress('Merging final video...');
      }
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
    panel.innerHTML = _pipelineLoadingHTML('Generating scene images, please wait');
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
  _removePipelineStartMsg();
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
  _removePipelineStartMsg();
  var panel = getPipelinePanel();
  panel.innerHTML = _pipelineLoadingHTML('Generating video clips — this may take a few minutes');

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

// ── Clip Review UI ────────────────────────────────────────────────────────────

function buildClipCardHTML(sceneId, clipUrl, promptText) {
  return (
    '<div class="clip-video-wrap" id="clip-video-wrap-' + sceneId + '">' +
    '<video controls src="' + clipUrl + '" style="width:100%;display:block;border-radius:0;"></video>' +
    '<div class="clip-regen-overlay" id="clip-overlay-' + sceneId + '" style="display:none;">' +
    '<div class="clip-regen-spinner"></div>' +
    '<span class="clip-regen-overlay-msg">Regenerating...</span>' +
    '</div>' +
    '</div>' +
    '<p class="scene-prompt">' + escapeHtml(promptText) + '</p>' +
    '<div class="scene-actions" id="clip-actions-' + sceneId + '">' +
    '<button class="btn-approve" onclick="toggleClipApprove(' + sceneId + ', this)">Approve</button>' +
    '<button class="btn-scene-regen" onclick="showClipRegenInput(' + sceneId + ')">Regenerate</button>' +
    '</div>' +
    '<div class="clip-regen-box" id="clip-regen-box-' + sceneId + '" style="display:none;">' +
    '<textarea class="scene-edit-input" id="clip-regen-input-' + sceneId + '" rows="2" placeholder="Describe what to change (e.g. make it daytime, add more movement)"></textarea>' +
    '<div class="scene-edit-actions">' +
    '<button class="btn-edit-submit" onclick="submitClipRegenInput(' + sceneId + ')">Regenerate</button>' +
    '<button class="btn-edit-cancel" onclick="cancelClipRegenInput(' + sceneId + ')">Cancel</button>' +
    '</div>' +
    '</div>'
  );
}

function renderClipReviewPanel(state) {
  _removePipelineStartMsg();
  pipeline.clipApprovedSet = new Set();
  var panel = getPipelinePanel();

  // Sort scenes by id so they display in story order
  var sortedScenes = (state.scenes || []).slice().sort(function(a, b) { return a.id - b.id; });

  var cards = sortedScenes.map(function(scene) {
    var sceneLabel = 'Scene ' + (scene.id + 1);
    if (scene.status === 'failed') {
      return (
        '<div class="scene-card scene-failed" id="clip-card-' + scene.id + '" data-prompt="' + escapeHtml(scene.prompt) + '">' +
        '<div class="clip-label">' + escapeHtml(sceneLabel) + '</div>' +
        '<div class="scene-fail-msg">Clip generation failed.</div>' +
        '<p class="scene-prompt">' + escapeHtml(scene.prompt) + '</p>' +
        '<div class="scene-actions" id="clip-actions-' + scene.id + '">' +
        '<button class="btn-scene-regen" onclick="showClipRegenInput(' + scene.id + ')">Retry with changes</button>' +
        '</div>' +
        '<div class="clip-regen-box" id="clip-regen-box-' + scene.id + '" style="display:none;">' +
        '<textarea class="scene-edit-input" id="clip-regen-input-' + scene.id + '" rows="2" placeholder="Describe what to change (optional — leave blank to retry as-is)"></textarea>' +
        '<div class="scene-edit-actions">' +
        '<button class="btn-edit-submit" onclick="submitClipRegenInput(' + scene.id + ')">Regenerate</button>' +
        '<button class="btn-edit-cancel" onclick="cancelClipRegenInput(' + scene.id + ')">Cancel</button>' +
        '</div>' +
        '</div>' +
        '</div>'
      );
    }
    if (!scene.clip_url) {
      return (
        '<div class="scene-card" id="clip-card-' + scene.id + '" data-prompt="' + escapeHtml(scene.prompt) + '">' +
        '<div class="clip-label">' + escapeHtml(sceneLabel) + '</div>' +
        '<div class="scene-regen-msg">Clip not available.</div>' +
        '</div>'
      );
    }
    return (
      '<div class="scene-card" id="clip-card-' + scene.id + '" data-prompt="' + escapeHtml(scene.prompt) + '">' +
      '<div class="clip-label">' + escapeHtml(sceneLabel) + '</div>' +
      buildClipCardHTML(scene.id, scene.clip_url, scene.prompt) +
      '</div>'
    );
  }).join('');

  panel.innerHTML =
    '<div class="review-header">' +
    '<h3>Review your clips</h3>' +
    '<p>Approve the clips you want in the final video, then click Merge &amp; Export.</p>' +
    '</div>' +
    '<div class="scene-grid">' + cards + '</div>' +
    '<div class="review-footer">' +
    '<button class="btn-proceed-all" onclick="approveAllClips()">Approve All &amp; Merge</button>' +
    '<button class="btn-proceed-selected" onclick="mergeSelectedClips()">Merge Approved</button>' +
    '</div>';

  scrollBottom();
}

function toggleClipApprove(sceneId, btn) {
  var card = document.getElementById('clip-card-' + sceneId);
  if (pipeline.clipApprovedSet.has(sceneId)) {
    pipeline.clipApprovedSet.delete(sceneId);
    btn.textContent = 'Approve';
    if (card) card.classList.remove('approved');
  } else {
    pipeline.clipApprovedSet.add(sceneId);
    btn.textContent = 'Approved';
    if (card) card.classList.add('approved');
  }
}

function approveAllClips() {
  var allIds = Array.from(document.querySelectorAll('[id^="clip-card-"]'))
    .map(function(el) { return parseInt(el.id.replace('clip-card-', ''), 10); })
    .filter(function(id) { return !isNaN(id); });
  if (allIds.length === 0) {
    addMessage('bot', 'No clips available to merge.');
    return;
  }
  submitClipApproval(allIds);
}

function mergeSelectedClips() {
  if (!pipeline.clipApprovedSet || pipeline.clipApprovedSet.size === 0) {
    addMessage('bot', 'Please approve at least one clip first.');
    return;
  }
  submitClipApproval(Array.from(pipeline.clipApprovedSet));
}

async function submitClipApproval(approvedIds) {
  var panel = getPipelinePanel();
  panel.innerHTML = _pipelineLoadingHTML('Merging clips into final video');

  try {
    await fetch('/pipeline/' + pipeline.id + '/approve-clips', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ approved_scene_ids: approvedIds }),
    });
  } catch (err) {
    renderPipelineError('Failed to start merge: ' + err.message);
    return;
  }

  // Resume polling — waiting for 'done' status
  pipeline.pollTimer = setInterval(function() { pollPipelineStatus(pipeline.id); }, 3000);
}

function showClipRegenInput(sceneId) {
  var box = document.getElementById('clip-regen-box-' + sceneId);
  if (box) {
    box.style.display = 'block';
    var input = document.getElementById('clip-regen-input-' + sceneId);
    if (input) input.focus();
  }
}

function cancelClipRegenInput(sceneId) {
  var box = document.getElementById('clip-regen-box-' + sceneId);
  if (box) {
    box.style.display = 'none';
    var input = document.getElementById('clip-regen-input-' + sceneId);
    if (input) input.value = '';
  }
}

async function submitClipRegenInput(sceneId) {
  var inputEl = document.getElementById('clip-regen-input-' + sceneId);
  var instruction = inputEl ? inputEl.value.trim() : '';

  // Hide the input box
  cancelClipRegenInput(sceneId);

  // Remove from approved set while regenerating
  if (pipeline.clipApprovedSet) pipeline.clipApprovedSet.delete(sceneId);

  // Show overlay over the video (if video exists), disable action buttons
  var overlay = document.getElementById('clip-overlay-' + sceneId);
  var actions = document.getElementById('clip-actions-' + sceneId);
  if (overlay) overlay.style.display = 'flex';
  if (actions) {
    var btns = actions.querySelectorAll('button');
    btns.forEach(function(b) { b.disabled = true; });
  }

  try {
    await fetch('/pipeline/' + pipeline.id + '/regenerate-clip/' + sceneId, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ instruction: instruction }),
    });
  } catch (err) {
    _onClipRegenFailed(sceneId, 'Request failed: ' + err.message);
    return;
  }

  // Poll for completion
  var checkTimer = setInterval(async function() {
    try {
      var res = await fetch('/pipeline/' + pipeline.id + '/status');
      var state = await res.json();
      var scene = (state.scenes || []).find(function(s) { return s.id === sceneId; });
      if (!scene) return;

      if (scene.status === 'clip_ready' && scene.clip_url) {
        clearInterval(checkTimer);
        var card = document.getElementById('clip-card-' + sceneId);
        if (card) {
          // Swap only the video src — keep the rest of the card intact
          var video = card.querySelector('video');
          if (video) {
            video.src = scene.clip_url;
            video.load();
          } else {
            // Card was a failed card with no video; rebuild it fully
            card.className = 'scene-card';
            var pt = card.dataset.prompt || scene.prompt || '';
            card.innerHTML =
              '<div class="clip-label">Scene ' + (sceneId + 1) + '</div>' +
              buildClipCardHTML(sceneId, scene.clip_url, pt);
            return;
          }
          // Hide overlay, re-enable actions
          var ov = document.getElementById('clip-overlay-' + sceneId);
          if (ov) ov.style.display = 'none';
          var act = document.getElementById('clip-actions-' + sceneId);
          if (act) {
            act.querySelectorAll('button').forEach(function(b) { b.disabled = false; });
          }
          card.className = 'scene-card';
        }
      } else if (scene.status === 'failed') {
        clearInterval(checkTimer);
        _onClipRegenFailed(sceneId, 'Generation failed. Try again.');
      }
      // status === 'regenerating' → keep polling silently
    } catch (err) {
      console.error('[Pipeline] clip regen poll error:', err);
    }
  }, 3000);
}

function _onClipRegenFailed(sceneId, msg) {
  // Hide overlay, re-enable actions, show error in the regen box
  var overlay = document.getElementById('clip-overlay-' + sceneId);
  if (overlay) overlay.style.display = 'none';
  var actions = document.getElementById('clip-actions-' + sceneId);
  if (actions) actions.querySelectorAll('button').forEach(function(b) { b.disabled = false; });
  var box = document.getElementById('clip-regen-box-' + sceneId);
  if (box) {
    box.style.display = 'block';
    var input = document.getElementById('clip-regen-input-' + sceneId);
    if (input) input.placeholder = msg;
  }
}

// ── End Clip Review UI ────────────────────────────────────────────────────────

function renderPipelineError(msg) {
  var panel = getPipelinePanel();
  panel.innerHTML = '<div class="pipeline-error-msg">' + escapeHtml(msg || 'Something went wrong. Please try again.') + '</div>';
}

// ── End Agentic Video Pipeline UI ─────────────────────────────────────────────

// ============================================================================
// EROS UNIVERSE THEME — THREE.JS ANIMATED BACKGROUND
// ============================================================================

function initThreeBackground() {
    var canvas = document.getElementById('canvas-background');
    if (!canvas || typeof THREE === 'undefined') return;

    var scene = new THREE.Scene();
    var camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);

    var renderer = new THREE.WebGLRenderer({
        canvas: canvas,
        alpha: true,
        antialias: true
    });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

    var particlesCount = 120;
    var positions = new Float32Array(particlesCount * 3);
    var colors = new Float32Array(particlesCount * 3);
    var velocities = [];

    var limeColor = new THREE.Color(0xA9E027);
    var cyanColor = new THREE.Color(0x00A2FF);

    for (var i = 0; i < particlesCount; i++) {
        var i3 = i * 3;
        positions[i3]     = (Math.random() - 0.5) * 30;
        positions[i3 + 1] = (Math.random() - 0.5) * 30;
        positions[i3 + 2] = (Math.random() - 0.5) * 20;

        velocities.push({
            x: (Math.random() - 0.5) * 0.015,
            y: (Math.random() - 0.5) * 0.015,
            z: (Math.random() - 0.5) * 0.01
        });

        var t = Math.random();
        var color = new THREE.Color().lerpColors(limeColor, cyanColor, t);
        colors[i3]     = color.r;
        colors[i3 + 1] = color.g;
        colors[i3 + 2] = color.b;
    }

    var particlesGeometry = new THREE.BufferGeometry();
    particlesGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    particlesGeometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    var particlesMaterial = new THREE.PointsMaterial({
        size: 0.1,
        vertexColors: true,
        transparent: true,
        opacity: 0.6,
        blending: THREE.AdditiveBlending,
        sizeAttenuation: true
    });

    var particles = new THREE.Points(particlesGeometry, particlesMaterial);
    scene.add(particles);

    var shapes = [];

    var torusGeo = new THREE.TorusGeometry(2.5, 0.2, 16, 80);
    var torusMat = new THREE.MeshBasicMaterial({ color: 0xA9E027, wireframe: true, transparent: true, opacity: 0.08 });
    var torus = new THREE.Mesh(torusGeo, torusMat);
    torus.position.set(-9, 3, -8);
    scene.add(torus);
    shapes.push(torus);

    var icoGeo = new THREE.IcosahedronGeometry(1.8, 0);
    var icoMat = new THREE.MeshBasicMaterial({ color: 0x00A2FF, wireframe: true, transparent: true, opacity: 0.1 });
    var ico = new THREE.Mesh(icoGeo, icoMat);
    ico.position.set(9, -4, -10);
    scene.add(ico);
    shapes.push(ico);

    var octGeo = new THREE.OctahedronGeometry(1.2, 0);
    var octMat = new THREE.MeshBasicMaterial({ color: 0xA9E027, wireframe: true, transparent: true, opacity: 0.06 });
    var oct = new THREE.Mesh(octGeo, octMat);
    oct.position.set(4, 6, -12);
    scene.add(oct);
    shapes.push(oct);

    var ringGeo = new THREE.RingGeometry(1.5, 2, 32);
    var ringMat = new THREE.MeshBasicMaterial({ color: 0x00A2FF, wireframe: true, transparent: true, opacity: 0.06, side: THREE.DoubleSide });
    var ring = new THREE.Mesh(ringGeo, ringMat);
    ring.position.set(-6, -5, -10);
    scene.add(ring);
    shapes.push(ring);

    camera.position.z = 12;

    var mouseX = 0, mouseY = 0;
    document.addEventListener('mousemove', function(e) {
        mouseX = (e.clientX / window.innerWidth) * 2 - 1;
        mouseY = -(e.clientY / window.innerHeight) * 2 + 1;
    });

    var clock = new THREE.Clock();

    function animate() {
        requestAnimationFrame(animate);
        var elapsed = clock.getElapsedTime();

        var pos = particles.geometry.attributes.position.array;
        for (var j = 0; j < particlesCount; j++) {
            var j3 = j * 3;
            pos[j3]     += velocities[j].x;
            pos[j3 + 1] += velocities[j].y;
            pos[j3 + 2] += velocities[j].z;

            if (Math.abs(pos[j3]) > 15)     velocities[j].x *= -1;
            if (Math.abs(pos[j3 + 1]) > 15) velocities[j].y *= -1;
            if (Math.abs(pos[j3 + 2]) > 10) velocities[j].z *= -1;
        }
        particles.geometry.attributes.position.needsUpdate = true;

        particles.rotation.y = elapsed * 0.02;
        particles.rotation.x = Math.sin(elapsed * 0.01) * 0.1;

        shapes.forEach(function(shape, idx) {
            shape.rotation.x = elapsed * (0.08 + idx * 0.03);
            shape.rotation.y = elapsed * (0.12 + idx * 0.02);
            shape.rotation.z = elapsed * 0.05;
            shape.position.y += Math.sin(elapsed * 0.5 + idx) * 0.002;
        });

        camera.position.x += (mouseX * 0.6 - camera.position.x) * 0.03;
        camera.position.y += (mouseY * 0.6 - camera.position.y) * 0.03;
        camera.lookAt(scene.position);

        renderer.render(scene, camera);
    }

    animate();

    window.addEventListener('resize', function() {
        camera.aspect = window.innerWidth / window.innerHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, window.innerHeight);
    });
}

// ============================================================================
// EROS UNIVERSE THEME — TOAST NOTIFICATIONS
// ============================================================================

function showToast(message, type) {
    type = type || 'info';
    var container = document.getElementById('toastContainer');
    if (!container) return;

    var toast = document.createElement('div');
    toast.className = 'toast toast-' + type;

    var icons = {
        success: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="toast-icon" style="color: var(--status-success);"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
        error: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="toast-icon" style="color: var(--status-error);"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>',
        warning: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="toast-icon" style="color: var(--status-warning);"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
        info: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="toast-icon" style="color: var(--eros-cyan);"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
    };

    toast.innerHTML = (icons[type] || icons.info) + '<span>' + message + '</span>';
    container.appendChild(toast);

    setTimeout(function() {
        toast.classList.add('removing');
        setTimeout(function() { toast.remove(); }, 300);
    }, 4000);
}

// ============================================================================
// EROS UNIVERSE THEME — BUTTON RIPPLE EFFECT
// ============================================================================

function initRippleEffect() {
    document.addEventListener('click', function(e) {
        var btn = e.target.closest('.send-btn, .btn-approve, .btn-proceed-all, .new-chat-btn');
        if (!btn) return;

        var rect = btn.getBoundingClientRect();
        var ripple = document.createElement('span');
        ripple.className = 'btn-ripple';
        var size = Math.max(rect.width, rect.height);
        ripple.style.width = ripple.style.height = size + 'px';
        ripple.style.left = e.clientX - rect.left - size / 2 + 'px';
        ripple.style.top = e.clientY - rect.top - size / 2 + 'px';
        btn.appendChild(ripple);

        setTimeout(function() { ripple.remove(); }, 600);
    });
}

// ============================================================================
// EROS UNIVERSE THEME — INITIALIZATION
// ============================================================================

document.addEventListener('DOMContentLoaded', function() {
    initThreeBackground();
    initRippleEffect();

    document.querySelectorAll('img').forEach(function(img) {
        if (img.classList.contains('logo-img')) return;
        img.style.opacity = '0';
        img.style.transition = 'opacity 0.4s ease';
        if (img.complete) {
            img.style.opacity = '1';
        } else {
            img.addEventListener('load', function() { img.style.opacity = '1'; });
            img.addEventListener('error', function() { img.style.opacity = '1'; });
        }
    });
});

// ============================================================================
// EROS UNIVERSE — CONSOLE BRANDING
// ============================================================================

console.log(
    '%c EROS UNIVERSE %c Creator Agent ',
    'font-size: 14px; font-weight: bold; background: linear-gradient(135deg, #A9E027 0%, #00A2FF 100%); color: #06060C; padding: 8px 16px; border-radius: 6px 0 0 6px;',
    'font-size: 14px; font-weight: 500; background: #1A1A2E; color: #A0A0C0; padding: 8px 16px; border-radius: 0 6px 6px 0; border: 1px solid #2A2A3C;'
);

window.ErosUtils = {
    showToast: showToast
};

