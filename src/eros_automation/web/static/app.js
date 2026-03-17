// Session id is only set from server response so the backend store always has it
const state = {
  messages: [],
  files: [],
  sessionId: null,
};

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 180) + 'px';
  const hasText = el.value.trim() !== '';
  document.getElementById('send-btn').disabled = !hasText && state.files.length === 0;
}

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
}

function quickPrompt(text) {
  const input = document.getElementById('chat-input');
  input.value = text;
  input.focus();
  autoResize(input);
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
  if (!text && state.files.length === 0) return;

  addMessage('user', text || '(file uploaded)');

  input.value = '';
  input.style.height = 'auto';
  const sentFiles = [...state.files];
  document.getElementById('file-strip').innerHTML = '';
  state.files = [];
  document.getElementById('send-btn').disabled = true;

  const formData = new FormData();
  formData.append('message', text || '(file attached)');
  if (state.sessionId) formData.append('session_id', state.sessionId);
  if (sentFiles.length > 0) formData.append('file', sentFiles[0]);

  try {
    const res = await fetch('/api/chat', { method: 'POST', body: formData });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      addMessage('bot', 'Error: ' + (data.detail || res.statusText));
      return;
    }
    state.sessionId = data.session_id || state.sessionId;
    const firstImage = data.output_images && data.output_images[0];
    const firstAudio = data.output_audios && data.output_audios[0];
    const extras = {};
    if (firstImage) extras.resultImage = firstImage;
    if (firstAudio) extras.resultAudio = firstAudio;
    addMessage('bot', data.response_text || 'Done.', extras);
  } catch (err) {
    addMessage('bot', 'Error: ' + (err.message || 'Network error'));
  } finally {
    document.getElementById('send-btn').disabled = false;
  }
}

function newChat() {
  document.getElementById('messages').innerHTML = '';
  document.getElementById('messages').style.display = 'none';
  document.getElementById('welcome-screen').style.display = 'flex';
  document.getElementById('file-strip').innerHTML = '';
  state.files = [];
  state.messages = [];
  state.sessionId = null;
  const input = document.getElementById('chat-input');
  input.value = '';
  input.style.height = 'auto';
  document.getElementById('send-btn').disabled = true;
}

function clearChat() {
  newChat();
}

function sleep(ms) {
  return new Promise(r => setTimeout(r, ms));
}

