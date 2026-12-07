'use strict';
const byId = id => document.getElementById(id);
const form = byId('composer'), promptBox = byId('prompt'), upload = byId('upload');
const thread = byId('thread'), messages = byId('messages'), statusLine = byId('status');
let history = [], currentFile = null, currentURL = '', newImage = false, busy = false;
const urls = new Set();

function status(message, error = false) {
  statusLine.textContent = message;
  statusLine.classList.toggle('error', error);
}

function addTurn(role, label, text, imageURL) {
  const turn = document.createElement('article'), name = document.createElement('span');
  const bubble = document.createElement('div'), body = document.createElement('div');
  turn.className = 'turn ' + role;
  name.className = 'who';
  name.textContent = label;
  bubble.className = 'bubble';
  if (imageURL) {
    const pic = new Image();
    pic.src = imageURL;
    pic.alt = '질문에 첨부한 문제 이미지';
    bubble.append(pic);
  }
  body.textContent = text;
  bubble.append(body);
  turn.append(name, bubble);
  messages.append(turn);
  thread.scrollTop = thread.scrollHeight;
  return body;
}

upload.onchange = () => {
  const file = upload.files[0];
  if (!file) return;
  if (file.size > 16 * 1024 * 1024) {
    status('16 MiB 이하의 이미지를 선택해 주세요.', true);
    upload.value = '';
    return;
  }
  currentFile = file;
  currentURL = URL.createObjectURL(file);
  urls.add(currentURL);
  history = [];
  newImage = true;
  byId('thumb').src = currentURL;
  byId('filename').textContent = file.name;
  byId('attachment').hidden = false;
  status('');
  promptBox.focus();
};

byId('reset').onclick = () => {
  history = []; currentFile = null; currentURL = ''; newImage = false;
  messages.replaceChildren();
  urls.forEach(url => URL.revokeObjectURL(url));
  urls.clear();
  form.reset();
  byId('attachment').hidden = true;
  byId('thumb').removeAttribute('src');
  byId('intro').hidden = false;
  status('');
  promptBox.focus();
};

promptBox.onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!busy) form.requestSubmit();
  }
};

form.onsubmit = async event => {
  event.preventDefault();
  if (busy) return;
  const question = promptBox.value.trim();
  if (!currentFile) { status('먼저 문제 이미지를 첨부해 주세요.', true); return; }
  if (!question) { status('질문을 입력해 주세요.', true); return; }
  const data = new FormData();
  data.append('image', currentFile);
  data.append('prompt', question);
  data.append('history', JSON.stringify(history));
  busy = true;
  const controls = [promptBox, upload, byId('send'), byId('reset')];
  controls.forEach(el => el.disabled = true);
  byId('intro').hidden = true;
  addTurn('user', '나', question, newImage ? currentURL : null);
  const output = addTurn('assistant', 'Qwen · 기출 풀이', '답변을 준비하고 있어요…');
  status('요청 중…');
  try {
    const response = await fetch(form.action, {method: 'POST', body: data});
    if (!response.ok) {
      const doc = new DOMParser().parseFromString(await response.text(), 'text/html');
      throw Error(response.status === 413 ? '이미지의 용량을 줄여 주세요.' : doc.querySelector('p')?.textContent || '요청에 실패했습니다.');
    }
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let pending = '', completed = false;
    while (true) {
      const {value, done} = await reader.read();
      pending += decoder.decode(value, {stream: !done});
      const lines = pending.split('\n');
      pending = lines.pop();
      for (const line of lines.filter(Boolean)) {
        const part = JSON.parse(line);
        if (part.event === 'error') throw Error(part.message);
        if (part.event === 'status') status(part.message);
        if (part.event === 'text' || part.event === 'done') {
          const atBottom = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 80;
          output.textContent = part.text || '모델이 빈 응답을 생성했습니다.';
          if (atBottom) thread.scrollTop = thread.scrollHeight;
        }
        if (part.event === 'done') {
          completed = true;
          history.push([question, part.text]);
          promptBox.value = '';
          newImage = false;
          const limit = part.at_limit ? ' · 생성 길이 상한 도달' : '';
          status('응답 완료 · ' + part.seconds.toFixed(1) + '초' + limit);
        }
      }
      if (done) break;
    }
    if (!completed) throw Error('연결이 끊겼습니다. 다시 보내 주세요.');
  } catch (error) {
    output.textContent = error.message;
    output.classList.add('error');
    status('전송 실패', true);
  } finally {
    busy = false;
    controls.forEach(el => el.disabled = false);
    promptBox.focus();
  }
};
