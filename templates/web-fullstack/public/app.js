'use strict';

const form = document.getElementById('add-form');
const input = document.getElementById('item-input');
const list = document.getElementById('items');
const empty = document.getElementById('empty');
const statusEl = document.getElementById('status');

let items = [];

function setStatus(text, isError) {
  statusEl.textContent = text;
  statusEl.classList.toggle('error', Boolean(isError));
}

function render() {
  list.replaceChildren();
  empty.hidden = items.length > 0;
  for (const item of items) {
    const li = document.createElement('li');
    li.className = 'item' + (item.done ? ' done' : '');

    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = Boolean(item.done);
    checkbox.setAttribute('aria-label', 'Toggle ' + item.text);
    checkbox.addEventListener('change', () => toggleItem(item.id, checkbox.checked));

    const span = document.createElement('span');
    span.className = 'text';
    span.textContent = item.text;

    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'delete';
    del.title = 'Delete';
    del.setAttribute('aria-label', 'Delete ' + item.text);
    del.textContent = '×';
    del.addEventListener('click', () => deleteItem(item.id));

    li.append(checkbox, span, del);
    list.append(li);
  }
}

async function api(path, options) {
  const res = await fetch(path, Object.assign({ headers: { 'Content-Type': 'application/json' } }, options || {}));
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
  return data;
}

async function load() {
  try {
    const data = await api('/api/items');
    items = data.items || [];
    render();
    setStatus(items.length + (items.length === 1 ? ' item' : ' items'));
  } catch (err) {
    setStatus(err.message || 'Failed to load', true);
  }
}

async function addItem(text) {
  const data = await api('/api/items', { method: 'POST', body: JSON.stringify({ text }) });
  items = data.items || [];
  render();
  setStatus(items.length + (items.length === 1 ? ' item' : ' items'));
}

async function toggleItem(id, done) {
  try {
    await api('/api/items/' + encodeURIComponent(id), { method: 'PATCH', body: JSON.stringify({ done }) });
    items = items.map((item) => (item.id === id ? Object.assign({}, item, { done }) : item));
    render();
  } catch (err) {
    setStatus(err.message || 'Could not update', true);
    load();
  }
}

async function deleteItem(id) {
  try {
    const data = await api('/api/items/' + encodeURIComponent(id), { method: 'DELETE' });
    items = data.items || [];
    render();
    setStatus(items.length + (items.length === 1 ? ' item' : ' items'));
  } catch (err) {
    setStatus(err.message || 'Could not delete', true);
  }
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  const button = form.querySelector('button');
  button.disabled = true;
  try {
    await addItem(text);
    input.value = '';
    input.focus();
  } catch (err) {
    setStatus(err.message || 'Could not add item', true);
  } finally {
    button.disabled = false;
  }
});

load();
