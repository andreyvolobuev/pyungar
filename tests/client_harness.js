'use strict';

/* Runs the web UI's app.js against a stub DOM so the render logic can be
 * asserted without a browser.
 *
 * Every UI bug in this feature so far — a frozen clock, cumulative bets shown
 * as street bets, NaN stacks — lived in this file and was invisible to the
 * Python tests. The stub covers only the handful of DOM APIs app.js touches;
 * if it grows a new one, the harness throws rather than silently passing.
 */

const fs = require('fs');
const path = require('path');
const vm = require('vm');

function makeElement(id) {
  const el = {
    id,
    _text: '',
    className: '',
    hidden: false,
    disabled: false,
    title: '',
    innerHTML: '',
    dataset: {},
    children: [],
    style: {},
    classList: {
      _set: new Set(),
      toggle(name, on) { on ? this._set.add(name) : this._set.delete(name); },
      contains(name) { return this._set.has(name); },
    },
    addEventListener() {},
    append(...nodes) {
      for (const node of nodes) { node._parent = el; el.children.push(node); }
    },
    // A real remove() detaches from the parent. A no-op here would let
    // syncCards look like it leaves stale cards behind when it does not.
    remove() {
      const siblings = el._parent && el._parent.children;
      if (!siblings) return;
      const at = siblings.indexOf(el);
      if (at >= 0) siblings.splice(at, 1);
    },
    replaceChildren(...nodes) {
      for (const node of nodes) node._parent = el;
      el.children = nodes;
    },
    querySelectorAll() { return []; },
    matches() { return false; },
  };
  Object.defineProperty(el, 'textContent', {
    get() { return el._text; },
    set(v) { el._text = String(v); },
  });
  // Real inputs stringify these. app.js compares `slider.min !== String(low)`
  // to decide whether the bounds moved, so a stub that kept numbers would make
  // that check always true and hide a size box that resets on every poll.
  for (const prop of ['value', 'min', 'max']) {
    let stored = '';
    Object.defineProperty(el, prop, {
      get() { return stored; },
      set(v) { stored = String(v); },
    });
  }
  return el;
}

function makeDocument() {
  const byId = new Map();
  const bySelector = new Map();

  const get = (id) => {
    if (!byId.has(id)) byId.set(id, makeElement(id));
    return byId.get(id);
  };
  // The action buttons and seat containers are reached by selector, not id.
  for (const sel of ['[data-act="fold"]', '[data-act="call"]',
                     '[data-act="raise"]', '.player-human', '.player-bot',
                     '#deal']) {
    bySelector.set(sel, makeElement(sel));
  }

  return {
    getElementById: get,
    createElement: () => makeElement('created'),
    querySelector: (sel) => bySelector.get(sel) || makeElement(sel),
    querySelectorAll: (sel) => (sel === '[data-act]'
      ? ['fold', 'call', 'raise'].map((a) => bySelector.get(`[data-act="${a}"]`))
      : []),
    addEventListener() {},
    _byId: byId,
    _bySelector: bySelector,
  };
}

function load() {
  const document = makeDocument();
  const context = {
    document,
    console,
    localStorage: { getItem: () => null, setItem() {} },
    // Nothing in a test should hit the network or schedule work.
    fetch: () => Promise.reject(new Error('no network in the harness')),
    setInterval: () => 0,
    setTimeout: () => 0,
    confirm: () => false,
    navigator: { clipboard: { writeText: () => Promise.resolve() } },
  };
  vm.createContext(context);
  const source = fs.readFileSync(
    path.join(__dirname, '..', 'deepstack', 'services', 'webui', 'static',
              'app.js'), 'utf8');
  vm.runInContext(source, context, { filename: 'app.js' });
  return { context, document };
}

module.exports = { load, makeElement };
