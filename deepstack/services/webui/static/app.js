'use strict';

/* Table client. The server owns the game; this only draws it and sends moves.
 *
 * Two things it does compute locally, both derived from what the server sent:
 * bet sizing presets, and the conversion between the amounts shown at the
 * table and the cumulative raise-to totals the protocol speaks.
 */

const SUITS = { s: '♠', h: '♥', d: '♦', c: '♣' };
const SLOT = '·';
const DOWN = 'down';
const POLL_MS = 500;

const $ = (id) => document.getElementById(id);

// Never let a missing field reach the felt as "NaN".
const chips = (n) => (Number.isFinite(Number(n))
  ? Number(n).toLocaleString('en-US').replace(/,/g, ' ')
  : '—');

let state = null;
let peekedHand = null;
let peekedCards = null;
let busy = false;

/* ------------------------------------------------------------- transport -- */

async function call(path, options) {
  // Belt and braces with the server's no-store header: a cached poll would
  // freeze the table on an old snapshot.
  const reply = await fetch(path, { cache: 'no-store', ...options });
  let body = null;
  try { body = await reply.json(); } catch (e) { /* no body */ }
  if (!reply.ok) {
    const error = (body && body.error) || {};
    throw Object.assign(new Error(error.message || `HTTP ${reply.status}`),
                        { code: error.code });
  }
  return body;
}

const post = (path, payload) => call(path, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(payload || {}),
});

async function command(fn) {
  if (busy) return;
  busy = true;
  try {
    apply(await fn());
  } catch (error) {
    say(error.message);
    refresh();
  } finally {
    busy = false;
  }
}

async function refresh() {
  try { apply(await call('/api/state')); } catch (e) { /* try again next tick */ }
}

function apply(snapshot) {
  if (!snapshot) return;
  if (state && snapshot.version < state.version) return;
  // Polls that carry no change must not rebuild the DOM, or the cards restart
  // their deal animation on every request and the table twitches.
  const moved = !state || snapshot.version !== state.version;
  state = snapshot;
  if (moved) render(); else tickClock();
}

/* The one thing that changes without a new version: how long the bot has been
 * at it. Written straight to the text node so nothing else redraws. */
function tickClock() {
  if (!state || state.status !== 'bot_thinking') return;
  say(`Bot is thinking… ${((state.thinking_ms || 0) / 1000).toFixed(1)}s`);
}

/* ----------------------------------------------------------------- cards -- */

function buildCard(key, stagger) {
  const el = document.createElement('div');
  el.dataset.key = key;
  el.style.animationDelay = `${stagger * 60}ms`;
  if (key === SLOT) {
    el.className = 'card slot';
  } else if (key === DOWN) {
    el.className = 'card down';
  } else {
    el.className = `card ${key[1]}`;
    el.innerHTML = `<span class="rank">${key[0]}</span>` +
                   `<span class="suit">${SUITS[key[1]]}</span>`;
  }
  return el;
}

/* Keep the nodes that are already right; only add or remove what changed. */
function syncCards(node, keys) {
  const present = [...node.children];
  let shared = 0;
  while (shared < present.length && shared < keys.length &&
         present[shared].dataset.key === keys[shared]) shared++;
  if (shared === present.length && shared === keys.length) return;
  for (let i = present.length - 1; i >= shared; i--) present[i].remove();
  for (let i = shared; i < keys.length; i++) node.append(buildCard(keys[i], i - shared));
}

/* ---------------------------------------------------------------- render -- */

function render() {
  const { match, hand, status } = state;

  // A finished hand is only banked when the next one is dealt, so fold the
  // result in here — otherwise the table reads "Bot wins 300" next to "even".
  const pending = hand && hand.result ? hand.result.delta.human : 0;
  const net = match.human_pnl + pending;
  const score = $('score');
  score.textContent = net === 0 ? 'even'
    : `${net > 0 ? 'You' : 'Bot'} +${chips(Math.abs(net))}`;
  score.className = 'score ' + (net > 0 ? 'up' : net < 0 ? 'down' : '');

  renderSeats(match, hand, status);
  renderMiddle(hand, status);
  renderActions(hand, status);
  renderNotice(state.error);
}

/* What a seat has put in over the whole hand. Older servers only sent the
 * cumulative figure as `bet`, so fall back to it rather than printing NaN. */
function committedBy(side) {
  if (!side) return 0;
  return Number(side.committed != null ? side.committed : side.bet) || 0;
}

function renderSeats(match, hand, status) {
  const result = hand ? hand.result : null;

  for (const seat of ['human', 'bot']) {
    const side = hand ? hand[seat] : null;
    // The bankroll already holds every settled hand. During a hand take out
    // what is committed; once it is over the pot has been pushed instead.
    const bank = match.stacks[seat];
    const behind = result ? bank + result.delta[seat] : bank - committedBy(side);
    $(`${seat}-stack`).textContent = chips(behind);

    const wager = $(`${seat}-wager`);
    wager.textContent = !result && side && side.bet ? chips(side.bet) : '';

    // Heads-up: the small blind is the button.
    $(`${seat}-dealer`).hidden = !side || side.position !== 'sb';
    $(`${seat}-pos`).textContent = side ? side.position.toUpperCase() : '';
    $(`${seat}-pos`).hidden = !side;

    const player = document.querySelector(`.player-${seat}`);
    player.classList.toggle('acting', Boolean(hand) && hand.to_act === seat);
  }

  syncCards($('human-hole'), hand ? hand.human.hole : []);
  renderBotHand(hand);
}

function renderBotHand(hand) {
  const node = $('bot-hole');
  if (!hand) { node.dataset.peekable = '0'; syncCards(node, []); return; }
  const open = hand.bot.hole
    || (peekedHand === hand.hand_id ? peekedCards : null);
  node.dataset.peekable = open ? '0' : '1';
  syncCards(node, open || [DOWN, DOWN]);
}

function renderMiddle(hand, status) {
  if (!hand) {
    syncCards($('board'), [SLOT, SLOT, SLOT, SLOT, SLOT]);
    $('pot').hidden = true;
    say('Press Deal to start.');
    return;
  }

  const board = [...hand.board];
  while (board.length < 5) board.push(SLOT);
  syncCards($('board'), board);
  $('pot').hidden = false;
  $('pot').textContent = `Pot ${chips(hand.pot)}`;

  if (hand.result) return say(verdict(hand.result), true);
  if (status === 'bot_thinking') return tickClock();
  say(lastMove(hand));
}

function lastMove(hand) {
  const actions = hand.actions;
  if (!actions.length) return '';
  const move = actions[actions.length - 1];
  const who = move.seat === 'bot' ? 'Bot' : 'You';
  if (move.action === 'fold') return `${who} folded`;
  if (move.action === 'check') return `${who} checked`;
  if (move.action === 'call') return `${who} called`;

  // Opening the betting on a street is a bet; only a reply to one is a raise.
  // Preflop the blinds are already a bet, so there it is always a raise.
  const earlier = actions.slice(0, -1).filter((a) => a.street === move.street);
  const opening = move.street !== 'preflop' &&
                  !earlier.some((a) => a.action === 'raise');
  const size = chips(move.amount - committedBefore(hand));
  return opening ? `${who} bet ${size}` : `${who} raised to ${size}`;
}

function verdict(result) {
  const delta = result.delta.human;
  const head = result.winner === null ? 'Split pot'
    : result.winner === 'human' ? `You win ${chips(Math.abs(delta))}`
    : `Bot wins ${chips(Math.abs(delta))}`;
  if (result.reason === 'fold') return head;
  return `${head} — you ${result.human_hole.join(' ')}` +
         (result.bot_hole ? `, bot ${result.bot_hole.join(' ')}` : '');
}

function say(text, big) {
  const node = $('say');
  node.textContent = text || '';
  node.className = 'say' + (big ? ' big' : '');
}

/* --------------------------------------------------------------- actions -- */

/* What both players already put in on earlier streets. Raise-to amounts in the
 * protocol are cumulative for the whole hand; at the table they are not. */
function committedBefore(hand) {
  return committedBy(hand.human) - (Number(hand.human.bet) || 0);
}

function renderActions(hand, status) {
  const live = Boolean(hand) && !hand.finished && status === 'awaiting_human';
  const legal = live ? hand.legal : null;

  const fold = document.querySelector('[data-act="fold"]');
  const callBtn = document.querySelector('[data-act="call"]');
  const raise = document.querySelector('[data-act="raise"]');

  $('bar').hidden = !live;
  $('deal').hidden = live;
  $('deal').textContent = hand ? 'Next hand' : 'Deal';
  $('deal').disabled = status === 'bot_thinking';

  if (!live) { $('sizing').hidden = true; return; }

  fold.disabled = !legal.can_fold;
  callBtn.disabled = false;
  callBtn.textContent = legal.can_check ? 'Check' : `Call ${chips(legal.to_call)}`;
  raise.disabled = !legal.can_raise;

  const sizing = $('sizing');
  sizing.hidden = !legal.can_raise;
  if (!legal.can_raise) { raise.textContent = 'Raise'; return; }

  const offset = committedBefore(hand);
  const low = legal.min_raise_to - offset;
  const high = legal.max_raise_to - offset;
  const slider = $('slider');
  const amount = $('amount');
  const changed = slider.min !== String(low) || slider.max !== String(high);
  slider.min = amount.min = low;
  slider.max = amount.max = high;
  if (changed || !amount.value) setSize(low);

  // Opening the betting is a bet, replying to one is a raise. Both are entered
  // as the total this street, which is what "raise to" means at a table.
  $('amount-label').textContent = legal.can_check ? 'Bet' : 'Raise to';
  renderQuick(hand, legal, offset, low, high);
  refreshSizeLabels();
}

function renderQuick(hand, legal, offset, low, high) {
  // Raise-to for a bet of `fraction` of the pot after calling.
  const opponentTotal = hand.human.committed + legal.to_call;
  const options = [['½', 0.5], ['¾', 0.75], ['Pot', 1]].map(([label, fraction]) => {
    const total = Math.round(opponentTotal + fraction * (hand.pot + legal.to_call));
    return [label, clamp(total - offset, low, high)];
  });
  options.push(['All in', high]);

  const buttons = options.map(([label, size]) => {
    const button = document.createElement('button');
    button.type = 'button';
    // The amount goes on the button: "Pot" alone reads as a pot total, and a
    // pot-sized raise is not the pot.
    button.innerHTML = `${label} <b>${chips(size)}</b>`;
    button.addEventListener('click', () => setSize(size));
    return button;
  });
  $('quick').replaceChildren(...buttons);
}

/* Say plainly what pressing the button will do, and what the pot becomes. */
function refreshSizeLabels() {
  const hand = state && state.hand;
  if (!hand || !hand.legal || !hand.legal.can_raise) return;
  const legal = hand.legal;
  const size = currentSize();
  const opening = legal.can_check;

  document.querySelector('[data-act="raise"]').textContent =
    `${opening ? 'Bet' : 'Raise to'} ${chips(size)}`;

  // The pot the moment after this goes in: our new total plus what they have in.
  const potAfter = size + committedBefore(hand) + committedBy(hand.bot);
  $('sizehint').textContent =
    `You put in ${chips(size - hand.human.bet)} more · pot becomes ${chips(potAfter)}`;
}

const clamp = (v, low, high) => Math.min(high, Math.max(low, v));

function setSize(value) {
  $('slider').value = value;
  $('amount').value = value;
  refreshSizeLabels();
}

function currentSize() {
  const legal = state.hand.legal;
  const offset = committedBefore(state.hand);
  const typed = parseInt($('amount').value, 10);
  const low = legal.min_raise_to - offset;
  const high = legal.max_raise_to - offset;
  return clamp(Number.isFinite(typed) ? typed : low, low, high);
}

/* ---------------------------------------------------------------- notice -- */

function renderNotice(error) {
  const notice = $('notice');
  notice.hidden = !error;
  if (!error) return;
  $('notice-text').textContent = error.message;
  $('notice-retry').hidden = !error.retryable;
  $('notice-deal').hidden = error.retryable;
}

/* ------------------------------------------------------------------ wire -- */

document.querySelectorAll('[data-act]').forEach((button) => {
  button.addEventListener('click', () => {
    if (button.disabled) return;
    const act = button.dataset.act;
    const legal = state.hand.legal;
    const body = { seq: state.hand.action_seq };
    if (act === 'raise') {
      body.action = 'raise';
      body.amount = currentSize() + committedBefore(state.hand);
    } else {
      body.action = act === 'call' && legal.can_check ? 'check' : act;
    }
    command(() => post('/api/action', body));
  });
});

$('deal').addEventListener('click', () => command(() => post('/api/hand/next')));
$('new-match').addEventListener('click', () => {
  if (state.match.hands_played && !confirm('Start a new game?')) return;
  command(() => post('/api/match/new'));
});
$('notice-retry').addEventListener('click', () => command(() => post('/api/retry')));
$('notice-deal').addEventListener('click', () => command(() => post('/api/hand/next')));

$('slider').addEventListener('input', (e) => setSize(e.target.value));
$('amount').addEventListener('change', () => setSize(currentSize()));

$('bot-hole').addEventListener('click', peek);
$('bot-hole').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); peek(); }
});

async function peek() {
  if (!state || !state.hand) return;
  try {
    const answer = await call('/api/peek');
    peekedHand = answer.hand_id;
    peekedCards = answer.hole;
    renderBotHand(state.hand);
  } catch (error) { say(error.message); }
}

document.addEventListener('keydown', (e) => {
  if (e.target.matches('input, textarea')) return;
  const press = (selector) => {
    const button = document.querySelector(selector);
    if (button && !button.disabled && !button.hidden) button.click();
  };
  const key = e.key.toLowerCase();
  if (key === 'f') press('[data-act="fold"]');
  else if (key === 'c') press('[data-act="call"]');
  else if (key === 'r') press('[data-act="raise"]');
  else if (key === 'd') press('#deal');
});

/* ------------------------------------------------------------------ boot -- */

async function watchWarmup() {
  try {
    const health = await call('/api/bot/health');
    if (!health.reachable) {
      say(`Bot is not answering: ${health.message}`);
      return setTimeout(watchWarmup, 3000);
    }
    const warm = health.warmup || {};
    if (warm.state === 'running') {
      say(`Warming the bot up — ${warm.done}/${warm.total} openings solved. ` +
          'You can deal now, but the first moves will be slow.');
      return setTimeout(watchWarmup, 2000);
    }
    if (warm.state === 'failed') say(`Warm-up failed: ${warm.message}`);
    else if (state && !state.hand) say('Press Deal to start.');
  } catch (e) {
    setTimeout(watchWarmup, 3000);
  }
}

(async function boot() {
  await refresh();
  watchWarmup();
  setInterval(() => { if (!busy) refresh(); }, POLL_MS);
})();
