'use strict';

/* Assertions on what the table actually shows for a given server snapshot. */

const assert = require('assert');
const { load } = require('./client_harness');

let failures = 0;
function test(name, fn) {
  try { fn(); process.stdout.write(`  ok  ${name}\n`); }
  catch (error) {
    failures++;
    process.stdout.write(`  FAIL ${name}\n       ${error.message}\n`);
  }
}

const MATCH = {
  match_id: 'm', hands_played: 0, stacks: { human: 20000, bot: 20000 },
  in_play: 20000, human_pnl: 0, human_mbb_per_hand: 0,
  starting_stack: 20000, small_blind: 50, big_blind: 100,
};

function hand(overrides = {}) {
  return Object.assign({
    hand_id: 'm-0', hand_number: 0, street: 'preflop', board: [], pot: 150,
    to_act: 'human', finished: false, actions: [], result: null,
    action_seq: 0,
    human: { position: 'sb', hole: ['As', 'Kd'], bet: 50, committed: 50 },
    bot: { position: 'bb', hole: null, bet: 100, committed: 100 },
    legal: { can_fold: true, can_check: false, can_call: true, to_call: 50,
             can_raise: true, min_raise_to: 200, max_raise_to: 20000 },
  }, overrides);
}

function snapshot(overrides = {}) {
  return Object.assign({
    version: 1, status: 'awaiting_human', error: null, table_id: 't',
    match: MATCH, hand: hand(), thinking_ms: null, debug: [],
  }, overrides);
}

const say = (doc) => doc.getElementById('say').textContent;
const text = (doc, id) => doc.getElementById(id).textContent;

// ---------------------------------------------------------------------------

test('the thinking clock shows the elapsed time from the snapshot', () => {
  const { context, document } = load();
  context.apply(snapshot({ status: 'bot_thinking', thinking_ms: 12345,
                           hand: hand({ to_act: 'bot' }) }));
  assert.strictEqual(say(document), 'Bot is thinking… 12.3s');
});

test('the clock keeps counting when only the clock changed', () => {
  const { context, document } = load();
  context.apply(snapshot({ version: 4, status: 'bot_thinking',
                           thinking_ms: 1000, hand: hand({ to_act: 'bot' }) }));
  assert.strictEqual(say(document), 'Bot is thinking… 1.0s');
  // Same version, later clock: this is the poll that must not redraw the table
  // but must still move the number.
  context.apply(snapshot({ version: 4, status: 'bot_thinking',
                           thinking_ms: 27500, hand: hand({ to_act: 'bot' }) }));
  assert.strictEqual(say(document), 'Bot is thinking… 27.5s');
});

test('a bot check is announced once it is our turn again', () => {
  const { context, document } = load();
  context.apply(snapshot({
    hand: hand({ street: 'flop', board: ['2c', '7h', 'Td'], pot: 200,
                 actions: [{ seat: 'bot', street: 'flop', action: 'check',
                             amount: null }] }),
  }));
  assert.strictEqual(say(document), 'Bot checked');
});

test('a first bet on a street is a bet, a reply to one is a raise', () => {
  const { context, document } = load();
  const flop = { street: 'flop', board: ['2c', '7h', 'Td'], pot: 500,
                 human: { position: 'sb', hole: ['As', 'Kd'], bet: 0, committed: 100 },
                 bot: { position: 'bb', hole: null, bet: 300, committed: 400 },
                 legal: { can_fold: true, can_check: false, can_call: true,
                          to_call: 300, can_raise: true, min_raise_to: 700,
                          max_raise_to: 20000 } };
  context.apply(snapshot({ hand: hand(Object.assign({}, flop, {
    actions: [{ seat: 'bot', street: 'flop', action: 'raise', amount: 400 }] })) }));
  assert.strictEqual(say(document), 'Bot bet 300');

  context.apply(snapshot({ version: 2, hand: hand(Object.assign({}, flop, {
    actions: [{ seat: 'human', street: 'flop', action: 'raise', amount: 300 },
              { seat: 'bot', street: 'flop', action: 'raise', amount: 400 }] })) }));
  assert.strictEqual(say(document), 'Bot raised to 300');
});

test('facing a bet offers fold and call, never check', () => {
  const { context, document } = load();
  context.apply(snapshot({
    hand: hand({ street: 'flop', board: ['2c', '7h', 'Td'], pot: 500,
                 human: { position: 'sb', hole: ['As', 'Kd'], bet: 0, committed: 100 },
                 bot: { position: 'bb', hole: null, bet: 300, committed: 400 },
                 legal: { can_fold: true, can_check: false, can_call: true,
                          to_call: 300, can_raise: true, min_raise_to: 700,
                          max_raise_to: 20000 } }),
  }));
  const call = document.querySelector('[data-act="call"]');
  const fold = document.querySelector('[data-act="fold"]');
  assert.strictEqual(call.textContent, 'Call 300');
  assert.strictEqual(fold.disabled, false);
});

test('with nothing to call the button says check', () => {
  const { context, document } = load();
  context.apply(snapshot({
    hand: hand({ street: 'flop', board: ['2c', '7h', 'Td'], pot: 200,
                 human: { position: 'sb', hole: ['As', 'Kd'], bet: 0, committed: 100 },
                 bot: { position: 'bb', hole: null, bet: 0, committed: 100 },
                 legal: { can_fold: false, can_check: true, can_call: true,
                          to_call: 0, can_raise: true, min_raise_to: 200,
                          max_raise_to: 20000 } }),
  }));
  assert.strictEqual(
    document.querySelector('[data-act="call"]').textContent, 'Check');
  assert.strictEqual(document.querySelector('[data-act="fold"]').disabled, true);
});

test('stacks are the bankroll less what is committed, never NaN', () => {
  const { context, document } = load();
  context.apply(snapshot({
    match: Object.assign({}, MATCH, { stacks: { human: 40000, bot: 20000 } }),
  }));
  assert.strictEqual(text(document, 'human-stack'), '39 950');
  assert.strictEqual(text(document, 'bot-stack'), '19 900');
});

test('a payload without committed degrades instead of printing NaN', () => {
  const { context, document } = load();
  const stripped = hand();
  delete stripped.human.committed;
  delete stripped.bot.committed;
  context.apply(snapshot({ hand: stripped }));
  assert.ok(!text(document, 'human-stack').includes('NaN'),
            `got ${text(document, 'human-stack')}`);
  assert.ok(!text(document, 'bot-stack').includes('NaN'));
});

test('exactly one seat wears the dealer button', () => {
  const { context, document } = load();
  context.apply(snapshot());
  assert.strictEqual(document.getElementById('human-dealer').hidden, false);
  assert.strictEqual(document.getElementById('bot-dealer').hidden, true);
  assert.strictEqual(text(document, 'human-pos'), 'SB');
  assert.strictEqual(text(document, 'bot-pos'), 'BB');
});

test('the pot is shown while a hand is live and hidden otherwise', () => {
  const { context, document } = load();
  context.apply(snapshot());
  assert.strictEqual(text(document, 'pot'), 'Pot 150');
  assert.strictEqual(document.getElementById('pot').hidden, false);

  context.apply(snapshot({ version: 2, status: 'idle', hand: null }));
  assert.strictEqual(document.getElementById('pot').hidden, true);
});

test('a fold keeps the bot hand face down; a showdown turns it over', () => {
  const { context, document } = load();
  const folded = hand({
    finished: true, to_act: null, legal: null,
    result: { winner: 'bot', reason: 'fold', pot: 100,
              delta: { human: -50, bot: 50 }, board: [],
              human_hole: ['As', 'Kd'], bot_hole: null },
  });
  context.apply(snapshot({ status: 'hand_over', hand: folded }));
  const botCards = document.getElementById('bot-hole').children;
  assert.deepStrictEqual(botCards.map((c) => c.dataset.key), ['down', 'down']);
  assert.strictEqual(say(document), 'Bot wins 50');

  const shown = hand({
    finished: true, to_act: null, legal: null,
    board: ['2c', '7h', 'Td', '3d', '9c'],
    // The server fills bot.hole on a showdown and leaves it null on a fold.
    bot: { position: 'bb', hole: ['Qh', 'Qs'], bet: 100, committed: 100 },
    result: { winner: 'human', reason: 'showdown', pot: 200,
              delta: { human: 100, bot: -100 },
              board: ['2c', '7h', 'Td', '3d', '9c'],
              human_hole: ['As', 'Kd'], bot_hole: ['Qh', 'Qs'] },
  });
  context.apply(snapshot({ version: 2, status: 'hand_over', hand: shown }));
  assert.deepStrictEqual(
    document.getElementById('bot-hole').children.map((c) => c.dataset.key),
    ['Qh', 'Qs']);
});

test('cards already on the table keep their nodes across polls', () => {
  const { context, document } = load();
  const flop = hand({ street: 'flop', board: ['2c', '7h', 'Td'], pot: 200 });
  context.apply(snapshot({ hand: flop }));
  const before = document.getElementById('board').children.slice(0, 3);

  const turn = hand({ street: 'turn', board: ['2c', '7h', 'Td', '3d'], pot: 200 });
  context.apply(snapshot({ version: 2, hand: turn }));
  const after = document.getElementById('board').children.slice(0, 3);
  assert.ok(before.every((node, i) => node === after[i]),
            'dealt cards were rebuilt, which restarts their animation');
});

test('a pot-sized raise is entered as this street total, and says so', () => {
  const { context, document } = load();
  // Flop: 100 each from preflop, the bot has bet 300 more. Pot 500, to call 300.
  context.apply(snapshot({
    hand: hand({ street: 'flop', board: ['2c', '7h', 'Td'], pot: 500,
                 human: { position: 'sb', hole: ['As', 'Kd'], bet: 0, committed: 100 },
                 bot: { position: 'bb', hole: null, bet: 300, committed: 400 },
                 legal: { can_fold: true, can_check: false, can_call: true,
                          to_call: 300, can_raise: true, min_raise_to: 700,
                          max_raise_to: 20000 } }),
  }));
  const labels = document.getElementById('quick').children.map((b) => b.innerHTML);
  // Call 300 (pot becomes 800), then bet 800: 1100 on this street.
  assert.ok(labels.some((l) => l.includes('Pot') && l.includes('1 100')),
            `pot preset was ${labels}`);
  // Everything is entered in street terms: cumulative 700 less the 100 each
  // put in preflop.
  assert.strictEqual(document.getElementById('slider').min, '600');
  assert.strictEqual(document.getElementById('slider').max, '19900');
  assert.strictEqual(
    document.querySelector('[data-act="raise"]').textContent, 'Raise to 600');
  assert.ok(text(document, 'sizehint').includes('pot becomes 1 100'),
            `hint was ${text(document, 'sizehint')}`);
});

test('a chosen size survives the polls that follow it', () => {
  const { context, document } = load();
  const spot = hand({ street: 'flop', board: ['2c', '7h', 'Td'], pot: 500,
                      human: { position: 'sb', hole: ['As', 'Kd'], bet: 0, committed: 100 },
                      bot: { position: 'bb', hole: null, bet: 300, committed: 400 },
                      legal: { can_fold: true, can_check: false, can_call: true,
                               to_call: 300, can_raise: true, min_raise_to: 700,
                               max_raise_to: 20000 } });
  context.apply(snapshot({ hand: spot }));
  context.setSize(1100);                       // the player presses "Pot"
  assert.strictEqual(document.getElementById('amount').value, '1100');

  // A later poll with the same decision point must not snap it back to the
  // minimum, or a considered bet size turns into a min-raise on submit.
  context.apply(snapshot({ version: 2, hand: spot }));
  assert.strictEqual(document.getElementById('amount').value, '1100');
  assert.strictEqual(
    document.querySelector('[data-act="raise"]').textContent, 'Raise to 1 100');
});

process.stdout.write(failures ? `\n${failures} failing\n` : '\nall passing\n');
process.exit(failures ? 1 : 0);
