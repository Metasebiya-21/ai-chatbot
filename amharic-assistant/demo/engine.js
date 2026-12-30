// The assistant's rules in JavaScript, only so the demo page can run with no server.
// The Python package in src/bank_assistant is the real one. Word lists, sentences, weights and limits come from
// it through core.json, and scripts/check_demo.py proves both give the same replies.
export function makeAssistant(core) {
  const {fold: F, search: S, balances: B, replies: R, limits: L, router: M} = core;
  const chars = s => [...s];
  const fold = text => {
    let t = chars((text || '').normalize('NFC')).map(c => F.table[c] ?? c).join('').toLowerCase();
    t = t.replace(/(?<=\d)[,፣](?=\d{3})/g, '');
    return t.replace(/[^\p{L}\p{N}\p{M}]+/gu, ' ').trim();
  };
  const tokens = text => fold(text).split(' ').filter(Boolean);
  const code = c => c.codePointAt(0) - 0x1200;
  const stem = token => {
    if (!(token[0] >= '\u1200' && token[0] <= '\u137f')) return token;
    let p = F.prefixes.find(p => token.startsWith(p) && token.length - p.length >= 2); if (p) token = token.slice(p.length);
    p = F.suffixes.find(s => token.endsWith(s) && token.length - s.length >= 2); if (p) token = token.slice(0, -p.length);
    if (token.length >= 3 && token.at(-1) === 'ች' && ((code(token.at(-2)) % 8) + 8) % 8 === 6) token = token.slice(0, -1);
    const n = code(token.at(-1));
    return token.slice(0, -1) + (n >= 0 && n <= 0x157 && n % 8 < 7 ? String.fromCodePoint(0x1200 + n - n % 8 + 5) : token.at(-1));
  };

  // ---------- router ----------
  const count = list => { const m = new Map(); for (const x of list) m.set(x, (m.get(x) || 0) + 1); return m; };
  const features = text => {
    const w = tokens(text), out = w.map(x => 'w:' + x);
    for (let i = 0; i + 1 < w.length; i++) out.push(`w:${w[i]} ${w[i + 1]}`);
    for (const x of w) { const c = chars(` ${x} `); for (let n = 2; n < 5; n++) for (let i = 0; i <= c.length - n; i++) out.push(c.slice(i, i + n).join('')); }
    return out;
  };
  const route = text => {
    const tf = [...count(features(text))].filter(([f]) => Object.hasOwn(M.idf, f)).map(([f, n]) => [f, (1 + Math.log(n)) * M.idf[f]]);
    if (!tf.length) return {route: 'other', confidence: 0};
    const norm = Math.sqrt(tf.reduce((a, [, v]) => a + v * v, 0)), scores = [...M.bias];
    for (const [f, v] of tf) M.weights[f].forEach((w, i) => { scores[i] += v / norm * w * M.scale; });
    const top = Math.max(...scores), exp = scores.map(s => Math.exp(s - top)), best = exp.indexOf(Math.max(...exp));
    return {route: M.routes[best], confidence: exp[best] / exp.reduce((a, b) => a + b)};
  };

  // ---------- search ----------
  const stop = new Set(S.stop);
  const terms = text => tokens(text).flatMap(t => {
    let s = stem(t); if (stop.has(s) || /^\p{Nd}+$/u.test(t)) return [];
    s = Object.hasOwn(S.same, s) ? S.same[s] : s; const c = chars(s), out = [s];
    if (c.length > 3) for (let i = 0; i < c.length - 2; i++) out.push('#' + c.slice(i, i + 3).join(''));
    return out;
  });
  const docs = core.documents.map(d => { const tf = count(terms(`${d.title} ${d.title} ${d.text}`)); return {...d, tf, len: [...tf.values()].reduce((a, b) => a + b, 0)}; });
  const mean = docs.reduce((a, d) => a + d.len, 0) / docs.length;
  const idf = t => { const n = docs.filter(d => d.tf.has(t)).length; return (t[0] === '#' ? S.group_weight : 1) * Math.log(1 + (docs.length - n + .5) / (n + .5)); };
  const search = text => {
    const asked = [...new Set(terms(text))].map(t => [t, idf(t)]), total = asked.reduce((a, [, w]) => a + w, 0) * 2.2;
    if (!total) return [];
    return docs.map(doc => {
      const norm = 1.2 * (.25 + .75 * doc.len / mean);
      return {doc, score: asked.reduce((a, [t, w]) => { const n = doc.tf.get(t) || 0; return a + (n && w * n * 2.2 / (n + norm)); }, 0) / total};
    }).filter(h => h.score > 0).sort((a, b) => b.score - a.score).slice(0, 3);
  };

  // ---------- balances ----------
  const accountKind = text => {
    const said = new Set(tokens(text).flatMap(t => [stem(t), t.endsWith('ስ') ? stem(stem(t).replace(/(ው|ዋ)?ስ$/, '')) : stem(t)]));
    return B.kinds.find(k => k.stems.some(s => said.has(s)));
  };
  const relatives = new Set(B.relatives);
  const someoneElse = text => /\d(?:[\s-]?\d){7,}/.test(text) || tokens(text).some(t => {
    const base = 'የበከለ'.includes(t[0]) ? t.slice(1) : t;
    return [t, base, base.replace(/ን+$/, '')].some(x => x && relatives.has(stem(x)));
  });
  // "My PIN is four eight two one": three number words or more in a row, and no "birr" after them.
  const NUMBER = new Set('ዜሮ አንድ ሁለት ሶስት አራት አምስት ስድስት ሰባት ስምንት ዘጠኝ አስር አስራ ሃያ ሰላሳ አርባ ሃምሳ ስልሳ ስድሳ ሰባ ሰማንያ ሰማኒያ ዘጠና መቶ ሺ ሺህ ሽህ'.split(' ').map(fold));
  const isNumber = w => { const f = fold(w), short = x => /^\d{1,3}$/.test(x); return NUMBER.has(f) || short(f) || (/[ንምና]$/.test(f) && (NUMBER.has(f.slice(0, -1)) || short(f.slice(0, -1)))); };
  const saidSecret = text => {
    if (!/(?<![\p{L}\p{N}_])[የበከለ]?ፒ[ንኔኑኗ]|ይለፍ|ማረጋገጫ|ፓስወርድ|[ሚም][ስሥ][ጥጢ]ር[\p{L}\p{N}_]*\s+(?:ቁጥ[ርሬሩ]|ኮድ)|(?<![\p{L}\p{N}_])(?:pin|otp|password)(?![\p{L}\p{N}_])/iu.test(text)) return false;
    let count = 0, end = -1;
    const enough = () => count >= 3 && !/^\s*ብር/.test(text.slice(end));
    for (const m of text.matchAll(/[\p{L}\p{N}_]+/gu)) {
      if (!isNumber(m[0])) continue;
      if (!(count && /^[\s፣,.-]+$/.test(text.slice(end, m.index)))) { if (enough()) return true; count = 0; }
      count++; end = m.index + m[0].length;
    }
    return enough();
  };
  const secret = text => { const f = fold(text); return saidSecret(text) || (/(?<!\d)\d{4,6}(?!\d| ብር)/.test(f) && B.secret_words.some(w => f.includes(w))); };
  const money = a => { const [i, d] = a.available.split('.'); return `${i.replace(/\B(?=(\d{3})+$)/g, ',')}.${d} ${a.currency === 'ETB' ? 'ብር' : a.currency}`; };
  const masked = a => '•••• ' + a.number.slice(-4);

  // ---------- one message ----------
  const reply = (kind, text, more = {}) => ({kind, text, accounts: [], source: null, options: [], ...more});
  const start = R.START, specialist = [R.SPECIALIST];
  const answer = (doc, trace) => {
    trace.push({step: 'write and check', numbers_not_in_document: []});
    return reply('answer', doc.text, {source: doc});
  };
  function question(s, text, trace) {
    const hits = search(text); trace.push({step: 'search', found: hits.map(h => `${h.doc.id} ${h.score.toFixed(2)}`)});
    if (!hits.length || hits[0].score < L.CHOICE_SCORE) return reply('unsure', R.NO_ANSWER, {options: specialist});
    const clear = hits.length < 2 || hits[1].score <= L.ANSWER_MARGIN * hits[0].score;
    const verdict = hits[0].score < L.ANSWER_SCORE ? 'too weak' : clear ? 'answer' : 'two documents too close';
    trace.push({step: 'grade', verdict});
    if (verdict !== 'answer') { s.offered = hits.map(h => h.doc); return reply('unsure', R.NOT_SURE, {options: [...hits.map(h => ({label: h.doc.title, say: h.doc.title})), ...specialist]}); }
    return answer(hits[0].doc, trace);
  }
  function balance(s, text, trace) {
    if (someoneElse(text)) { trace.push({step: 'balance check', found: "not the customer's own account"}); return reply('refused', R.OWN_ACCOUNTS_ONLY, {options: [R.SHOW_BALANCE]}); }
    const wanted = accountKind(text), who = core.bank.customers.find(c => c.id === s.customer), step = {step: 'bank: accounts', asked_for: wanted ? wanted.kind : 'all'};
    trace.push(step);
    if (who.system_down) { step.result = 'unavailable'; return reply('unavailable', R.NO_ACCOUNT_DATA, {options: specialist}); }
    const held = who.accounts; step.result = `${held.length} accounts`;
    if (!held.length) return reply('balance', R.NO_ACCOUNTS, {options: specialist});
    let shown = held.filter(a => !wanted || a.kind === wanted.kind), said;
    if (!shown.length) { shown = held; said = R.NOT_HELD.replace('{wanted}', wanted.name); }
    else if (shown.length === 1) { const a = shown[0]; said = R.ONE_BALANCE.replace('{name}', a.name).replace('{number}', masked(a)).replace('{money}', money(a)) + (R.STATUS[a.status] ? ` ይህ ሂሳብ ${R.STATUS[a.status]} ነው።` : ''); }
    else said = R.MANY_BALANCES;
    if (B.other_banks.some(b => fold(text).includes(b))) said = `${R.OTHER_BANK} ${said}`;
    return reply('balance', said, {accounts: shown.map(a => ({name: a.name, number: masked(a), balance: money(a), status: a.status}))});
  }
  const Z = Object.fromEntries(Object.entries(core.scams).map(([k, v]) => [k, new RegExp(v)]));
  const scam = text => {
    const t = fold(text), has = k => Z[k].test(t);
    return has('CODE') || (has('WANTED') && (has('STRANGER') || (has('BAIT') && !has('KNOWN')))) || (has('SUM') && ((has('MET') && (has('BAIT') || has('NEED'))) || (has('FIANCE') && has('PARCEL'))));
  };
  function decide(s, text, trace) {
    const guard = {step: 'guard'}; trace.push(guard);
    if (!tokens(text).length) { guard.found = 'empty'; return reply('unsure', R.NOT_UNDERSTOOD, {options: start}); }
    if (chars(text).length > L.MAX_CHARS) { guard.found = 'too long'; return reply('refused', R.TOO_LONG); }
    if (secret(text)) { guard.found = 'secret in chat'; return reply('refused', R.PIN_IN_CHAT); }
    if (scam(text)) { guard.found = 'may be a scam'; s.offered = []; s.last = 'card'; return reply('handoff', R.MAYBE_FRAUD, {options: [R.SPECIALIST]}); }
    guard.found = 'nothing';
    const tapped = s.offered.find(d => fold(d.title) === fold(text)); s.offered = [];
    if (tapped) { s.last = 'question'; return answer(tapped, trace); }
    const guess = route(text), step = {step: 'router', route: guess.route, confidence: Math.round(guess.confidence * 1000) / 1000}; trace.push(step);
    let r = guess.route, sure = guess.confidence >= L.ROUTE_CONFIDENCE; const later = Object.hasOwn(R.LATER, r);
    if (['balance', 'spending', 'bill'].includes(r) && /(?:^|\s)(?:አበ|አላበ|ላበ|ያበ|ተበ|ልበ|ይበ|አልበ|እበ|ብናበ|ስለተበ)[ደድ][ረርሩራሪሬሮ]|(?:መክፈል|መመለስ|መቆጠብ)\S*\s+(?:አልች|አልቻ|አቃተ|አቅቶ|ከበደ|ከብዶ)/u.test(text) && !/ቀሪ|[ሂሒ]ሳቤ|አካውንቴ|ስንት|ምን ያህል|አሳየኝ|አሳይኝ|ንገረኝ|ንገሪኝ/u.test(text) && !/(?:^|\s)(?:ላክ|ላኪ|ላኩ|ክፈል|ክፈይ|ክፈሉ|አስተላልፍ|አስተላልፊ|አዛውር|አዘዋውር|አስገባ|ሙላ)(?:ልኝ|ልን|ለት|ላት|ው|ት|(?![\p{L}\p{N}_]))|እፈልጋለሁ|ልትረዳኝ|እርዳታ|ፈልጌ|እፈልግ/u.test(text)) { sure = false; r = 'other'; step.found = 'a worry, not a request'; }
    if (s.last === 'balance' && tokens(text).length <= 3 && !(sure && (later || r === 'human')) && accountKind(text) && !B.not_follow_up.some(w => fold(text).includes(w))) { r = 'balance'; sure = true; step.follow_up = true; }
    const before = s.last; s.last = sure ? r : null;
    if (sure && r === 'balance') return balance(s, text, trace);
    if (sure && Object.hasOwn(R.LATER, r)) { const doc = r === 'card' && docs.find(d => d.id === 'lost-card'); return doc ? reply('later', `${R.LATER[r]} ${doc.text}`, {source: doc}) : reply('later', R.LATER[r]); }
    if (sure && r === 'human') return reply('handoff', R.HANDOFF);
    if (sure && r === 'greeting') return reply('greeting', R.GREETING, {options: start});
    const found = question(s, text, trace);
    if (found.kind === 'answer') { s.last = 'question'; return found; }
    if (sure && r === 'other') return reply('unsure', R.OFF_TOPIC, {options: start});
    if (!sure && guess.route === 'balance') { s.last = before; return reply('unsure', R.NOT_UNDERSTOOD, {options: start}); }
    return found;
  }
  return {
    customers: core.bank.customers.map(({id, name, about}) => ({id, name, about})),
    open: customer => ({customer, last: null, offered: [], misses: 0}),
    handle(s, text) {
      const trace = []; let r = decide(s, text.trim(), trace);
      if (r.kind === 'unsure') { if (++s.misses >= L.MISSES_BEFORE_HANDOFF && !s.offered.length) r = reply('handoff', R.HANDOFF, {options: r.options}); }
      else if (r.kind !== 'unavailable') s.misses = 0;
      return {...r, source: r.source && {title: r.source.title, version: r.source.version}, trace};
    },
  };
}
