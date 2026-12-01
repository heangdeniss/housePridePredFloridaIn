/* Mirrors nn_app.py: same network, same price conversion, same categories. */
const DATA = typeof window !== 'undefined' ? window.MODEL_DATA : globalThis.MODEL_DATA;
const money = n => '$' + Math.round(n).toLocaleString('en-US');

const sigmoid = x => 1 / (1 + Math.exp(-x));

function runModel(beds, baths, sqft) {
  const w = DATA.weights;
  const x = [beds, baths, sqft].map((v, i) => (v - DATA.mean[i]) / DATA.std[i]);
  const layer = (input, weights, bias) => weights[0].map((_, j) =>
    sigmoid(input.reduce((sum, v, i) => sum + v * weights[i][j], 0) + bias[0][j]));
  const a1 = layer(x, w.W1, w.b1);
  const a2 = layer(a1, w.W2, w.b2);
  const prob = sigmoid(a2.reduce((sum, v, i) => sum + v * w.W3[i][0], 0) + w.b3[0][0]);

  return { price: priceFromProbability(prob, DATA), prob };
}

function priceFromProbability(prob, stats) {
  const above = prob >= 0.5;
  const mean = above ? stats.mean_above : stats.mean_below;
  const std = above ? stats.std_above : stats.std_below;
  const factor = above ? (prob - 0.5) * 2 : prob * 2;
  return Math.round(Math.max(30000, mean + (factor - 0.5) * std * 0.5));
}

function runLogisticRegression(beds, baths, sqft) {
  const l = DATA.logistic;
  const x = [beds, baths, sqft].map((v, i) => (v - l.mean[i]) / l.std[i]);
  const z = l.intercept + x.reduce((sum, v, i) => sum + v * l.coefficients[i], 0);
  const prob = sigmoid(z);
  return { price: priceFromProbability(prob, l), prob };
}

function getPriceRange(beds, baths, sqft) {
  const { price, prob } = runModel(beds, baths, sqft);
  const half = (prob >= 0.5 ? DATA.std_above : DATA.std_below) * 0.5;
  return { min: Math.round(Math.max(30000, price - half)), max: Math.round(price + half), price };
}

const CATEGORIES = [
  { name: 'Budget', min: 0, max: 150000, icon: '🏠', desc: 'Starter homes, condos, first-time buyer market', level: 1, features: ['Basic finishes', 'Standard appliances', 'Community amenities'] },
  { name: 'Affordable', min: 150000, max: 300000, icon: '🏡', desc: 'Family homes, townhouses, suburban living', level: 2, features: ['Updated kitchens', 'Hardwood floors', '2-car garage'] },
  { name: 'Mid-Range', min: 300000, max: 500000, icon: '🏘️', desc: 'Quality suburban homes, good school districts', level: 3, features: ['Granite counters', 'Master suite', 'Landscaped yard'] },
  { name: 'Premium', min: 500000, max: 800000, icon: '🏛️', desc: 'Upscale homes, premium locations, luxury finishes', level: 4, features: ["Chef's kitchen", 'Walk-in closets', 'High-end appliances'] },
  { name: 'Luxury', min: 800000, max: 1500000, icon: '🏰', desc: 'Luxury homes, exclusive neighborhoods, custom features', level: 5, features: ['Marble bathrooms', 'Wine cellar', 'Smart home tech'] },
  { name: 'Ultra-Luxury', min: 1500000, max: Infinity, icon: '💎', desc: 'Mansions, estates, ultra-premium locations', level: 6, features: ['Private elevators', 'Home theater', 'Infinity pool', 'Guest house'] },
];

function categorizePrice(price) {
  return CATEGORIES.find(c => c.min <= price && price < c.max) || CATEGORIES[CATEGORIES.length - 1];
}

function insightsFor(beds, baths, sqft, price, rangePercent, pricePerSqft) {
  const out = [];
  if (pricePerSqft < 120) out.push('💰 Exceptional value per square foot');
  else if (pricePerSqft > 220) out.push('💎 Ultra-premium price point');
  if (rangePercent < 20) out.push('🎯 High confidence prediction');
  else if (rangePercent > 35) out.push('⚠️ Wider uncertainty — unique configuration');
  if (beds >= 5) out.push('👑 Estate-level accommodations');
  else if (beds >= 4) out.push('👨‍👩‍👧‍👦 Great for large families');
  if (baths >= 4) out.push('🛁 Spa-level bathroom amenities');
  else if (baths >= 3) out.push('🚿 Premium bathroom count');
  if (sqft >= 3500) out.push('🏰 Mansion-class living space');
  else if (sqft < 1000) out.push('🏡 Compact / efficient layout');
  if (price >= 1500000) out.push('💎 Ultra-luxury tier');
  else if (price >= 800000) out.push('🏰 Luxury tier');
  else if (price >= 500000) out.push('🏛️ Premium market segment');
  return out;
}

/* --- SVG charts (no external libraries, works offline and on GitHub Pages) --- */
const svg = (w, h, body) => `<svg viewBox="0 0 ${w} ${h}" role="img">${body}</svg>`;

function comparisonChart(beds, baths, sqft, price) {
  const rows = [
    ['Your Estate', price, true],
    ['Similar -1 Bed', runModel(Math.max(1, beds - 1), baths, sqft).price, false],
    ['Similar +1 Bed', runModel(beds + 1, baths, sqft).price, false],
    ['Similar -0.5 Bath', runModel(beds, Math.max(1, baths - 0.5), sqft).price, false],
    ['Similar +0.5 Bath', runModel(beds, baths + 0.5, sqft).price, false],
    ['Similar -300 sqft', runModel(beds, baths, Math.max(400, sqft - 300)).price, false],
    ['Similar +300 sqft', runModel(beds, baths, sqft + 300).price, false],
  ];
  const left = 150, right = 520, top = 22, step = 32;
  const max = Math.max(...rows.map(r => r[1])) * 1.12;
  const body = rows.map(([label, value, target], i) => {
    const y = top + i * step;
    const width = (value / max) * (right - left);
    return `<text x="${left - 8}" y="${y + 15}" text-anchor="end" font-size="12" style="fill: var(--text)">${label}</text>
      <rect x="${left}" y="${y}" width="${width}" height="21" rx="2" style="fill: ${target ? 'var(--accent)' : 'var(--bar)'}; stroke: var(--border)"/>
      <text x="${left + width + 6}" y="${y + 15}" font-size="11" style="fill: var(--text)">${money(value)}</text>`;
  }).join('');
  return `<h3>Price comparisons</h3>` + svg(570, top + rows.length * step + 10, body);
}

function categoriesChart(price) {
  const current = categorizePrice(price);
  const left = 130, right = 540, top = 24, step = 44, cap = 3000000;
  const x = v => left + (v / cap) * (right - left);
  const body = CATEGORIES.map((c, i) => {
    const y = top + i * step;
    const isCurrent = c.name === current.name;
    const max = c.max === Infinity ? cap : c.max;
    return `<text x="${left - 8}" y="${y + 17}" text-anchor="end" font-size="12" style="fill: var(--text)">${c.icon} ${c.name}</text>
      <rect x="${x(c.min)}" y="${y}" width="${Math.max(2, x(max) - x(c.min))}" height="26" rx="2" style="fill: ${isCurrent ? 'var(--accent)' : 'var(--bar)'}; stroke: var(--border)" stroke-width="${isCurrent ? 2 : 1}"/>
      <text x="${x(c.min) + 6}" y="${y + 17}" font-size="10" style="fill: ${isCurrent ? 'var(--on-accent)' : 'var(--on-bar)'}">${money(c.min)}${c.max === Infinity ? '+' : ' – ' + money(c.max)} · L${c.level}</text>`;
  }).join('');
  const line = `<line x1="${x(price)}" y1="${top - 10}" x2="${x(price)}" y2="${top + CATEGORIES.length * step}" style="stroke: var(--accent)" stroke-width="3"/>
    <text x="${x(price)}" y="${top - 14}" text-anchor="middle" font-size="12" font-weight="bold" style="fill: var(--accent)">Your estate ${money(price)}</text>`;
  return `<h3>Market segments</h3>` + svg(570, top + CATEGORIES.length * step + 6, body + line);
}

function rangeChart(min, max, price) {
  const left = 50, right = 520, y = 75;
  const x = v => left + ((v - min * 0.85) / (max * 1.15 - min * 0.85)) * (right - left);
  const body = `<rect x="${x(min)}" y="${y - 12}" width="${x(max) - x(min)}" height="24" style="fill: var(--bar); stroke: var(--border)" stroke-width="2"/>
    <line x1="${left}" y1="${y}" x2="${right}" y2="${y}" style="stroke: var(--track)"/>
    <path d="M ${x(price)} ${y - 16} l 14 16 l -14 16 l -14 -16 Z" style="fill: var(--accent); stroke: var(--accent)" stroke-width="3"/>
    <text x="${x(min)}" y="${y - 22}" text-anchor="middle" font-size="12" font-weight="bold" style="fill: var(--muted)">MIN ${money(min)}</text>
    <text x="${x(max)}" y="${y - 22}" text-anchor="middle" font-size="12" font-weight="bold" style="fill: var(--muted)">MAX ${money(max)}</text>
    <text x="${x(price)}" y="${y + 42}" text-anchor="middle" font-size="13" font-weight="bold" style="fill: var(--text)">ESTIMATED ${money(price)}</text>`;
  return `<div class="chart"><h3>Estimated range</h3>${svg(570, 140, body)}</div>`;
}

/* --- Rendering --- */
const metric = (label, value, delta = '') => `<div class="metric"><span class="label">${label}</span><span class="value">${value}</span>${delta ? `<span class="delta">${delta}</span>` : ''}</div>`;

function renderSamples() {
  const samples = [
    ['🏠 Cottage', 2, 1, 900], ['🏡 Family Home', 3, 2, 1600],
    ['🏘️ Premium Home', 4, 3, 2400], ['🏰 Large Estate', 5, 4, 3500],
  ];
  document.getElementById('output').innerHTML = `<p class="hint">Configure property details on the left and click <strong>Predict Price</strong>.</p>
    <h3>Sample Predictions</h3>` + samples.map(([desc, beds, baths, sqft]) => {
    const { min, max, price } = getPriceRange(beds, baths, sqft);
    const logistic = runLogisticRegression(beds, baths, sqft);
    const cat = categorizePrice(price);
    return `<div class="sample"><strong>${desc}</strong> — NN ${money(price)} · Logistic ${money(logistic.price)} (${(logistic.prob * 100).toFixed(0)}% above) · ${cat.icon} ${cat.name}
      <small>Range: ${money(min)} – ${money(max)} · ${beds}BR ${baths}BA ${sqft.toLocaleString()}sqft</small></div>`;
  }).join('');
}

function renderResult(beds, baths, sqft) {
  const { min, max, price } = getPriceRange(beds, baths, sqft);
  const logistic = runLogisticRegression(beds, baths, sqft);
  const logisticAbove = logistic.prob >= 0.5;
  const logisticConfidence = Math.abs(logistic.prob - 0.5) * 200;
  const { prob } = runModel(beds, baths, sqft);
  const above = prob >= 0.5;
  const confidence = Math.abs(prob - 0.5) * 200;
  const cat = categorizePrice(price);
  const perSqft = price / sqft;
  const rangePercent = ((max - min) / price) * 100;
  const scenarios = [
    ['Current', beds, baths, sqft], ['+1 Bed', beds + 1, baths, sqft],
    ['+0.5 Bath', beds, baths + 0.5, sqft], ['+200 sqft', beds, baths, sqft + 200],
    ['-1 Bed', Math.max(1, beds - 1), baths, sqft],
  ];
  const rows = scenarios.map(([name, b, ba, s]) => {
    const pred = getPriceRange(b, ba, s).price;
    const diff = pred - price;
    return `<tr><td>${name}</td><td>${money(pred)}</td><td>${money(getPriceRange(b, ba, s).min)} – ${money(getPriceRange(b, ba, s).max)}</td><td>${diff >= 0 ? '+' : '−'}${money(Math.abs(diff))}</td><td>${(diff / price * 100).toFixed(1)}%</td></tr>`;
  }).join('');
  const insightList = insightsFor(beds, baths, sqft, price, rangePercent, perSqft);

  document.getElementById('output').innerHTML = `
    <div class="model-comparison">
      ${metric('Neural network', money(price), `${above ? 'Above' : 'Below'} Median · ${confidence.toFixed(1)}% confidence`)}
      ${metric('Logistic regression', money(logistic.price), `${logisticAbove ? 'Above' : 'Below'} Median · ${logisticConfidence.toFixed(1)}% confidence · ${logistic.price >= price ? '+' : '−'}${money(Math.abs(logistic.price - price))} vs NN`)}
    </div>
    ${metric('Price Range', `${money(min)} – ${money(max)}`)}
    ${metric('Median Threshold', money(DATA.price_threshold))}
    <div class="badge">${cat.icon} <strong>${cat.name}</strong> — ${cat.desc}</div>
    <p class="features">Expected features: ${cat.features.join(' · ')}</p>
    ${metric('$/sqft', money(perSqft))}
    ${metric('Range/sqft', `${money(min / sqft)} – ${money(max / sqft)}`)}
    ${metric('sqft/bed', (sqft / beds).toFixed(0))}
    ${metric('Uncertainty', `±${rangePercent.toFixed(1)}%`)}
    <h3>Charts</h3>
    <div class="chart-grid">
      <div class="chart">${comparisonChart(beds, baths, sqft, price)}</div>
      <div class="chart">${categoriesChart(price)}</div>
    </div>
    ${rangeChart(min, max, price)}
    <h3>Insights</h3>
    <ul class="insights">${insightList.map(i => `<li>${i}</li>`).join('')}</ul>
    <h3>What-if analysis</h3>
    <table><thead><tr><th>Scenario</th><th>Predicted</th><th>Range</th><th>Change</th><th>% Change</th></tr></thead><tbody>${rows}</tbody></table>`;
}

if (typeof document !== 'undefined') {
  const root = document.documentElement;
  const toggle = document.getElementById('theme-toggle');
  const syncToggle = () => {
    const dark = root.dataset.theme === 'dark';
    toggle.textContent = dark ? '☀️ Light' : '🌙 Dark';
    toggle.setAttribute('aria-pressed', String(dark));
  };
  syncToggle();
  toggle.addEventListener('click', () => {
    const dark = root.dataset.theme !== 'dark';
    if (dark) root.dataset.theme = 'dark';
    else delete root.dataset.theme;
    try { localStorage.setItem('theme', dark ? 'dark' : 'light'); } catch (e) {}
    syncToggle();
  });

  document.getElementById('median-caption').textContent = money(DATA.price_threshold);
  renderSamples();
  document.getElementById('prediction-form').addEventListener('submit', event => {
    event.preventDefault();
    renderResult(+document.getElementById('beds').value, +document.getElementById('baths').value, +document.getElementById('sqft').value);
  });
  document.querySelectorAll('#presets button').forEach(button => {
    button.addEventListener('click', () => {
      const { beds, baths, sqft } = button.dataset;
      document.getElementById('beds').value = beds;
      document.getElementById('baths').value = baths;
      document.getElementById('sqft').value = sqft;
      renderResult(+beds, +baths, +sqft);
    });
  });
}

if (typeof module !== 'undefined') {
  module.exports = { runModel, runLogisticRegression, getPriceRange, categorizePrice, insightsFor };
}
