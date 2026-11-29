// === STATE ===
let selectedAsset = null;
let assetData = [];
let currentDetail = null;

// === HELPERS ===
function fmt(v) {
  if (v === null || v === undefined || v === 0) return '-';
  v = parseFloat(v);
  if (v >= 1000) return v.toLocaleString(undefined, {maximumFractionDigits: 1});
  if (v >= 1) return v.toFixed(2);
  return v.toFixed(4);
}
function pc(v) { return v >= 0 ? 'g' : 'r'; }

// === API ===
async function fj(url) { return (await fetch(url)).json(); }

async function loadOverview() {
  try {
    const d = await fj('/api/overview');
    const p = d.performance || {};
    const pnl = d.unrealized_pnl || 0;
    document.getElementById('updateTime').textContent = d.timestamp;

    // Signed-number helper: colour + sign, fixed decimals.
    function setSigned(id, v, decimals = 2, suffix = '') {
      const el = document.getElementById(id);
      if (v === null || v === undefined || Number.isNaN(v)) { el.textContent = '--'; return; }
      el.textContent = (v >= 0 ? '+' : '') + Number(v).toFixed(decimals) + suffix;
      el.className = 'v ' + pc(v);
    }

    // Total P&L = every settled live trade + current floating P&L.
    setSigned('sPnl', p.total_pnl ?? pnl, 2);
    document.getElementById('sPnlS').textContent =
      '已实现 ' + (p.total_realized_pnl ?? 0).toFixed(2) + ' + 浮动 ' + pnl.toFixed(2);

    // Win rate by closed trades.
    const nClosed = p.closed_trades || 0;
    const winEl = document.getElementById('sWin');
    if (nClosed > 0) {
      winEl.textContent = p.win_rate.toFixed(1) + '%';
      winEl.className = 'v ' + (p.win_rate >= 50 ? 'g' : 'r');
    } else { winEl.textContent = '--'; }
    document.getElementById('sWinS').textContent =
      nClosed + ' 笔平仓 (' + (p.win_trades || 0) + '胜' + (p.loss_trades || 0) + '负)';

    // Profit/loss ratio (avg win / avg loss).
    const plEl = document.getElementById('sPL');
    plEl.textContent = (p.profit_loss_ratio === null || p.profit_loss_ratio === undefined) ? '--' : p.profit_loss_ratio.toFixed(2);

    document.getElementById('sPos').textContent = d.position_count + '/' + d.max_positions;
    document.getElementById('sPosS').textContent = d.position_count >= 6 ? '已满' : (6 - d.position_count) + '空闲';
    document.getElementById('sEq').textContent = ((d.balance.total || 0) + pnl).toFixed(0);

    // Max drawdown (negative USDT on the cumulative realized-P&L curve).
    setSigned('sDd', p.max_drawdown, 2);

    // Daily P&L since local 00:00 (today's settled + current floating).
    setSigned('sDaily', p.daily_pnl, 2);

    // Sharpe ratio on per-trade returns.
    const shEl = document.getElementById('sSharpe');
    shEl.textContent = (p.sharpe === null || p.sharpe === undefined) ? '--' : p.sharpe.toFixed(2);
    shEl.className = 'v ' + pc(p.sharpe || 0);

    document.getElementById('sBias').textContent = d.position_count > 0 ? '持仓中' : '中性';
    document.getElementById('sExp').textContent = '暴露 ' + Math.round(d.position_count / d.max_positions * 100) + '%';
  } catch (e) {}
}

async function loadAssets() {
  try {
    const d = await fj('/api/assets');
    assetData = d.assets;
    document.getElementById('agTime').textContent = d.timestamp;
    renderAssets();
  } catch (e) {}
}

function renderAssets() {
  document.getElementById('agrid').innerHTML = assetData.map(a => {
    const cls = a.status === 'holding' ? 'hold' : a.status === 'watching' ? 'watch' : 'idle';
    const sb = a.signal === 'LONG' ? 'bl' : a.signal === 'SHORT' ? 'bs' : 'bh';
    const stb = a.is_position ? 'bl' : 'bw';
    const stt = a.is_position ? '持仓' : a.status === 'watching' ? '观察' : '空闲';
    const sic = a.is_position ? 'sio' : 'sif';
    const sin = a.is_position ? 'P' : '';
    return `<div class="acard ${cls} ${selectedAsset === a.asset ? 'sel' : ''}" data-asset="${a.asset}" onclick="selAsset('${a.asset}')">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;">
        <div><div class="an">${a.name}</div><div class="as">${a.asset}</div></div>
        <div class="si ${sic}">${sin}</div>
      </div>
      <div class="ap">${fmt(a.price)}</div>
      <div class="asig"><span class="bg ${sb}">${a.signal}</span><span class="bg ${stb}">${stt}</span></div>
      <div class="ad">${a.confidence}% ${a.distance_pct ? (a.distance_pct > 0 ? '+' : '') + a.distance_pct + '%' : ''}</div>
    </div>`;
  }).join('');
}

// === SELECT ASSET — instant switch ===
function selAsset(asset) {
  if (selectedAsset === asset && currentDetail) return;
  selectedAsset = asset;
  // Instant UI feedback
  document.querySelectorAll('.acard').forEach(c => c.classList.toggle('sel', c.dataset.asset === asset));
  const name = assetData.find(a => a.asset === asset)?.name || asset;
  document.getElementById('cTitle').textContent = name + ' (' + asset + ')';
  document.getElementById('cInfo').innerHTML = '<span style="color:var(--dim)">加载中...</span>';
  document.getElementById('llmPanel').innerHTML = '<div style="color:var(--dim);text-align:center;padding:40px;">加载中...</div>';
  drawLoading();
  loadDetail(asset);
}

async function loadDetail(asset) {
  try {
    const d = await fj('/api/asset/' + asset);
    if (selectedAsset !== asset) return;
    currentDetail = d;
    renderInfo(d);
    renderChart(d);
    renderLLM(d);
  } catch (e) {
    document.getElementById('llmPanel').innerHTML = '<div style="color:var(--red);text-align:center;padding:40px;">加载失败</div>';
  }
}

function renderInfo(d) {
  const h = d.history || [];
  if (!h.length) { document.getElementById('cInfo').innerHTML = '<span style="color:var(--dim)">无数据</span>'; return; }
  const hi = Math.max(...h.map(c => c.h)), lo = Math.min(...h.map(c => c.l));
  const cur = d.current_price || h[h.length - 1].c;
  const vol = h.reduce((s, c) => s + c.v, 0);
  const open = h[0].o;
  const chg = (cur - open) / open * 100;
  const cc = chg >= 0 ? 'g' : 'r';
  document.getElementById('cInfo').innerHTML = `
    <span>当前 <b>${fmt(cur)}</b></span>
    <span>最高 <b class="g">${fmt(hi)}</b></span>
    <span>最低 <b class="r">${fmt(lo)}</b></span>
    <span>涨跌 <b class="${cc}">${chg >= 0 ? '+' : ''}${chg.toFixed(2)}%</b></span>
    <span>成交量 <b>${vol >= 1e6 ? (vol / 1e6).toFixed(1) + 'M' : vol >= 1e3 ? (vol / 1e3).toFixed(1) + 'K' : vol.toFixed(0)}</b></span>
    <span>周期 <b>${h.length}根1H</b></span>`;
}

// === CHART ===
function drawLoading() {
  const cv = document.getElementById('priceChart');
  const ctx = cv.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  cv.width = cv.offsetWidth * dpr; cv.height = cv.offsetHeight * dpr;
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cv.offsetWidth, cv.offsetHeight);
  ctx.fillStyle = '#787b86'; ctx.font = '14px monospace'; ctx.textAlign = 'center';
  ctx.fillText('加载中...', cv.offsetWidth / 2, cv.offsetHeight / 2);
}

function renderChart(d) {
  const cv = document.getElementById('priceChart');
  const ctx = cv.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const W = cv.offsetWidth, H = cv.offsetHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const h = d.history || [];
  if (h.length < 2) {
    ctx.fillStyle = '#787b86'; ctx.font = '14px monospace'; ctx.textAlign = 'center';
    ctx.fillText('数据不足', W / 2, H / 2);
    return;
  }

  const padL = 8, padR = 75, padT = 8, padB = 22, gap = 12;
  const cw = W - padL - padR;
  const ph = (H - padT - padB - gap) * 0.72;
  const vh = (H - padT - padB - gap) * 0.28;
  const vTop = padT + ph + gap;

  // Price range (include key levels)
  let minP = Math.min(...h.map(c => c.l)), maxP = Math.max(...h.map(c => c.h));
  if (d.rules) d.rules.forEach(r => {
    ['entry_price', 'stop_loss', 'take_profit'].forEach(k => {
      const v = r[k]; if (v > 0) { minP = Math.min(minP, v); maxP = Math.max(maxP, v); }
    });
  });
  const rng = maxP - minP || 1;
  minP -= rng * 0.08; maxP += rng * 0.08;
  const ys = ph / (maxP - minP);
  const pY = v => padT + ph - (v - minP) * ys;

  // Volume
  const maxV = Math.max(...h.map(c => c.v)) || 1;
  const vs = vh / maxV;

  const n = h.length;
  const cW = Math.max(cw / n * 0.7, 1);
  const sx = cw / n;

  // Grid + price labels
  ctx.strokeStyle = '#2a2e39'; ctx.lineWidth = 0.5;
  ctx.fillStyle = '#787b86'; ctx.font = '9px monospace'; ctx.textAlign = 'left';
  for (let i = 0; i <= 5; i++) {
    const y = padT + ph * i / 5;
    const price = maxP - (maxP - minP) * i / 5;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + cw, y); ctx.stroke();
    ctx.fillText(fmt(price), padL + cw + 4, y + 3);
  }

  // Vol separator
  ctx.strokeStyle = '#2a2e39';
  ctx.beginPath(); ctx.moveTo(padL, vTop); ctx.lineTo(padL + cw, vTop); ctx.stroke();
  ctx.fillStyle = '#787b86'; ctx.fillText('Vol', padL + cw + 4, vTop + 8);

  // Candles + volume
  h.forEach((c, i) => {
    const x = padL + i * sx + sx / 2;
    const up = c.c >= c.o;
    const col = up ? '#089981' : '#f23645';
    const yO = pY(c.o), yC = pY(c.c);
    ctx.fillStyle = col;
    ctx.fillRect(x - cW / 2, Math.min(yO, yC), cW, Math.max(Math.abs(yC - yO), 1));
    ctx.strokeStyle = col; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, pY(c.h)); ctx.lineTo(x, pY(c.l)); ctx.stroke();
    // Vol bar
    const vH = c.v * vs;
    ctx.fillStyle = up ? 'rgba(8,153,129,0.35)' : 'rgba(242,54,69,0.35)';
    ctx.fillRect(x - cW / 2, vTop + vh - vH, cW, vH);
  });

  // Current price line
  const cur = d.current_price || h[h.length - 1].c;
  if (cur > 0) {
    const y = pY(cur);
    ctx.strokeStyle = '#2962ff'; ctx.lineWidth = 1; ctx.setLineDash([2, 3]);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + cw, y); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#2962ff';
    ctx.fillRect(padL + cw, y - 7, padR - 4, 14);
    ctx.fillStyle = '#fff'; ctx.font = 'bold 9px monospace'; ctx.textAlign = 'center';
    ctx.fillText(fmt(cur), padL + cw + padR / 2, y + 3);
  }

  // Key levels
  const lc = {entry_price: '#f0b90b', stop_loss: '#f23645', take_profit: '#089981'};
  const ll = {entry_price: '入场', stop_loss: '止损', take_profit: '止盈'};
  if (d.rules) {
    d.rules.forEach(r => {
      ['entry_price', 'stop_loss', 'take_profit'].forEach(k => {
        const v = r[k];
        if (v > 0 && v >= minP && v <= maxP) {
          const y = pY(v);
          ctx.strokeStyle = lc[k]; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
          ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + cw, y); ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = lc[k]; ctx.font = 'bold 9px monospace'; ctx.textAlign = 'left';
          ctx.fillText(ll[k] + ' ' + fmt(v), padL + 2, y - 2);
        }
      });
    });
  }

  // Time axis
  ctx.fillStyle = '#787b86'; ctx.font = '8px monospace'; ctx.textAlign = 'center';
  [0, Math.floor(n / 2), n - 1].forEach(i => {
    const x = padL + i * sx + sx / 2;
    const t = new Date(h[i].t * 1000);
    ctx.fillText((t.getMonth() + 1) + '/' + t.getDate() + ' ' + String(t.getHours()).padStart(2, '0') + ':00', x, H - 6);
  });
}

// === LLM PANEL — detailed Chinese analysis ===
function renderLLM(d) {
  const p = document.getElementById('llmPanel');
  const llm = d.llm_analysis;
  const rules = d.rules || [];

  if (!llm && !rules.length) {
    p.innerHTML = '<div style="color:var(--dim);text-align:center;padding:40px;">该标的暂无活跃条件单或LLM分析</div>';
    return;
  }

  let html = '';
  const r = rules[0] || {};
  const ruleTypeMap = {
    'opportunity_rally_sell': '逢高做空机会',
    'opportunity_dip_buy': '逢低买入机会',
    'direct_entry': '直接入场',
    'news_triggered': '新闻触发',
    'post_entry_opportunity': '入场后机会',
    'open_position': '当前持仓',
  };
  const ruleTypeName = ruleTypeMap[r.rule_type] || r.rule_type || '条件单';

  // === 1. 信号概要 ===
  const sig = llm?.signal || r.signal || 'HOLD';
  const conf = llm?.confidence || r.confidence || 0;
  const confCol = conf >= 60 ? 'var(--green)' : conf >= 30 ? 'var(--yellow)' : 'var(--red)';
  const sigCol = sig === 'LONG' ? 'var(--green)' : sig === 'SHORT' ? 'var(--red)' : 'var(--dim)';
  const sigText = sig === 'LONG' ? '做多' : sig === 'SHORT' ? '做空' : '观望';
  html += `<div class="ls">
    <div class="lt">信号概要</div>
    <div style="display:flex;align-items:center;gap:12px;margin-bottom:8px;">
      <span style="font-size:18px;font-weight:700;color:${sigCol}">${sigText}</span>
      <span class="bg ${sig === 'LONG' ? 'bl' : sig === 'SHORT' ? 'bs' : 'bh'}">${sig}</span>
      <span style="font-size:11px;color:var(--dim)">${ruleTypeName}</span>
    </div>
    <div class="lc">
      <span style="font-size:11px;color:var(--dim)">置信度</span>
      <div class="cb"><div class="cf" style="width:${conf}%;background:${confCol}"></div></div>
      <span style="font-size:12px;font-weight:700">${conf}%</span>
    </div>
  </div>`;

  // === 2. 关键点位 + 解释 ===
  if (r.entry_price > 0 || r.stop_loss > 0 || r.take_profit > 0) {
    html += `<div class="ls">
      <div class="lt">关键点位与逻辑</div>
      <div class="lpts">
        <div class="lp">
          <div class="ll">入场点</div>
          <div class="lv" style="color:var(--yellow)">${fmt(r.entry_price)}</div>
          <div class="le">${r.entry_price > 0 ? _entryExplain(r, d.current_price) : '-'}</div>
        </div>
        <div class="lp">
          <div class="ll">止损点</div>
          <div class="lv" style="color:var(--red)">${fmt(r.stop_loss)}</div>
          <div class="le">${r.stop_loss > 0 ? _slExplain(r) : '-'}</div>
        </div>
        <div class="lp">
          <div class="ll">止盈点</div>
          <div class="lv" style="color:var(--green)">${fmt(r.take_profit)}</div>
          <div class="le">${r.take_profit > 0 ? _tpExplain(r) : '-'}</div>
        </div>
      </div>
    </div>`;

    // 距离当前价
    if (r.rule_type === 'open_position') {
      const sideText = r.signal === 'SHORT' ? '做空' : '做多';
      html += `<div style="font-size:11px;color:var(--dim);margin-top:6px;">当前持有${sideText}仓位，入场成本 ${fmt(r.entry_price)}，止损/止盈为交易所挂单水平</div>`;
    } else if (d.current_price > 0 && r.entry_price > 0) {
      const dist = ((r.entry_price - d.current_price) / d.current_price * 100);
      const dir = r.signal === 'SHORT' ? '需上涨' : '需下跌';
      html += `<div style="font-size:11px;color:var(--dim);margin-top:6px;">当前价 ${fmt(d.current_price)}，${dir} ${Math.abs(dist).toFixed(1)}% 触发入场</div>`;
    }

    // 条件描述
    if (r.condition_desc) {
      html += `<div style="font-size:11px;color:var(--text);margin-top:6px;line-height:1.6;">${r.condition_desc}</div>`;
    }
  }

  // === 3. LLM 推理分析 ===
  if (llm?.reasoning) {
    html += `<div class="ls">
      <div class="lt">LLM 分析推理</div>
      <div class="lr">${llm.reasoning}</div>
    </div>`;
  }

  // === 3.5 信号有效性评估 ===
  if (llm?.signal_validity_assessment) {
    const sva = llm.signal_validity_assessment;
    html += `<div class="ls">
      <div class="lt">信号有效性评估</div>
      <div style="font-size:12px;line-height:1.8;">
        ${sva.ta_assessment ? `<div><b style="color:var(--accent)">技术分析:</b> ${sva.ta_assessment}</div>` : ''}
        ${sva.macro_assessment ? `<div><b style="color:var(--orange)">宏观环境:</b> ${sva.macro_assessment}</div>` : ''}
        ${sva.news_assessment ? `<div><b style="color:var(--purple)">新闻情绪:</b> ${sva.news_assessment}</div>` : ''}
      </div>
    </div>`;
  }

  // === 3.6 共识与反面论据 ===
  if (llm?.consensus_analysis || llm?.strongest_counterargument) {
    html += `<div class="ls">
      <div class="lt">共识与反面论据</div>
      <div style="font-size:12px;line-height:1.8;">
        ${llm.consensus_analysis ? `<div><b>共识分析:</b> ${llm.consensus_analysis}</div>` : ''}
        ${llm.strongest_counterargument ? `<div style="color:var(--red);margin-top:4px;"><b>最强反面论据:</b> ${llm.strongest_counterargument}</div>` : ''}
      </div>
    </div>`;
  }

  // === 4. 风险与催化剂 ===
  if (llm?.key_risks?.length || llm?.catalysts?.length) {
    html += '<div class="ls"><div class="lt">风险与催化剂</div>';
    if (llm.key_risks?.length) html += `<div class="lrisk">⚠ <b>风险：</b>${llm.key_risks.join('；')}</div>`;
    if (llm.catalysts?.length) html += `<div class="lopp">▲ <b>催化剂：</b>${llm.catalysts.join('；')}</div>`;
    html += '</div>';
  }

  // === 5. 观点失效条件 ===
  if (r.stop_loss > 0) {
    const failDir = r.signal === 'SHORT' ? '向上突破' : '向下跌破';
    html += `<div class="ls">
      <div class="lt">观点失效条件</div>
      <div style="font-size:12px;color:var(--text);line-height:1.7;">
        价格${failDir} <b style="color:var(--red)">${fmt(r.stop_loss)}</b>，该做空/做多逻辑不再成立，应止损离场。
      </div>
    </div>`;
  }

  // === 6. 仓位建议 ===
  html += `<div class="ls">
    <div class="lt">仓位建议</div>
    <div style="font-size:12px;color:var(--text);line-height:1.7;">
      ${_positionAdvice(r, conf)}
    </div>
  </div>`;

  p.innerHTML = html;
}

function _entryExplain(r, curPrice) {
  if (r.rule_type === 'opportunity_rally_sell') {
    return `价格反弹至阻力位附近做空，当前 ${fmt(curPrice)}`;
  } else if (r.rule_type === 'opportunity_dip_buy') {
    return `价格回调至支撑位附近买入，当前 ${fmt(curPrice)}`;
  } else if (r.rule_type === 'news_triggered') {
    return `新闻情绪极端触发，紧急入场`;
  } else if (r.rule_type === 'direct_entry') {
    return `信号明确，当前价直接入场`;
  }
  return '条件触发即入场';
}

function _slExplain(r) {
  if (r.signal === 'SHORT') {
    return `价格向上突破此位，做空逻辑失效`;
  }
  return `价格向下跌破此位，做多逻辑失效`;
}

function _tpExplain(r) {
  if (r.signal === 'SHORT') {
    return `价格跌至此位，做空目标达成`;
  }
  return `价格涨至此位，做多目标达成`;
}

function _positionAdvice(r, conf) {
  if (conf >= 60) return `置信度较高，建议标准仓位（总资金10-15%）。最多占用6个仓位中的1个。`;
  if (conf >= 30) return `置信度一般，建议半仓（总资金5-8%）。关注触发后的走势再决定加仓。`;
  return `置信度偏低，建议轻仓试水（总资金2-3%）或观望。`;
}

// === POSITIONS ===
async function loadPositions() {
  try {
    const d = await fj('/api/positions');
    document.getElementById('posSum').textContent = d.total_occupied + '/' + d.max;
    document.getElementById('pgrid').innerHTML = d.slots.map(s => {
      if (s.occupied) {
        const c = s.pnl >= 0 ? 'g' : 'r';
        return `<div class="ps occ">
          <div style="font-weight:600;font-size:11px">${s.name}</div>
          <div style="font-size:10px">${s.side === 'long' ? '做多' : '做空'} ${s.leverage}x</div>
          <div style="font-size:14px;font-weight:700" class="${c}">${s.pnl >= 0 ? '+' : ''}${s.pnl.toFixed(2)}</div>
          <div style="font-size:10px" class="${c}">${s.pnl_pct >= 0 ? '+' : ''}${s.pnl_pct}%</div>
        </div>`;
      }
      return `<div class="ps free"><div style="color:var(--dim);text-align:center">空闲 #${s.slot}</div></div>`;
    }).join('');
  } catch (e) {}
}

// === REPORTS ===
async function loadReports() {
  try {
    const d = await fj('/api/reports');
    const el = document.getElementById('rlist');
    if (!d.reports?.length) { el.innerHTML = '<div style="color:var(--dim);text-align:center;padding:20px;">暂无报告</div>'; return; }
    el.innerHTML = d.reports.map(r => {
      const t = r.time.replace('T', ' ').substring(0, 16);
      return `<div class="ri"><span>${t} · ${r.name}</span><button class="btn" onclick="window.open('/reports/${r.name}')">HTML</button></div>`;
    }).join('');
  } catch (e) {}
}

async function manualRefresh() {
  try {
    const d = await fj('/api/manual_refresh');
    document.getElementById('updateTime').textContent = d.timestamp;
    loadOverview(); loadAssets(); loadPositions();
    if (selectedAsset) loadDetail(selectedAsset);
  } catch (e) {}
}

// === INIT ===
async function init() {
  await loadOverview();
  await loadAssets();
  await loadPositions();
  await loadReports();
  if (assetData.length > 0) selAsset(assetData[0].asset);
}

init();
setInterval(() => { loadOverview(); loadAssets(); loadPositions(); }, 30000);
