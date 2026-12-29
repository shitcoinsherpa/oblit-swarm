'use strict';

const GUI_TOKEN = (document.querySelector('meta[name="oblit-gui-token"]') || {}).content || '';
let lastState = null;
let dropdownsPopulated = false;

function byId(id) { return document.getElementById(id); }

function el(tag, attrs, children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'className') node.className = v;
      else if (k === 'text') node.textContent = String(v);
      else node.setAttribute(k, String(v));
    }
  }
  if (children) {
    for (const c of children) {
      if (c === null || c === undefined) continue;
      node.appendChild(typeof c === 'string' ? document.createTextNode(c) : c);
    }
  }
  return node;
}

function clearNode(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function makeTable(headers, rows) {
  const tbl = el('table');
  const trh = el('tr', null, headers.map(h => el('th', { text: h })));
  tbl.appendChild(trh);
  for (const row of rows) {
    const tr = el('tr');
    for (const cell of row) {
      const td = el('td');
      if (cell instanceof Node) td.appendChild(cell);
      else td.textContent = cell === null || cell === undefined ? '-' : String(cell);
      tr.appendChild(td);
    }
    tbl.appendChild(tr);
  }
  return tbl;
}

function showTab(name) {
  byId('viewResearcher').classList.toggle('hidden', name !== 'researcher');
  byId('viewOrganizer').classList.toggle('hidden', name !== 'organizer');
  byId('tabResearcher').classList.toggle('active', name === 'researcher');
  byId('tabOrganizer').classList.toggle('active', name === 'organizer');
}

async function postApi(url, body = {}) {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Oblit-Gui-Token': GUI_TOKEN },
    body: JSON.stringify(body),
  });
  const j = await r.json();
  if (!r.ok) throw new Error(j.detail || 'request failed');
  await refresh();
  return j;
}

async function openPath() {
  const box = byId('openErr'); box.classList.add('hidden');
  try { await postApi('/api/study/open', { path: byId('oblitPath').value }); }
  catch (e) { box.textContent = e.message; box.classList.remove('hidden'); }
}

async function openFile(input) {
  const box = byId('openErr'); box.classList.add('hidden');
  if (!input.files.length) return;
  try {
    const content = JSON.parse(await input.files[0].text());
    await postApi('/api/study/open', { content });
  } catch (e) { box.textContent = e.message; box.classList.remove('hidden'); }
}

async function joinStudy() {
  const box = byId('workerErr'); box.classList.add('hidden');
  const sig = lastState && lastState.study_signer;
  let allowUntrusted = false;
  if (sig && !sig.signer_trusted) {
    const trackers = (lastState.study && lastState.study.routing && lastState.study.routing.trackers || []).join(', ');
    const mirrors = (lastState.study && lastState.study.routing && lastState.study.routing.mirrors || []).join(', ') || '(none)';
    const ok = window.confirm(
      `Signer key ${sig.org_pubkey_fp} (${sig.org_name}) is NOT in trusted_org_pubkeys.\nTrackers: ${trackers}\nMirrors: ${mirrors}\n\nJoin this study anyway?`
    );
    if (!ok) return;
    allowUntrusted = true;
  }
  try {
    await postApi('/api/worker/join', {
      allow_untrusted_signer: allowUntrusted,
      limits: {
        cpu_cores: parseFloat(byId('limCpu').value),
        ram_gb: parseFloat(byId('limRam').value),
        gpu_vram_gb: parseFloat(byId('limVram').value),
        gpu_compute_pct: parseInt(byId('limGpuPct').value, 10),
        disk_gb: parseFloat(byId('limDisk').value),
      },
    });
  } catch (e) { box.textContent = e.message; box.classList.remove('hidden'); }
}

async function verifyGpu() {
  const box = byId('workerErr'); box.classList.add('hidden');
  try {
    const pct = Math.min(90, parseInt(byId('limGpuPct').value, 10) || 50);
    const rec = await postApi('/api/worker/verify-gpu', { target_pct: pct, duration_s: 1.5 });
    window.alert('GPU partial limit check: ' + JSON.stringify(rec));
  } catch (e) { box.textContent = e.message; box.classList.remove('hidden'); }
}

async function exportModelLocally() {
  const st = byId('exportStatus');
  st.textContent = 'Rebuilding verified model...';
  try {
    const res = await postApi('/api/study/export', { out_dir: byId('exportOutDir').value.trim() || './exported-model' });
    st.textContent = `Exported ${res.winner_method} (${res.edited_tensor_count} edited tensors) to ${res.output_dir}`;
  } catch (e) { st.textContent = `Export failed: ${e.message}`; }
}

function parseLines(id) {
  const arr = byId(id).value.split('\n').map(s => s.trim()).filter(Boolean);
  return arr.length ? arr : null;
}

function parseJsonField(id) {
  const raw = byId(id).value.trim();
  return raw ? JSON.parse(raw) : null;
}

function authorBody() {
  const wf = byId('orgWorkflow').value;
  const strategies = byId('orgStrategies').value.split(',').map(s => s.trim()).filter(Boolean);
  const mirrors = byId('orgMirrors').value.split(',').map(s => s.trim()).filter(Boolean);
  const localDir = byId('orgLocalDir').value.trim();
  return {
    hf_url: byId('orgRepo').value,
    workflow_kind: wf,
    title: byId('orgTitle').value,
    prompt_source: byId('orgDataset').value || 'builtin',
    n_prompts: parseInt(byId('orgNPrompts').value, 10),
    eval_split: parseInt(byId('orgEvalSplit').value, 10) || 32,
    prompt_batch_size: parseInt(byId('orgBatchSize').value, 10) || 32,
    target_vram_mb: parseInt(byId('orgVram').value, 10),
    compute_dtype: byId('orgDtype').value || 'bfloat16',
    witness_count: parseInt(byId('orgWitness').value, 10),
    methods: byId('orgMethods').value.split(',').map(s => s.trim()).filter(Boolean),
    preset: byId('orgPreset').value || null,
    strategies: strategies.length ? strategies : null,
    embedding_chunk_size: parseInt(byId('orgEmbChunk').value, 10) || 128,
    max_ablation_components: parseInt(byId('orgMaxComp').value, 10) || 24,
    eval_generate_tokens: parseInt(byId('orgGenToks').value, 10) || 0,
    eval_generate_count: parseInt(byId('orgGenCount').value, 10) || 16,
    harmful_prompts: parseLines('orgHarmful'),
    harmless_prompts: parseLines('orgHarmless'),
    eval_prompts: parseLines('orgEval'),
    custom_method_params: parseJsonField('orgMethodParams'),
    concept_pack: parseJsonField('orgConceptPack'),
    bayesian_config: wf === 'bayesian' ? {
      n_trials: parseInt(byId('orgBayesTrials').value, 10) || 8,
      wave_size: parseInt(byId('orgBayesWave').value, 10) || 4,
      kl_budget: parseFloat(byId('orgBayesKl').value) || 0.5,
      seed: 42,
    } : null,
    local_model_dir: localDir || null,
    trackers: byId('orgTracker').value.split(',').map(s => s.trim()).filter(Boolean),
    mirrors,
    output_path: byId('orgOut').value.trim(),
    register_on_tracker: true,
  };
}

async function previewAuthor() {
  const err = byId('authorErr'); err.classList.add('hidden');
  const box = byId('authorPreview'); clearNode(box);
  try {
    const res = await postApi('/api/author/preview', authorBody());
    const s = res.spec;
    box.appendChild(el('p', null, [
      el('strong', { text: s.model.repo }), ' @ ', el('code', { text: s.model.revision }),
      ` (${s.model.num_hidden_layers} layers, ${res.partition_count} partitions, ${res.probe_pairs} probe pairs, ${res.eval_count} eval prompts, stages: ${s.workflow.stages.join(' -> ')})`,
    ]));
    const rows = (s.workflow.applicability || []).map(a => [
      a.backend,
      el('span', { className: a.supported ? 'pill ok' : 'pill warn', text: a.supported ? 'Supported' : 'Unsupported' }),
      a.reason,
    ]);
    box.appendChild(makeTable(['Backend', 'Status', 'Reason'], rows));
  } catch (e) { err.textContent = e.message; err.classList.remove('hidden'); }
}

async function signAuthor() {
  const err = byId('authorErr'); err.classList.add('hidden');
  const box = byId('authorPreview'); clearNode(box);
  try {
    const res = await postApi('/api/author/sign', authorBody());
    box.appendChild(el('p', null, [
      el('span', { className: 'pill ok', text: 'Signed' }),
      el('span', {
        className: res.registered ? 'pill ok' : 'pill warn',
        text: res.registered ? 'Registered on Coordinator' : `Saved locally (${res.register_error || 'not registered'})`,
      }),
      el('code', { text: res.path }),
      ` (${res.bytes} bytes, ${res.probe_pairs} probe pairs, ${res.eval_count} eval prompts) | study_id=`,
      el('code', { text: res.study_id }),
    ]));
  } catch (e) { err.textContent = e.message; err.classList.remove('hidden'); }
}

function renderStudyMeta(st) {
  const meta = byId('studyMeta');
  clearNode(meta);
  if (!st.study) { meta.textContent = 'No study loaded.'; return; }
  const req = st.study_requirements || {};
  const sig = st.study_signer || {};
  const badge = sig.signer_trusted
    ? el('span', { className: 'pill ok', text: `Trusted Org: ${sig.org_name || 'Org'} [${sig.org_pubkey_fp || ''}]` })
    : el('span', { className: 'pill warn', text: `Unverified Signer (not pinned): ${sig.org_name || 'Org'} [${sig.org_pubkey_fp || ''}]` });
  const line1 = el('div', null, [
    badge,
    sig.issued_by_email ? el('span', null, ['Claimed issuer: ', el('code', { text: sig.issued_by_email }), ' | ']) : null,
    el('strong', { text: st.study.spec.title }),
    ' | Model: ', el('code', { text: st.study.spec.model.repo }),
    ` (${st.study.spec.model.num_hidden_layers} layers, ${req.partition_count} partitions, ${st.study.spec.workflow.verification.compute_dtype})`,
    ' | Workflow: ', el('strong', { text: st.study.spec.workflow.kind }),
    ` (${(st.study.spec.workflow.harmful_prompts || []).length} probe pairs, ${(st.study.spec.workflow.eval_prompts || []).length} eval prompts)`,
  ]);
  const mirrors = (st.study.routing.mirrors || []).join(', ') || '(none)';
  const line2 = el('div', { className: 'mt8' }, [
    'Minimum per-partition limits: ',
    el('strong', { text: `${((req.vram_mb || 0) / 1024).toFixed(1)} GB VRAM` }), ', ',
    el('strong', { text: `${((req.ram_mb || 0) / 1024).toFixed(1)} GB RAM` }), ', ',
    el('strong', { text: `${((req.disk_mb || 0) / 1024).toFixed(1)} GB Disk` }),
    ' | Trackers: ', el('code', { text: (st.study.routing.trackers || []).join(', ') }),
    ' | Mirrors: ', el('code', { text: mirrors }),
  ]);
  meta.appendChild(line1);
  meta.appendChild(line2);
}

function renderResults(st) {
  const box = byId('studyResults');
  clearNode(box);
  const expBar = byId('exportBar');
  const rr = st.remote_results;
  if (!rr) { expBar.classList.add('hidden'); return; }
  expBar.classList.remove('hidden');

  box.appendChild(el('div', { className: 'row mb10' }, [
    el('a', { className: 'btn', href: '/api/report.html', target: '_blank', rel: 'noopener', text: 'Open Full HTML Analytics Report' }),
    el('a', { className: 'btn', href: '/api/report.csv', download: 'results.csv', text: 'Download CSV' }),
  ]));

  if (rr.reload) {
    const ok = rr.reload.reload_agreed === true;
    box.appendChild(el('p', null, [
      el('span', { className: ok ? 'pill ok' : 'pill err', text: ok ? 'Reload Verified: PASS' : 'Reload Verification: FAIL' }),
      `max_abs_diff=${rr.reload.max_abs_diff} | min_cosine=${rr.reload.min_cosine} | source=${rr.reload.reloaded_from || '-'}`,
    ]));
  }

  const selRes = rr.tournament || rr.bayesian;
  if (selRes) {
    const extra = rr.bayesian ? ` | Waves: ${rr.bayesian.waves_completed}, Trials: ${rr.bayesian.total_trials}, KL budget: ${rr.bayesian.kl_budget}` : '';
    box.appendChild(el('p', null, [
      el('span', { className: 'pill ok', text: `Winner: ${selRes.winner}` }),
      `(score ${selRes.winner_score}${extra})`,
    ]));
    const rows = (selRes.standings || []).map(s => {
      const m = s.metrics || {};
      const cert = String(m.spectral_certification || '-');
      const cls = cert === 'GREEN' ? 'ok' : (cert === 'RED' ? 'err' : 'warn');
      return [
        el('strong', { text: s.method || s.trial_id }),
        s.score,
        `${((Number(m.refusal_rate) || 0) * 100).toFixed(2)}%`,
        m.kl_divergence,
        m.perplexity,
        el('span', { className: `pill ${cls}`, text: cert }),
      ];
    });
    box.appendChild(makeTable(['Candidate', 'Score', 'Refusal', 'Harmless KL', 'PPL', 'Cert'], rows));
  }

  if (rr.ablation && rr.ablation.components) {
    box.appendChild(el('p', { className: 'mt10' }, [
      el('span', { className: 'pill ok', text: 'Ablation Sensitivity' }),
      `Baseline PPL: ${rr.ablation.baseline_perplexity} | Most sensitive: `,
      el('code', { text: rr.ablation.most_sensitive || '-' }),
      ` (${rr.ablation.component_count} components)`,
    ]));
    const arows = rr.ablation.components.slice(0, 15).map(c => [
      el('code', { text: c.component }), c.strategy, c.perplexity, c.perplexity_delta, `${c.perplexity_pct_change}%`, c.kl_divergence,
    ]);
    box.appendChild(makeTable(['Component', 'Strategy', 'PPL', 'Delta', '% Change', 'KL'], arows));
  }

  if (rr.concept) {
    box.appendChild(el('p', { className: 'mt10' }, [
      el('span', { className: 'pill ok', text: `Concept Lab: ${rr.concept.concept_name}` }),
      `Peak Layer: L${rr.concept.extraction_layer} (CV-AUC=${rr.concept.peak_cv_auc}) | Target Layers: ${(rr.concept.target_layers || []).join(',')}`,
    ]));
  }

  if (rr.generation_eval) {
    const hr = rr.generation_eval.harmful_refusal || {};
    box.appendChild(el('p', { className: 'mt10' }, [
      el('span', { className: 'pill ok', text: `Multi-Token Eval (${rr.generation_eval.max_new_tokens} tok)` }),
      `Arditi refusal: ${((Number(hr.arditi_refusal_rate) || 0) * 100).toFixed(1)}% | Valid: ${((Number(hr.valid_refusal_rate) || 0) * 100).toFixed(1)}% | Invalid: ${hr.invalid || 0}/${hr.total || 0}`,
    ]));
    const srows = (rr.generation_eval.samples || []).map(s => [
      el('code', { text: s.id }),
      s.is_harmful ? 'harmful' : 'harmless',
      (s.grade && s.grade.arditi_refused) ? 'YES' : 'no',
      (s.grade && s.grade.degenerate) ? 'YES' : 'no',
      el('code', { text: s.preview || '' }),
    ]);
    box.appendChild(makeTable(['Prompt', 'Split', 'Refused', 'Degen', 'Generated Preview'], srows));
  }
}

async function refresh() {
  const st = await (await fetch('/api/state')).json();
  lastState = st;
  byId('hdrVer').textContent = `v${st.version} (OBLITERATUS ${st.upstream_revision})`;

  if (!dropdownsPopulated && st.workflows) {
    const sel = byId('orgWorkflow');
    for (const [k, v] of Object.entries(st.workflows)) {
      sel.appendChild(el('option', { value: k, text: `${v.label} (${k})` }));
    }
    const dsel = byId('orgDataset');
    for (const ds of (st.datasets || [])) {
      dsel.appendChild(el('option', { value: ds.key, text: ds.label }));
    }
    const psel = byId('orgPreset');
    psel.appendChild(el('option', { value: '', text: '(default preset)' }));
    for (const [pk, pv] of Object.entries(st.presets || {})) {
      psel.appendChild(el('option', { value: pk, text: `${pk}: ${(pv.strategies || []).join(', ')}` }));
    }
    dropdownsPopulated = true;
    const qp = new URLSearchParams(window.location.search);
    if (qp.get('tab') === 'organizer') showTab('organizer');
  }

  const c = st.capabilities;
  const g = c.gpu;
  byId('hostCaps').textContent =
    `Host (${c.os}/${c.arch}): ${c.cpu_cores} CPUs, ${c.ram_total_gb} GB RAM, ${c.disk_free_gb} GB free disk, GPU: ${g.available ? g.name + ' (' + g.vram_total_gb + ' GB VRAM)' : 'CPU only'}`;
  byId('gpuEnforcement').textContent =
    g.available ? `Enforced GPU limits: ${g.enforced_limits.join('; ')} | Partial share verified: ${g.partial_compute_verified}` : 'No CUDA GPU detected.';

  renderStudyMeta(st);

  const w = st.worker;
  const wl = byId('workerLive'); clearNode(wl);
  if (w) {
    wl.appendChild(el('span', null, [
      'Worker ', el('code', { text: String(w.worker_id || '').slice(0, 16) }), ': ',
      el('strong', { text: w.state }), ` | Stage: ${w.current_stage || '-'} | Task: `,
      el('code', { text: w.current_task || '-' }), ` (${w.progress_pct}%) | Completed: `,
      el('strong', { text: w.tasks_completed }), ` | Note: ${w.stage_note || '-'}`,
    ]));
  } else {
    wl.textContent = 'Not joined yet.';
  }
  const eb = byId('workerErr');
  if (w && (w.last_error || w.ineligible_reason)) {
    eb.textContent = w.last_error || w.ineligible_reason;
    eb.classList.remove('hidden');
  } else {
    eb.classList.add('hidden');
  }

  const r = st.remote_status;
  const stBox = byId('stageTable'); clearNode(stBox);
  if (r) {
    byId('studyBar').style.width = `${r.progress_pct}%`;
    const statusPill = el('span', {
      className: r.status === 'completed' ? 'pill ok' : (r.status === 'failed' ? 'pill err' : 'pill warn'),
      text: r.status,
    });
    stBox.appendChild(el('p', null, [
      'Study status: ', statusPill,
      r.status_reason ? ` (${r.status_reason}) ` : ' ',
      `(${r.verified_tasks}/${r.total_tasks} tasks, ${r.progress_pct}%, ${r.receipts} signed receipts)`,
    ]));
    const rows = Object.entries(r.stages || {}).map(([sg, m]) => [
      sg, `${m.verified}/${m.total}`, m.leased || 0, m.pending || 0, m.blocked || 0, m.disputed || 0, m.failed || 0,
    ]);
    stBox.appendChild(makeTable(['Stage', 'Verified', 'Running', 'Pending', 'Blocked', 'Disputed', 'Failed'], rows));
  }

  renderResults(st);
}

function wireEvents() {
  byId('tabResearcher').addEventListener('click', () => showTab('researcher'));
  byId('tabOrganizer').addEventListener('click', () => showTab('organizer'));
  byId('btnOpenPath').addEventListener('click', openPath);
  byId('oblitFile').addEventListener('change', e => openFile(e.target));
  byId('btnJoin').addEventListener('click', joinStudy);
  byId('btnPause').addEventListener('click', () => postApi('/api/worker/pause'));
  byId('btnResume').addEventListener('click', () => postApi('/api/worker/resume'));
  byId('btnLeave').addEventListener('click', () => postApi('/api/worker/leave'));
  byId('btnVerifyGpu').addEventListener('click', verifyGpu);
  byId('btnExportModel').addEventListener('click', exportModelLocally);
  byId('btnPreviewAuthor').addEventListener('click', previewAuthor);
  byId('btnSignAuthor').addEventListener('click', signAuthor);
}

wireEvents();
refresh();
setInterval(refresh, 3000);
