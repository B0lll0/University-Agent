/* Main client controller for the Offline Edge AI Campus Assistant & Dataset Portal.
   Runs seamlessly on both `/` (full landing + Avatar + Dataset Studio) and `/kiosk` (standalone touch kiosk). */

(() => {
  const MAX_FILE_BYTES = 20 * 1024 * 1024;
  const isStandaloneKiosk = document.body.getAttribute('data-kiosk-standalone') === 'true';
  const isJarvisKiosk = document.body.getAttribute('data-jarvis-kiosk') === 'true';

  const state = {
    lang: localStorage.getItem('campus_lang') || 'en',
    theme: isJarvisKiosk
      ? (localStorage.getItem('jarvis_theme') || 'light')
      : (localStorage.getItem('campus_theme') || 'dark'),
    queuedFiles: [],
    sources: [],
    chunks: [],
    qaPairs: [],
    activeTab: 'chunks',
    editingId: null,
    lastAnswer: '',
    pendingTarget: '',
    muted: isJarvisKiosk ? false : localStorage.getItem('campus_muted') === 'true',
    avatarState: 'idle',
    listening: false,
    usingServerMic: false,
    activeMicLang: '',
    pttKeyDownAt: 0,
    pttActive: false,
    pttKeyCode: '',
    recognition: null,
    mediaRecorder: null,
    mediaStream: null,
    recChunks: [],
    recTimer: null,
    recSilenceRaf: null,
    recAudioCtx: null,
    activeAudio: null,
    activeAudioUrl: null,
    audioCtx: null,
    lipSyncRaf: null,
    askSeq: 0,
    askAbortController: null,
    activeStreamingRow: null,
    speechSeq: 0,
    ttsAbortController: null,
  };

  const els = {
    html: document.documentElement,
    langToggle: document.getElementById('lang-toggle'),
    langToggleLabel: document.getElementById('lang-toggle-label'),
    themeToggle: document.getElementById('theme-toggle'),
    themeToggleLabel: document.getElementById('theme-toggle-label'),
    themeSun: document.getElementById('theme-icon-sun'),
    themeMoon: document.getElementById('theme-icon-moon'),
    menuToggle: document.getElementById('mobile-menu-toggle'),
    mobileDrawer: document.getElementById('mobile-drawer'),
    taglineReveal: document.getElementById('tagline-reveal'),
    faqContainer: document.getElementById('faq-container'),

    /* Avatar & Multimodal Voice controls */
    avatarStage: document.getElementById('avatar-stage'),
    avatarStateLabel: document.getElementById('avatar-state-label'),
    avatarLiveTranscript: document.getElementById('avatar-live-transcript'),
    avatarMicBtn: document.getElementById('avatar-mic-btn'),
    avatarMicLabel: document.getElementById('avatar-mic-label'),
    avatarMicArBtn: document.getElementById('avatar-mic-ar-btn'),
    avatarMicArLabel: document.getElementById('avatar-mic-ar-label'),
    entryGate: document.getElementById('entry-gate'),
    sttLang: document.getElementById('stt-lang'),
    ttsEngine: document.getElementById('tts-engine'),
    ttsRate: document.getElementById('tts-rate'),
    ttsAutoSpeak: document.getElementById('tts-auto-speak'),
    avatarSpeakBtn: document.getElementById('avatar-speak-btn'),
    avatarStopBtn: document.getElementById('avatar-stop-btn'),
    avatarMuteBtn: document.getElementById('avatar-mute-btn'),
    avatarMuteLabel: document.getElementById('avatar-mute-label'),
    muteIconOn: document.getElementById('mute-icon-on'),
    muteIconOff: document.getElementById('mute-icon-off'),
    avatarClearBtn: document.getElementById('avatar-clear-btn'),
    chatMiniAvatar: document.getElementById('chat-mini-avatar'),
    avatarLatencyBadge: document.getElementById('avatar-latency-badge'),
    avatarChatFeed: document.getElementById('avatar-chat-feed'),
    avatarChatForm: document.getElementById('avatar-chat-form'),
    avatarChatInput: document.getElementById('avatar-chat-input'),
    quickPrompts: document.getElementById('quick-prompts'),

    /* Health & Workspace elements (present on /) */
    healthFlaskDot: document.getElementById('health-flask-dot'),
    healthOllamaDot: document.getElementById('health-ollama-dot'),
    healthOllamaLabel: document.getElementById('health-ollama-label'),
    healthChromaLabel: document.getElementById('health-chroma-label'),

    statSources: document.getElementById('stat-sources'),
    statChunks: document.getElementById('stat-chunks'),
    statQa: document.getElementById('stat-qa'),
    statTokens: document.getElementById('stat-tokens'),

    statusBanner: document.getElementById('status-banner'),
    statusBannerText: document.getElementById('status-banner-text'),
    statusBannerClose: document.getElementById('status-banner-close'),

    uploadForm: document.getElementById('upload-form'),
    dropzone: document.getElementById('dropzone'),
    fileInput: document.getElementById('file-input'),
    fileQueue: document.getElementById('file-queue'),
    courseName: document.getElementById('course-name'),
    department: document.getElementById('department'),
    chunkSize: document.getElementById('chunk-size'),
    chunkOverlap: document.getElementById('chunk-overlap'),
    useOllama: document.getElementById('use-ollama'),
    ollamaModelWrap: document.getElementById('ollama-model-wrap'),
    ollamaModel: document.getElementById('ollama-model'),
    btnProcess: document.getElementById('btn-process'),
    btnLoadSample: document.getElementById('btn-load-sample'),
    btnClearAll: document.getElementById('btn-clear-all'),
    sourcesContainer: document.getElementById('sources-container'),
    sourcesList: document.getElementById('sources-list'),

    tabChunks: document.getElementById('tab-chunks'),
    tabQa: document.getElementById('tab-qa'),
    tabKiosk: document.getElementById('tab-kiosk'),
    panelChunks: document.getElementById('panel-chunks'),
    panelQa: document.getElementById('panel-qa'),
    panelKiosk: document.getElementById('panel-kiosk'),
    inspectorFilters: document.getElementById('inspector-filters'),
    searchInput: document.getElementById('search-input'),
    langFilter: document.getElementById('lang-filter'),

    workspaceSkeleton: document.getElementById('workspace-skeleton'),
    workspaceEmpty: document.getElementById('workspace-empty'),
    chunksList: document.getElementById('chunks-list'),
    qaList: document.getElementById('qa-list'),
    manualQaForm: document.getElementById('manual-qa-form'),
    manualQ: document.getElementById('manual-q'),
    manualA: document.getElementById('manual-a'),

    kioskForm: document.getElementById('kiosk-form'),
    kioskInput: document.getElementById('kiosk-input'),
    btnVoiceIn: document.getElementById('btn-voice-in'),
    btnVoiceOut: document.getElementById('btn-voice-out'),
    kioskLatency: document.getElementById('kiosk-latency'),
    kioskAnswerText: document.getElementById('kiosk-answer-text'),
    kioskSources: document.getElementById('kiosk-sources'),

    exportBtns: document.querySelectorAll('.export-btn'),
    btnChromaSync: document.getElementById('btn-chroma-sync'),
  };

  function dict() {
    return window.CAMPUS_I18N[state.lang] || window.CAMPUS_I18N.en;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  /* ---------- Theme Management (Dark / Light) ---------- */
  function applyTheme(theme) {
    state.theme = theme === 'light' ? 'light' : 'dark';
    els.html.setAttribute('data-theme', state.theme);
    localStorage.setItem(isJarvisKiosk ? 'jarvis_theme' : 'campus_theme', state.theme);
    const t = dict();
    if (els.themeSun && els.themeMoon && els.themeToggleLabel) {
      if (state.theme === 'dark') {
        els.themeSun.classList.remove('is-hidden');
        els.themeMoon.classList.add('is-hidden');
        els.themeToggleLabel.textContent = t.themeLight;
      } else {
        els.themeSun.classList.add('is-hidden');
        els.themeMoon.classList.remove('is-hidden');
        els.themeToggleLabel.textContent = t.themeDark;
      }
    }
  }

  /* ---------- Language & RTL Management (EN / AR) ---------- */
  function applyLanguage(lang) {
    state.lang = lang === 'ar' ? 'ar' : 'en';
    els.html.setAttribute('lang', state.lang);
    els.html.setAttribute('dir', state.lang === 'ar' ? 'rtl' : 'ltr');
    localStorage.setItem('campus_lang', state.lang);

    const t = dict();
    document.querySelectorAll('[data-i18n]').forEach((node) => {
      const key = node.getAttribute('data-i18n');
      if (t[key]) node.textContent = t[key];
    });
    document.querySelectorAll('[data-i18n-html]').forEach((node) => {
      const key = node.getAttribute('data-i18n-html');
      if (t[key]) node.innerHTML = t[key];
    });

    if (els.langToggleLabel) els.langToggleLabel.textContent = t.langSwitchLabel;
    document.querySelectorAll('.quick-prompt-btn[data-prompt-ar]').forEach((btn) => {
      const nextPrompt = state.lang === 'ar' ? btn.getAttribute('data-prompt-ar') : btn.getAttribute('data-prompt-en');
      const nextLabel = state.lang === 'ar' ? btn.getAttribute('data-label-ar') : btn.getAttribute('data-label-en');
      if (nextPrompt) btn.setAttribute('data-prompt', nextPrompt);
      if (nextLabel) btn.textContent = nextLabel;
    });
    if (els.avatarChatInput) els.avatarChatInput.placeholder = t.placeholderAvatarChat;
    if (els.searchInput) els.searchInput.placeholder = t.placeholderSearch;
    if (els.courseName) els.courseName.placeholder = t.placeholderCourse;
    if (els.manualQ) els.manualQ.placeholder = t.placeholderManualQ;
    if (els.manualA) els.manualA.placeholder = t.placeholderManualA;
    if (els.kioskInput) els.kioskInput.placeholder = t.placeholderKiosk;

    applyTheme(state.theme);
    applyMuteState(state.muted);
    setAvatarState(state.avatarState);
    if (els.taglineReveal) renderTaglineWords();
    if (els.faqContainer) renderFaqList();
    if (!isStandaloneKiosk) {
      renderFileQueue();
      renderDatasetViews();
    }
  }

  /* ---------- Avatar Visual State & Mute Management ---------- */
  function applyMuteState(isMuted) {
    state.muted = Boolean(isMuted);
    localStorage.setItem('campus_muted', state.muted ? 'true' : 'false');
    if (state.muted) stopSpeaking();
    const t = dict();
    if (els.avatarMuteBtn) {
      els.avatarMuteBtn.setAttribute('aria-pressed', state.muted ? 'true' : 'false');
      els.avatarMuteBtn.classList.toggle('btn-muted-active', state.muted);
    }
    if (els.avatarMuteLabel) {
      els.avatarMuteLabel.textContent = state.muted ? t.btnUnmute : t.btnMute;
    }
    if (els.muteIconOn && els.muteIconOff) {
      els.muteIconOn.classList.toggle('is-hidden', state.muted);
      els.muteIconOff.classList.toggle('is-hidden', !state.muted);
    }
    if (els.ttsAutoSpeak) {
      els.ttsAutoSpeak.checked = !state.muted;
    }
  }

  function clearChatFeed() {
    stopSpeaking();
    state.pendingTarget = '';
    state.lastAnswer = '';
    if (els.avatarSpeakBtn) els.avatarSpeakBtn.disabled = true;
    if (els.avatarLatencyBadge) els.avatarLatencyBadge.textContent = '0 ms · local';
    if (els.avatarLiveTranscript) els.avatarLiveTranscript.textContent = dict().avatarMicHint;
    if (!els.avatarChatFeed) return;
    const t = dict();
    els.avatarChatFeed.innerHTML = '';
    appendChatBubble('avatar', t.avatarWelcomeMsg);
  }

  function setAvatarState(nextState) {
    state.avatarState = nextState;
    if (els.avatarStage) els.avatarStage.setAttribute('data-avatar-state', nextState);
    if (els.chatMiniAvatar) els.chatMiniAvatar.setAttribute('data-avatar-state', nextState);
    const t = dict();
    const labelMap = {
      idle: t.avatarStateIdle,
      listening: t.avatarStateListening,
      thinking: t.avatarStateThinking,
      speaking: t.avatarStateSpeaking,
    };
    if (els.avatarStateLabel) {
      els.avatarStateLabel.textContent = labelMap[nextState] || t.avatarStateIdle;
    }
    if (els.avatarStopBtn) {
      els.avatarStopBtn.disabled = nextState !== 'speaking';
    }
  }

  /* ---------- Dual-Layer Text-to-Speech (Piper Neural WAV + Real Lip-Sync) ---------- */
  function unlockAudioContext() {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      if (!state.audioCtx) state.audioCtx = new AC();
      if (state.audioCtx.state === 'suspended') {
        state.audioCtx.resume().catch(() => {});
      }
      return state.audioCtx;
    } catch (_err) {
      return null;
    }
  }

  function stopLipSync() {
    if (state.lipSyncRaf) {
      cancelAnimationFrame(state.lipSyncRaf);
      state.lipSyncRaf = null;
    }
    const mouthEl = document.getElementById('jarvis-mouth-open');
    if (mouthEl) {
      mouthEl.setAttribute('ry', '3.5');
    }
  }

  function startLipSyncFromAudio(audioEl, mySeq) {
    stopLipSync();
    const mouthEl = document.getElementById('jarvis-mouth-open');
    if (!mouthEl) return;

    const runFallbackMouth = () => {
      let phase = 0;
      const tickFallback = () => {
        if (mySeq !== state.speechSeq || !state.activeAudio || state.activeAudio.paused || state.activeAudio.ended) {
          stopLipSync();
          return;
        }
        phase += 0.28;
        const ry = 4.2 + Math.abs(Math.sin(phase)) * 6.5;
        mouthEl.setAttribute('ry', ry.toFixed(1));
        state.lipSyncRaf = requestAnimationFrame(tickFallback);
      };
      state.lipSyncRaf = requestAnimationFrame(tickFallback);
    };

    const ctx = unlockAudioContext();
    // Only route through Web Audio AnalyserNode if AudioContext is actively running;
    // otherwise keep direct HTMLAudio output so browser autoplay suspension can NEVER mute speech!
    if (!ctx || ctx.state !== 'running') {
      runFallbackMouth();
      return;
    }
    try {
      const src = ctx.createMediaElementSource(audioEl);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      analyser.connect(ctx.destination);
      const data = new Uint8Array(analyser.frequencyBinCount);
      const tick = () => {
        if (mySeq !== state.speechSeq || !state.activeAudio || state.activeAudio.paused || state.activeAudio.ended) {
          stopLipSync();
          return;
        }
        analyser.getByteTimeDomainData(data);
        let sum = 0;
        for (let i = 0; i < data.length; i += 1) {
          const v = (data[i] - 128) / 128;
          sum += v * v;
        }
        const rms = Math.sqrt(sum / data.length);
        const ry = Math.min(12.5, Math.max(3.2, 3.2 + rms * 34));
        mouthEl.setAttribute('ry', ry.toFixed(1));
        state.lipSyncRaf = requestAnimationFrame(tick);
      };
      state.lipSyncRaf = requestAnimationFrame(tick);
    } catch (_err) {
      runFallbackMouth();
    }
  }

  function stopSpeaking() {
    state.speechSeq += 1;
    if (state.ttsAbortController) {
      try { state.ttsAbortController.abort(); } catch (_e) {}
      state.ttsAbortController = null;
    }
    stopLipSync();
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    if (state.activeAudio) {
      try {
        state.activeAudio.onended = null;
        state.activeAudio.onerror = null;
        state.activeAudio.pause();
        state.activeAudio.src = '';
      } catch (_e) {}
      state.activeAudio = null;
    }
    if (state.activeAudioUrl) {
      try { URL.revokeObjectURL(state.activeAudioUrl); } catch (_e) {}
      state.activeAudioUrl = null;
    }
    if (state.avatarState === 'speaking') {
      setAvatarState('idle');
    }
  }

  function pickBrowserVoice(isArabic) {
    if (!('speechSynthesis' in window)) return null;
    const voices = window.speechSynthesis.getVoices() || [];
    if (!voices.length) return null;
    const prefix = isArabic ? 'ar' : 'en';
    const preferred = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(isArabic ? 'ar-eg' : 'en-us'));
    return preferred || voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(prefix)) || null;
  }

  async function playServerTtsWav(text, isArabic, rate, mySeq) {
    if (mySeq !== state.speechSeq) return true;
    const controller = new AbortController();
    state.ttsAbortController = controller;
    setAvatarState('speaking');
    try {
      const res = await fetch('/api/tts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, lang: isArabic ? 'ar' : 'en', rate }),
        signal: controller.signal,
      });
      if (mySeq !== state.speechSeq) return true;
      if (!res.ok) {
        if (mySeq === state.speechSeq) setAvatarState('idle');
        return false;
      }
      const blob = await res.blob();
      if (mySeq !== state.speechSeq) return true;

      // Ensure any stray audio is fully stopped before playing the new WAV
      if (state.activeAudio) {
        try {
          state.activeAudio.onended = null;
          state.activeAudio.onerror = null;
          state.activeAudio.pause();
          state.activeAudio.src = '';
        } catch (_e) {}
        state.activeAudio = null;
      }
      if (state.activeAudioUrl) {
        try { URL.revokeObjectURL(state.activeAudioUrl); } catch (_e) {}
        state.activeAudioUrl = null;
      }

      // Resume AudioContext if suspended so Web Audio lip-sync never silences output
      const ctx = unlockAudioContext();
      if (ctx && ctx.state === 'suspended') {
        try { await ctx.resume(); } catch (_e) {}
      }
      if (mySeq !== state.speechSeq) return true;

      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audio.crossOrigin = 'anonymous';
      state.activeAudio = audio;
      state.activeAudioUrl = url;
      const cleanup = () => {
        if (state.activeAudio === audio) {
          stopLipSync();
          state.activeAudio = null;
        }
        if (state.activeAudioUrl === url) {
          state.activeAudioUrl = null;
        }
        try { URL.revokeObjectURL(url); } catch (_e) {}
        if (mySeq === state.speechSeq) {
          setAvatarState('idle');
        }
      };
      audio.onended = cleanup;
      audio.onerror = cleanup;
      startLipSyncFromAudio(audio, mySeq);
      await audio.play();
      return true;
    } catch (err) {
      if (err && err.name === 'AbortError') return true;
      if (mySeq === state.speechSeq) {
        stopLipSync();
        setAvatarState('idle');
      }
      return false;
    } finally {
      if (state.ttsAbortController === controller) {
        state.ttsAbortController = null;
      }
    }
  }

  async function speakText(text, force = false) {
    if (!text) return;
    if (state.muted && !force) return;
    stopSpeaking();
    const mySeq = state.speechSeq;
    unlockAudioContext();
    const arChars = (text.match(/[\u0600-\u06FF]/g) || []).length;
    const enChars = (text.match(/[A-Za-z]/g) || []).length;
    const isArabic = (arChars >= 3 && arChars > enChars) || (arChars >= 20 && arChars >= enChars * 0.35);
    const rate = els.ttsRate ? Number(els.ttsRate.value) || 1.0 : 1.0;
    // Always prefer local Piper neural TTS (/api/tts) for both Arabic (ar_JO-kareem) and English (en_US-lessac)
    const engine = els.ttsEngine ? els.ttsEngine.value : 'server';

    if (engine === 'server' || isArabic) {
      const ok = await playServerTtsWav(text, isArabic, rate, mySeq);
      if (ok || mySeq !== state.speechSeq) return;
    }

    if (mySeq !== state.speechSeq) return;
    if ('speechSynthesis' in window) {
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = isArabic ? 'ar-EG' : 'en-US';
      utter.rate = rate;
      const chosen = pickBrowserVoice(isArabic);
      if (chosen) utter.voice = chosen;

      utter.onstart = () => { if (mySeq === state.speechSeq) setAvatarState('speaking'); };
      utter.onend = () => { if (mySeq === state.speechSeq) setAvatarState('idle'); };
      utter.onerror = () => { if (mySeq === state.speechSeq) setAvatarState('idle'); };
      setAvatarState('speaking');
      window.speechSynthesis.speak(utter);
    }
  }

  /* ---------- Avatar Conversation & Local RAG Query ---------- */
  function appendChatBubble(role, text, matches = [], gateOptions = [], ragTrace = null, suggestedQuestions = []) {
    if (!els.avatarChatFeed) return;
    const t = dict();
    const sender = role === 'student' ? t.studentSenderName : t.avatarSenderName;
    const gateButtonsHtml = gateOptions.length
      ? `<div class="action-row gate-choice-row" style="margin-top: var(--space-50);">${gateOptions
          .map(
            (opt) =>
              `<button type="button" class="btn btn-primary button-sm gate-choice-btn" data-gate="${escapeHtml(opt.gate)}" data-target="${escapeHtml(opt.target)}" data-query="${escapeHtml(opt.query)}">${escapeHtml(opt.label)}</button>`
          )
          .join('')}</div>`
      : '';

    let followupsHtml = '';
    if (role === 'avatar' && suggestedQuestions && suggestedQuestions.length) {
      const hasArFollowup = /[\u0600-\u06FF]/.test(suggestedQuestions[0]);
      const followLabel = hasArFollowup ? 'أسئلة مقترحة تالية:' : 'Suggested next questions:';
      followupsHtml = `
        <div class="followup-wrap">
          <span class="caption-4 text-muted">${escapeHtml(followLabel)}</span>
          <div class="followup-list">
            ${suggestedQuestions
              .map(
                (q, idx) =>
                  `<button type="button" class="followup-btn caption-2" data-followup-query="${escapeHtml(q)}">${idx + 1}. ${escapeHtml(q)}</button>`
              )
              .join('')}
          </div>
        </div>
      `;
    }

    const sourcesHtml = matches.length
      ? `<div class="chat-sources">${matches
          .map(
            (m) =>
              `<span class="badge caption-5 font-mono">${escapeHtml(m.source_file)} · ${Math.round((m.confidence || 0) * 100)}%</span>`
          )
          .join('')}</div>`
      : '';

    let traceHtml = '';
    if (ragTrace && role === 'avatar') {
      const traceSummary = state.lang === 'ar'
        ? `تفاصيل RAG (${ragTrace.vector_db} · ${ragTrace.indexed_vectors} متجه)`
        : `RAG trace (${ragTrace.vector_db} · ${ragTrace.indexed_vectors} vectors)`;
      const chunkRows = (ragTrace.retrieved_chunks || [])
        .map(
          (c) =>
            `<div class="caption-5 text-secondary" style="margin-top: var(--space-50);"><span class="font-mono text-primary">${Math.round((c.similarity || 0) * 100)}%</span> · <strong>${escapeHtml(c.source_file)}</strong> — ${escapeHtml(c.excerpt)}</div>`
        )
        .join('');
      traceHtml = `
        <details style="margin-top: var(--space-50);">
          <summary class="caption-5 font-mono text-muted" style="cursor: pointer;">${escapeHtml(traceSummary)}</summary>
          <div style="margin-top: var(--space-50); padding: var(--space-75); border-radius: var(--radius-md); background-color: var(--bg-nested); border: 1px solid var(--border-subtle);">
            <div class="caption-5 font-mono text-muted">${escapeHtml(ragTrace.embedding_model)} → ${escapeHtml(ragTrace.generator)}</div>
            ${chunkRows}
          </div>
        </details>
      `;
    }

    const row = document.createElement('div');
    row.className = `chat-bubble-row ${role === 'student' ? 'is-student' : ''}`;
    const avatarIconHtml =
      role === 'avatar'
        ? isJarvisKiosk
          ? `<span class="chat-bubble-avatar jarvis-mini-icon" aria-hidden="true">
              <svg width="20" height="20" viewBox="40 20 160 210" fill="none">
                <rect x="48" y="74" width="144" height="122" rx="54" fill="#F4F1EA" stroke="#C9D6E2" stroke-width="6"/>
                <rect x="66" y="96" width="108" height="78" rx="36" fill="#042B49"/>
                <ellipse cx="98" cy="128" rx="11" ry="14" fill="#8ACB7C"/>
                <ellipse cx="142" cy="128" rx="11" ry="14" fill="#8ACB7C"/>
                <path d="M108 154C114 160 126 160 132 154" stroke="#FFB606" stroke-width="7" stroke-linecap="round"/>
                <path d="M120 36L182 58L120 80L58 58Z" fill="#021B2E"/>
              </svg>
            </span>`
          : `<span class="chat-bubble-avatar" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 220 220" fill="none">
                <rect x="34" y="44" width="152" height="132" rx="40" fill="var(--bg-elevated)" stroke="currentColor" stroke-width="12"/>
                <circle cx="86" cy="100" r="13" fill="currentColor"/>
                <circle cx="134" cy="100" r="13" fill="currentColor"/>
                <path d="M86 136C96 146 124 146 134 136" stroke="currentColor" stroke-width="12" stroke-linecap="round"/>
              </svg>
            </span>`
        : '';

    row.innerHTML = `
      ${avatarIconHtml}
      <div class="chat-bubble ${role === 'student' ? 'is-student' : 'is-avatar'}">
        <span class="caption-3 text-muted">${escapeHtml(sender)}</span>
        <p class="body-5" style="white-space: pre-wrap;">${escapeHtml(text)}</p>
        ${gateButtonsHtml}
        ${followupsHtml}
        ${sourcesHtml}
        ${traceHtml}
      </div>
    `;
    els.avatarChatFeed.appendChild(row);
    els.avatarChatFeed.scrollTop = els.avatarChatFeed.scrollHeight;
    return row;
  }

  async function askAvatar(question, explicitGate = '', explicitTarget = '') {
    const cleanQ = (question || '').trim();
    if (!cleanQ) return;

    // Cancel any previous in-flight question stream and speech immediately so spam clicks NEVER overlap!
    state.askSeq += 1;
    const myAskSeq = state.askSeq;
    if (state.askAbortController) {
      try { state.askAbortController.abort(); } catch (_e) {}
      state.askAbortController = null;
    }
    if (state.activeStreamingRow && state.activeStreamingRow.parentNode) {
      state.activeStreamingRow.parentNode.removeChild(state.activeStreamingRow);
      state.activeStreamingRow = null;
    }

    unlockAudioContext();
    stopSpeaking();
    appendChatBubble('student', cleanQ);
    setAvatarState('thinking');
    if (els.avatarLiveTranscript) {
      els.avatarLiveTranscript.textContent = cleanQ;
    }

    const askController = new AbortController();
    state.askAbortController = askController;
    const targetToSend = explicitTarget || state.pendingTarget || '';
    let streamingRow = null;
    let streamingTextEl = null;
    let streamedAccum = '';

    try {
      const edgeModel = document.body.getAttribute('data-edge-model') || 'qwen2.5:1.5b-instruct-q4_K_M';
      const selectedModel = els.ollamaModel ? els.ollamaModel.value : edgeModel;
      const useOllama = selectedModel !== 'rag_only';
      const res = await fetch('/api/ask-stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: askController.signal,
        body: JSON.stringify({
          question: cleanQ,
          use_ollama: useOllama,
          ollama_model: useOllama ? selectedModel : '',
          entry_gate: explicitGate || '',
          pending_target: targetToSend,
        }),
      });
      if (myAskSeq !== state.askSeq) return;
      if (!res.ok || !res.body) {
        setAvatarState('idle');
        appendChatBubble('avatar', 'Could not process this question.');
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let pendingBuf = '';
      let data = null;

      const handleLine = (rawLine) => {
        const line = rawLine.trim();
        if (!line) return;
        let evt = null;
        try { evt = JSON.parse(line); } catch (_e) { return; }
        if (evt.type === 'token' && evt.text) {
          streamedAccum += evt.text;
          if (!streamingRow) {
            streamingRow = appendChatBubble('avatar', streamedAccum);
            state.activeStreamingRow = streamingRow;
            streamingTextEl = streamingRow ? streamingRow.querySelector('p.body-5') : null;
            if (evt.ttft_ms && els.avatarLatencyBadge) {
              els.avatarLatencyBadge.textContent = `${(evt.ttft_ms / 1000).toFixed(2)} s · Qwen 2.5`;
            }
          } else if (streamingTextEl) {
            streamingTextEl.textContent = streamedAccum;
            if (els.avatarChatFeed) els.avatarChatFeed.scrollTop = els.avatarChatFeed.scrollHeight;
          }
        } else if (evt.type === 'done') {
          data = evt;
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (myAskSeq !== state.askSeq) {
          try { reader.cancel(); } catch (_e) {}
          return;
        }
        if (done) {
          pendingBuf += decoder.decode();
          if (pendingBuf.trim()) handleLine(pendingBuf);
          break;
        }
        pendingBuf += decoder.decode(value, { stream: true });
        const lines = pendingBuf.split('\n');
        pendingBuf = lines.pop() || '';
        for (const rawLine of lines) {
          handleLine(rawLine);
        }
      }

      if (streamingRow && streamingRow.parentNode) {
        streamingRow.parentNode.removeChild(streamingRow);
      }
      if (state.activeStreamingRow === streamingRow) {
        state.activeStreamingRow = null;
      }

      if (myAskSeq !== state.askSeq) return;

      if (!data) {
        setAvatarState('idle');
        appendChatBubble('avatar', 'Could not process this question.');
        return;
      }

      const answer = data.answer || '';
      state.lastAnswer = answer;
      state.pendingTarget = (data.needs_gate || (data.pending_target || '').startsWith('MSA_TOP_FAQ:'))
        ? (data.pending_target || '')
        : '';
      let followups = Array.isArray(data.suggested_questions) ? data.suggested_questions : [];
      const hasInteractiveOptions = Array.isArray(data.gate_options) && data.gate_options.length > 0;
      if (!followups.length && !data.needs_gate && !hasInteractiveOptions) {
        const isArAns = /[\u0600-\u06FF]/.test(answer || cleanQ);
        followups = isArAns
          ? [
              'كيف تُدفع المصروفات الدراسية ورسوم الاعتماد البريطاني في MSA؟',
              'ما هي المنح الدراسية والخصومات المتاحة في جامعة MSA؟',
              'ما هي كليات جامعة MSA؟',
            ]
          : [
              'How do tuition fees, British validation fees, and annual increases work at MSA University?',
              'What scholarships and tuition discounts does MSA University offer?',
              'What are the faculties MSA University has?',
            ];
      }
      appendChatBubble('avatar', answer, data.matches || [], data.gate_options || [], data.rag_trace || null, followups);

      const latencySec = (Number(data.latency_ms || 0) / 1000).toFixed(2);
      if (els.avatarLatencyBadge) {
        els.avatarLatencyBadge.textContent = isJarvisKiosk
          ? `${latencySec} s · Qwen 2.5`
          : `${data.latency_ms} ms · ${data.mode}`;
      }
      if (els.avatarSpeakBtn) {
        els.avatarSpeakBtn.disabled = !answer;
      }
      if (els.kioskAnswerText) {
        els.kioskAnswerText.textContent = answer;
      }
      if (els.kioskLatency) {
        els.kioskLatency.textContent = `${data.latency_ms} ms · ${data.mode}`;
      }
      if (els.btnVoiceOut) {
        els.btnVoiceOut.disabled = !answer;
      }

      const shouldAutoSpeak = !state.muted && (!els.ttsAutoSpeak || els.ttsAutoSpeak.checked);
      if (shouldAutoSpeak && answer && myAskSeq === state.askSeq) {
        await speakText(answer);
      } else if (myAskSeq === state.askSeq) {
        setAvatarState('idle');
      }
    } catch (err) {
      if (streamingRow && streamingRow.parentNode) {
        streamingRow.parentNode.removeChild(streamingRow);
      }
      if (state.activeStreamingRow === streamingRow) {
        state.activeStreamingRow = null;
      }
      if ((err && err.name === 'AbortError') || myAskSeq !== state.askSeq) {
        return;
      }
      setAvatarState('idle');
      appendChatBubble('avatar', 'Could not reach the local Flask server. Verify app.py is running.');
    } finally {
      if (state.askAbortController === askController) {
        state.askAbortController = null;
      }
    }
  }

  /* ---------- Jarvis Eye Tracking (follows cursor/finger like the presentation) ---------- */
  if (isJarvisKiosk) {
    document.addEventListener('pointermove', (evt) => {
      if (state.avatarState === 'thinking') return;
      const eyesEl = document.getElementById('jarvis-eyes-track');
      const stageEl = els.avatarStage;
      if (!eyesEl || !stageEl) return;
      const rect = stageEl.getBoundingClientRect();
      const cx = rect.left + rect.width / 2;
      const cy = rect.top + rect.height / 2;
      const dx = Math.max(-1, Math.min(1, (evt.clientX - cx) / 360));
      const dy = Math.max(-1, Math.min(1, (evt.clientY - cy) / 260));
      eyesEl.style.transform = `translate(${(dx * 5).toFixed(1)}px, ${(dy * 3.5).toFixed(1)}px)`;
    });
  }

  /* ---------- Voice-to-Text (100% Offline Browser Mic / Direct PC Mic -> Local Whisper /api/stt) ---------- */
  function resolveSpeechLang() {
    if (state.activeMicLang) return state.activeMicLang;
    const selected = els.sttLang ? els.sttLang.value : 'auto';
    if (selected && selected !== 'auto') return selected;
    return state.lang === 'ar' ? 'ar' : 'en';
  }

  function cleanupMicResources() {
    state.listening = false;
    state.usingServerMic = false;
    if (state.recTimer) {
      clearInterval(state.recTimer);
      state.recTimer = null;
    }
    if (state.recSilenceRaf) {
      cancelAnimationFrame(state.recSilenceRaf);
      state.recSilenceRaf = null;
    }
    if (state.recAudioCtx) {
      try { state.recAudioCtx.close(); } catch (_e) {}
      state.recAudioCtx = null;
    }
    if (state.mediaStream) {
      try {
        state.mediaStream.getTracks().forEach((tr) => tr.stop());
      } catch (_e) {}
      state.mediaStream = null;
    }
    state.mediaRecorder = null;
    if (els.avatarMicBtn) els.avatarMicBtn.classList.remove('is-active');
    if (els.avatarMicArBtn) els.avatarMicArBtn.classList.remove('is-active');
    if (els.avatarMicLabel) els.avatarMicLabel.textContent = dict().avatarMicStart;
    if (els.avatarMicArLabel) els.avatarMicArLabel.textContent = 'عربي';
  }

  function pickRecorderMimeType() {
    if (typeof MediaRecorder === 'undefined' || !MediaRecorder.isTypeSupported) return '';
    const candidates = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'];
    return candidates.find((m) => MediaRecorder.isTypeSupported(m)) || '';
  }

  async function sendRecordingToWhisper(blob, mimeType) {
    const isArUi = state.lang === 'ar';
    if (!blob || blob.size < 300) {
      if (els.avatarLiveTranscript) {
        els.avatarLiveTranscript.textContent = isArUi
          ? 'التسجيل قصير جداً — اضغط وتحدث بوضوح.'
          : 'Recording was too short — tap Speak and talk clearly.';
      }
      setAvatarState('idle');
      return;
    }

    setAvatarState('thinking');
    if (els.avatarLiveTranscript) {
      els.avatarLiveTranscript.textContent = isArUi
        ? 'جاري تحويل الصوت إلى نص محلياً (Whisper)...'
        : 'Transcribing offline with Whisper...';
    }

    try {
      const ext = mimeType.includes('ogg') ? 'ogg' : mimeType.includes('mp4') ? 'm4a' : 'webm';
      const fd = new FormData();
      fd.append('audio', blob, `jarvis_voice.${ext}`);
      fd.append('lang', resolveSpeechLang());

      const res = await fetch('/api/stt', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok || !data.ok || !data.text) {
        if (els.avatarLiveTranscript) {
          els.avatarLiveTranscript.textContent = data.error || (isArUi
            ? 'لم أتمكن من سماع صوت واضح، حاول مرة أخرى.'
            : 'Could not hear clear speech — please try again.');
        }
        setAvatarState('idle');
        return;
      }

      const transcript = data.text.trim();
      if (els.avatarLiveTranscript) {
        els.avatarLiveTranscript.textContent = transcript;
      }
      if (els.avatarChatInput) {
        els.avatarChatInput.value = '';
      }
      askAvatar(transcript);
    } catch (_err) {
      if (els.avatarLiveTranscript) {
        els.avatarLiveTranscript.textContent = isArUi
          ? 'تعذر الاتصال بمحرك تحويل الصوت المحلي.'
          : 'Could not reach the local offline Whisper endpoint.';
      }
      setAvatarState('idle');
    }
  }

  /* ---------- Siri Chime & Live Waveform Feedback ---------- */
  function playSiriChime(kind = 'start') {
    if (state.muted) return;
    try {
      const ctx = unlockAudioContext();
      if (!ctx) return;
      const playNotes = () => {
        const now = ctx.currentTime;
        const notes = kind === 'start' ? [523.25, 783.99] : [659.25, 440.0];
        notes.forEach((freq, idx) => {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          osc.type = 'sine';
          osc.frequency.setValueAtTime(freq, now + idx * 0.065);
          gain.gain.setValueAtTime(0.0001, now + idx * 0.065);
          gain.gain.exponentialRampToValueAtTime(0.065, now + idx * 0.065 + 0.015);
          gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.065 + 0.11);
          osc.connect(gain);
          gain.connect(ctx.destination);
          osc.start(now + idx * 0.065);
          osc.stop(now + idx * 0.065 + 0.12);
        });
      };
      if (ctx.state === 'suspended') {
        ctx.resume().then(playNotes).catch(() => {});
      } else {
        playNotes();
      }
    } catch (_e) {}
  }

  function updateMicWaveBars(level = 0) {
    const bars = document.querySelectorAll('.edge-waveform-compact .wave-bar');
    if (!bars.length) return;
    const clamped = Math.max(0, Math.min(1, Number(level) || 0));
    const weights = [0.45, 0.72, 0.95, 1.0, 0.92, 0.7, 0.45];
    bars.forEach((bar, i) => {
      if (clamped <= 0.01) {
        bar.style.transform = '';
      } else {
        const scaleY = 0.45 + clamped * 2.1 * (weights[i % weights.length] || 0.7);
        bar.style.transform = `scaleY(${scaleY.toFixed(2)})`;
      }
    });
  }

  async function stopServerMicAndTranscribe(timedOut = false) {
    const langToUse = resolveSpeechLang();
    const isArMic = langToUse.startsWith('ar');
    cleanupMicResources();
    state.activeMicLang = '';
    updateMicWaveBars(0);
    playSiriChime('stop');
    if (timedOut) {
      fetch('/api/stt/mic/stop', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ lang: langToUse }) }).catch(() => {});
      if (els.avatarLiveTranscript) {
        els.avatarLiveTranscript.textContent = isArMic
          ? 'لم أسمع صوتاً — اضغط L للعربية أو K للإنجليزية وحاول مجدداً.'
          : 'Didn’t hear anything — hold K (EN) or L (Arabic) to try again.';
      }
      setAvatarState('idle');
      return;
    }
    setAvatarState('thinking');
    if (els.avatarLiveTranscript) {
      els.avatarLiveTranscript.textContent = isArMic
        ? 'جاري تحويل كلامك العربي إلى نص...'
        : 'Understanding your question...';
    }
    try {
      const res = await fetch('/api/stt/mic/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ lang: langToUse }),
      });
      const data = await res.json();
      if (!res.ok || !data.ok || !data.text) {
        if (els.avatarLiveTranscript) {
          els.avatarLiveTranscript.textContent = data.error || (isArMic
            ? 'لم أتمكن من سماع صوت واضح، اضغط L وتحدث بالعربية مرة أخرى.'
            : 'Could not hear clear speech — hold K and try again.');
        }
        setAvatarState('idle');
        return;
      }
      const transcript = data.text.trim();
      if (els.avatarLiveTranscript) els.avatarLiveTranscript.textContent = transcript;
      if (els.avatarChatInput) els.avatarChatInput.value = '';
      askAvatar(transcript);
    } catch (_err) {
      if (els.avatarLiveTranscript) {
        els.avatarLiveTranscript.textContent = isArMic
          ? 'تعذر الاتصال بمحرك الميكروفون المحلي.'
          : 'Could not reach the local offline Whisper endpoint.';
      }
      setAvatarState('idle');
    }
  }

  async function startServerMicFallback() {
    const langToUse = resolveSpeechLang();
    const isArMic = langToUse.startsWith('ar');
    try {
      const res = await fetch('/api/stt/mic/start', { method: 'POST' });
      const data = await res.json();
      if (!res.ok || !data.ok) return false;
      state.listening = true;
      state.usingServerMic = true;
      setAvatarState('listening');
      playSiriChime('start');
      if (isArMic && els.avatarMicArBtn) {
        els.avatarMicArBtn.classList.add('is-active');
        if (els.avatarMicArLabel) els.avatarMicArLabel.textContent = 'إيقاف';
      } else {
        if (els.avatarMicBtn) els.avatarMicBtn.classList.add('is-active');
        if (els.avatarMicLabel) els.avatarMicLabel.textContent = dict().avatarMicStop;
      }

      let stopping = false;
      let inFlight = false;
      const pollServerMic = async () => {
        if (!state.listening || !state.usingServerMic || stopping || inFlight) return;
        inFlight = true;
        try {
          const stRes = await fetch('/api/stt/mic/status');
          const st = await stRes.json();
          const heard = Boolean(st && st.heard_speech);
          updateMicWaveBars(st ? st.level : 0);
          if (els.avatarLiveTranscript) {
            els.avatarLiveTranscript.textContent = isArMic
              ? (heard ? 'أسمعك بالعربية الآن... اترك L أو توقف عند الانتهاء' : 'أستمع للعربية الآن... تحدث وسأحولها لنص تلقائياً')
              : (heard ? 'Hearing you... release K or pause when finished' : 'Listening... Speak now (release K or pause)');
          }
          if (st && st.should_stop) {
            stopping = true;
            await stopServerMicAndTranscribe(Boolean(st.timed_out));
          }
        } catch (_e) {
        } finally {
          inFlight = false;
        }
      };
      pollServerMic();
      state.recTimer = setInterval(pollServerMic, 200);
      return true;
    } catch (_err) {
      return false;
    }
  }

  async function toggleAvatarMic(forcedLang = '') {
    // Handle DOM click Event accidentally passed as first argument
    const cleanForced = typeof forcedLang === 'string' ? forcedLang.trim().toLowerCase() : '';
    const isArUi = cleanForced ? cleanForced.startsWith('ar') : state.lang === 'ar';

    // Stop active local PC/kiosk mic capture if running
    if (state.listening && state.usingServerMic) {
      await stopServerMicAndTranscribe();
      return;
    }

    // If currently recording with MediaRecorder, stop immediately to transcribe
    if (state.listening && state.mediaRecorder && state.mediaRecorder.state === 'recording') {
      try { state.mediaRecorder.stop(); } catch (_e) { cleanupMicResources(); setAvatarState('idle'); }
      return;
    }
    if (state.listening && state.recognition) {
      try { state.recognition.stop(); } catch (_e) {}
      return;
    }

    state.activeMicLang = cleanForced;
    stopSpeaking();
    unlockAudioContext();

    // Primary path on localhost / Raspberry Pi Kiosk: use the direct local PC / USB microphone first!
    // Avoids silent virtual mics or hung getUserMedia permission dialogs in embedded browser tabs.
    const isLocalHost = window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost';
    if (isLocalHost) {
      const startedLocal = await startServerMicFallback();
      if (startedLocal) return;
    }

    // Primary path: 100% offline browser microphone recording -> local Whisper (/api/stt)
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia && typeof MediaRecorder !== 'undefined') {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        });
        const mimeType = pickRecorderMimeType();
        const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);

        state.mediaStream = stream;
        state.mediaRecorder = recorder;
        state.recChunks = [];
        state.listening = true;
        setAvatarState('listening');
        if (els.avatarMicBtn) els.avatarMicBtn.classList.add('is-active');
        if (els.avatarMicLabel) els.avatarMicLabel.textContent = dict().avatarMicStop;

        const startedAt = Date.now();
        const updateTimer = () => {
          const secs = Math.floor((Date.now() - startedAt) / 1000);
          if (els.avatarLiveTranscript) {
            els.avatarLiveTranscript.textContent = isArUi
              ? `جاري الاستماع (${secs} ث)... تحدث الآن ثم اضغط إيقاف`
              : `Listening (${secs}s)... Speak now, then click Stop`;
          }
          // Safety cap at 15 seconds per voice query
          if (secs >= 15 && state.mediaRecorder && state.mediaRecorder.state === 'recording') {
            try { state.mediaRecorder.stop(); } catch (_e) {}
          }
        };
        updateTimer();
        state.recTimer = setInterval(updateTimer, 500);

        // Auto-stop after 1.8s of silence once speech is detected
        try {
          const AC = window.AudioContext || window.webkitAudioContext;
          if (AC) {
            const recCtx = new AC();
            state.recAudioCtx = recCtx;
            const micSrc = recCtx.createMediaStreamSource(stream);
            const analyser = recCtx.createAnalyser();
            analyser.fftSize = 512;
            micSrc.connect(analyser);
            const buf = new Uint8Array(analyser.frequencyBinCount);
            let heardSpeech = false;
            let lastLoudTs = Date.now();
            const monitorSilence = () => {
              if (!state.listening || !state.mediaRecorder || state.mediaRecorder.state !== 'recording') return;
              analyser.getByteTimeDomainData(buf);
              let sum = 0;
              for (let i = 0; i < buf.length; i += 1) {
                const v = (buf[i] - 128) / 128;
                sum += v * v;
              }
              const rms = Math.sqrt(sum / buf.length);
              if (rms > 0.025) {
                heardSpeech = true;
                lastLoudTs = Date.now();
              } else if (heardSpeech && Date.now() - lastLoudTs > 1800) {
                try { state.mediaRecorder.stop(); } catch (_e) {}
                return;
              }
              state.recSilenceRaf = requestAnimationFrame(monitorSilence);
            };
            state.recSilenceRaf = requestAnimationFrame(monitorSilence);
          }
        } catch (_e) {
          // Manual stop still works even if silence monitor cannot attach
        }

        recorder.ondataavailable = (evt) => {
          if (evt.data && evt.data.size > 0) state.recChunks.push(evt.data);
        };
        recorder.onstop = () => {
          const finalType = recorder.mimeType || mimeType || 'audio/webm';
          const blob = new Blob(state.recChunks, { type: finalType });
          state.recChunks = [];
          cleanupMicResources();
          sendRecordingToWhisper(blob, finalType);
        };
        recorder.onerror = () => {
          cleanupMicResources();
          setAvatarState('idle');
          if (els.avatarLiveTranscript) {
            els.avatarLiveTranscript.textContent = isArUi
              ? 'حدث خطأ أثناء التسجيل من الميكروفون.'
              : 'Microphone recording error occurred.';
          }
        };

        recorder.start(250);
        return;
      } catch (err) {
        cleanupMicResources();
        // Seamless local PC/kiosk microphone fallback (works even in embedded browser tabs that block getUserMedia!)
        const serverMicStarted = await startServerMicFallback();
        if (serverMicStarted) return;

        setAvatarState('idle');
        const errName = (err && err.name) ? err.name : '';
        let msg = isArUi
          ? 'تم حظر الميكروفون — اسمح بصلاحية الميكروفون أو افتح http://127.0.0.1:5050/edge في Chrome أو Edge.'
          : 'Microphone access blocked — allow mic permission or open http://127.0.0.1:5050/edge in Chrome/Edge.';
        if (errName === 'NotFoundError' || errName === 'DevicesNotFoundError') {
          msg = isArUi
            ? 'لم يتم العثور على ميكروفون متصل بالجهاز.'
            : 'No microphone device found on this computer.';
        }
        if (els.avatarLiveTranscript) els.avatarLiveTranscript.textContent = msg;
        if (!isStandaloneKiosk) showBanner(msg, 'error');
        return;
      }
    }

    // If browser lacks MediaRecorder/getUserMedia entirely, try local PC/kiosk microphone directly
    const serverMicStarted = await startServerMicFallback();
    if (serverMicStarted) return;

    // Fallback: Browser Web Speech API (if MediaRecorder unavailable)
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      if (els.avatarLiveTranscript) els.avatarLiveTranscript.textContent = dict().errNoSpeech;
      if (!isStandaloneKiosk) showBanner(dict().errNoSpeech, 'error');
      return;
    }

    const rec = new SpeechRec();
    rec.lang = state.lang === 'ar' ? 'ar-EG' : 'en-US';
    rec.interimResults = true;
    rec.maxAlternatives = 1;
    state.recognition = rec;
    state.listening = true;
    setAvatarState('listening');
    if (els.avatarMicBtn) els.avatarMicBtn.classList.add('is-active');
    if (els.avatarMicLabel) els.avatarMicLabel.textContent = dict().avatarMicStop;

    let finalTranscript = '';
    rec.onresult = (evt) => {
      let interim = '';
      for (let i = evt.resultIndex; i < evt.results.length; i += 1) {
        const piece = evt.results[i][0].transcript;
        if (evt.results[i].isFinal) finalTranscript += piece;
        else interim += piece;
      }
      const preview = (finalTranscript || interim).trim();
      if (preview && els.avatarLiveTranscript) els.avatarLiveTranscript.textContent = preview;
      if (preview && els.avatarChatInput) els.avatarChatInput.value = preview;
    };
    rec.onerror = (evt) => {
      state.listening = false;
      if (els.avatarMicBtn) els.avatarMicBtn.classList.remove('is-active');
      if (els.avatarMicLabel) els.avatarMicLabel.textContent = dict().avatarMicStart;
      setAvatarState('idle');
      if (els.avatarLiveTranscript) {
        const code = (evt && evt.error) ? evt.error : 'mic error';
        els.avatarLiveTranscript.textContent = isArUi
          ? `تعذر التسجيل (${code}) — افتح الصفحة في Chrome أو Edge.`
          : `Voice recording failed (${code}) — open http://127.0.0.1:5050/edge in Chrome/Edge.`;
      }
    };
    rec.onend = () => {
      state.listening = false;
      if (els.avatarMicBtn) els.avatarMicBtn.classList.remove('is-active');
      if (els.avatarMicLabel) els.avatarMicLabel.textContent = dict().avatarMicStart;
      const query = (finalTranscript || (els.avatarChatInput ? els.avatarChatInput.value : '')).trim();
      if (query) {
        if (els.avatarChatInput) els.avatarChatInput.value = '';
        askAvatar(query);
      } else {
        setAvatarState('idle');
      }
    };
    rec.start();
  }

  /* ---------- B11. Word-by-Word Scroll Tagline Reveal ---------- */
  function renderTaglineWords() {
    if (!els.taglineReveal) return;
    const words = dict().taglineText.split(/\s+/);
    els.taglineReveal.innerHTML = words
      .map((w, idx) => `<span class="tagline-word" data-word-idx="${idx}">${escapeHtml(w)}</span>`)
      .join(' ');
    updateTaglineProgress();
  }

  let taglineRafPending = false;
  function updateTaglineProgress() {
    taglineRafPending = false;
    const section = document.getElementById('tagline');
    if (!section || !els.taglineReveal) return;
    const words = els.taglineReveal.querySelectorAll('.tagline-word');
    if (!words.length) return;

    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      words.forEach((w) => w.classList.add('is-lit'));
      return;
    }

    const rect = section.getBoundingClientRect();
    const vh = window.innerHeight || 800;
    const startY = vh * 0.88;
    const endY = vh * 0.24;
    const rawProgress = (startY - rect.top) / (startY - endY + rect.height * 0.45);
    const clamped = Math.max(0, Math.min(1, rawProgress));
    const litCount = Math.floor(clamped * (words.length + 1));

    words.forEach((word, index) => {
      word.classList.toggle('is-lit', index < litCount);
    });
  }

  function scheduleTaglineUpdate() {
    if (!taglineRafPending) {
      taglineRafPending = true;
      window.requestAnimationFrame(updateTaglineProgress);
    }
  }

  /* ---------- Render FAQs ---------- */
  function renderFaqList() {
    if (!els.faqContainer) return;
    const faqs = dict().faqs || [];
    els.faqContainer.innerHTML = faqs
      .map(
        (item, idx) => `
        <details class="faq-item"${idx === 0 ? ' open' : ''}>
          <summary class="title-2">
            <span>${escapeHtml(item.q)}</span>
            <svg class="faq-chevron" width="18" height="18" viewBox="0 0 256 256" fill="none" aria-hidden="true">
              <polyline points="208 96 128 176 48 96" stroke="currentColor" stroke-width="20" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </summary>
          <p class="body-3 faq-answer">${escapeHtml(item.a)}</p>
        </details>
      `
      )
      .join('');
  }

  /* ---------- B7. Mobile Drawer & Section Observers ---------- */
  function setMobileMenu(open) {
    if (!els.menuToggle || !els.mobileDrawer) return;
    els.menuToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    els.mobileDrawer.setAttribute('aria-hidden', open ? 'false' : 'true');
    els.mobileDrawer.classList.toggle('is-open', open);
    document.body.style.overflow = open ? 'hidden' : '';
  }

  function initObservers() {
    const revealEls = document.querySelectorAll('.reveal');
    if ('IntersectionObserver' in window) {
      const revealObserver = new IntersectionObserver(
        (entries, obs) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              entry.target.classList.add('is-visible');
              obs.unobserve(entry.target);
            }
          });
        },
        { threshold: 0.12 }
      );
      revealEls.forEach((el) => revealObserver.observe(el));

      const navLinks = document.querySelectorAll('[data-nav-target]');
      const sections = ['avatar', 'workspace', 'benefits', 'how-it-works', 'faq']
        .map((id) => document.getElementById(id))
        .filter(Boolean);

      const navObserver = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              navLinks.forEach((link) => {
                const match = link.getAttribute('data-nav-target') === entry.target.id;
                link.setAttribute('aria-current', match ? 'true' : 'false');
              });
            }
          });
        },
        { rootMargin: '-35% 0px -55% 0px' }
      );
      sections.forEach((sec) => navObserver.observe(sec));
    } else {
      revealEls.forEach((el) => el.classList.add('is-visible'));
    }
  }

  /* ---------- Status Banner & Skeleton Loading ---------- */
  function showBanner(message, type = 'info') {
    if (!els.statusBanner || !els.statusBannerText) return;
    els.statusBannerText.textContent = message;
    els.statusBanner.classList.remove('is-error', 'is-success');
    if (type === 'error') els.statusBanner.classList.add('is-error');
    if (type === 'success') els.statusBanner.classList.add('is-success');
    els.statusBanner.classList.add('is-visible');
  }

  function hideBanner() {
    if (!els.statusBanner) return;
    els.statusBanner.classList.remove('is-visible', 'is-error', 'is-success');
  }

  function setLoading(isLoading) {
    if (!els.workspaceSkeleton) return;
    els.workspaceSkeleton.classList.toggle('is-hidden', !isLoading);
    if (els.btnProcess) els.btnProcess.disabled = isLoading;
    if (els.btnLoadSample) els.btnLoadSample.disabled = isLoading;
    if (isLoading) {
      els.workspaceEmpty.classList.add('is-hidden');
      els.panelChunks.classList.add('is-hidden');
      els.panelQa.classList.add('is-hidden');
      els.panelKiosk.classList.add('is-hidden');
    } else {
      renderDatasetViews();
    }
  }

  /* ---------- File Queue & Dataset Studio Rendering ---------- */
  function addFilesToQueue(fileList) {
    let skippedSize = false;
    Array.from(fileList).forEach((file) => {
      if (file.size > MAX_FILE_BYTES) {
        skippedSize = true;
        return;
      }
      const already = state.queuedFiles.some((f) => f.name === file.name && f.size === file.size);
      if (!already) state.queuedFiles.push(file);
    });
    if (skippedSize) showBanner(dict().errFileTooLarge, 'error');
    renderFileQueue();
  }

  function renderFileQueue() {
    if (!els.fileQueue) return;
    if (!state.queuedFiles.length) {
      els.fileQueue.innerHTML = '';
      return;
    }
    const removeLabel = dict().removeBtn;
    els.fileQueue.innerHTML = state.queuedFiles
      .map((file, idx) => {
        const kb = Math.max(1, Math.round(file.size / 1024));
        return `
          <div class="file-chip">
            <div style="min-width: 0;">
              <div class="body-5" style="overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${escapeHtml(file.name)}</div>
              <div class="caption-5 font-mono text-muted">${kb} KB</div>
            </div>
            <button type="button" class="btn btn-ghost button-xsm remove-queued-btn" data-queue-idx="${idx}">${escapeHtml(removeLabel)}</button>
          </div>
        `;
      })
      .join('');
  }

  function updateStats(stats) {
    if (!els.statSources) return;
    els.statSources.textContent = String(stats.sources_count || 0);
    els.statChunks.textContent = String(stats.chunks_count || 0);
    els.statQa.textContent = String(stats.qa_count || 0);
    els.statTokens.textContent = String(stats.total_tokens || 0);

    const hasRecords = (stats.chunks_count || 0) > 0 || (stats.qa_count || 0) > 0;
    els.exportBtns.forEach((btn) => {
      btn.disabled = !hasRecords;
    });
    if (els.btnChromaSync) els.btnChromaSync.disabled = (stats.chunks_count || 0) === 0;
  }

  function renderSources() {
    if (!els.sourcesContainer || !els.sourcesList) return;
    if (!state.sources.length) {
      els.sourcesContainer.classList.add('is-hidden');
      return;
    }
    els.sourcesContainer.classList.remove('is-hidden');
    els.sourcesList.innerHTML = state.sources
      .map(
        (src) => `
        <div class="file-chip">
          <div style="min-width: 0;">
            <div class="body-5" style="overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${escapeHtml(src.filename)}</div>
            <div class="caption-5 text-muted">${escapeHtml(src.course)} · ${escapeHtml(src.department)}</div>
          </div>
          <span class="badge caption-4 font-mono">${src.chunks_count} / ${src.qa_count}</span>
        </div>
      `
      )
      .join('');
  }

  function getFilteredItems(items, fields) {
    const query = (els.searchInput ? els.searchInput.value : '').trim().toLowerCase();
    const lang = els.langFilter ? els.langFilter.value : 'all';
    return items.filter((item) => {
      if (lang !== 'all' && item.language !== lang) return false;
      if (!query) return true;
      return fields.some((f) => String(item[f] || '').toLowerCase().includes(query));
    });
  }

  function renderChunksList() {
    if (!els.chunksList) return;
    const t = dict();
    const filtered = getFilteredItems(state.chunks, ['heading', 'text', 'source_file', 'course']);
    if (!filtered.length) {
      els.chunksList.innerHTML = `<div class="record-card"><p class="body-6 text-muted">No chunks match the current filter.</p></div>`;
      return;
    }
    els.chunksList.innerHTML = filtered
      .map((chunk) => {
        if (state.editingId === chunk.id) {
          return `
            <article class="record-card" data-chunk-id="${escapeHtml(chunk.id)}">
              <input type="text" class="input-control body-5 edit-chunk-heading" value="${escapeHtml(chunk.heading)}">
              <textarea class="input-control body-6 edit-chunk-text" rows="4">${escapeHtml(chunk.text)}</textarea>
              <div class="action-row">
                <button type="button" class="btn btn-primary button-xsm save-chunk-btn" data-id="${escapeHtml(chunk.id)}">${escapeHtml(t.saveBtn)}</button>
                <button type="button" class="btn btn-ghost button-xsm cancel-edit-btn">${escapeHtml(t.cancelBtn)}</button>
              </div>
            </article>
          `;
        }
        return `
          <article class="record-card" data-chunk-id="${escapeHtml(chunk.id)}">
            <div class="record-meta">
              <div class="badge-group">
                <span class="badge caption-4 font-mono">${escapeHtml(chunk.language.toUpperCase())}</span>
                <span class="badge caption-4">${escapeHtml(chunk.source_file)}</span>
                <span class="badge caption-4 font-mono">${chunk.token_estimate} tok</span>
              </div>
              <div class="action-row">
                <button type="button" class="btn btn-ghost button-xsm edit-chunk-btn" data-id="${escapeHtml(chunk.id)}">${escapeHtml(t.editBtn)}</button>
                <button type="button" class="btn btn-ghost button-xsm delete-chunk-btn" data-id="${escapeHtml(chunk.id)}">${escapeHtml(t.deleteBtn)}</button>
              </div>
            </div>
            <h4 class="title-4">${escapeHtml(chunk.heading)}</h4>
            <p class="body-6 record-text">${escapeHtml(chunk.text)}</p>
          </article>
        `;
      })
      .join('');
  }

  function renderQaList() {
    if (!els.qaList) return;
    const t = dict();
    const filtered = getFilteredItems(state.qaPairs, ['question', 'answer', 'source_file', 'course']);
    if (!filtered.length) {
      els.qaList.innerHTML = `<div class="record-card"><p class="body-6 text-muted">No Q&amp;A pairs match the current filter.</p></div>`;
      return;
    }
    els.qaList.innerHTML = filtered
      .map((item) => {
        if (state.editingId === item.id) {
          return `
            <article class="record-card" data-qa-id="${escapeHtml(item.id)}">
              <input type="text" class="input-control body-5 edit-qa-q" value="${escapeHtml(item.question)}">
              <textarea class="input-control body-6 edit-qa-a" rows="3">${escapeHtml(item.answer)}</textarea>
              <div class="action-row">
                <button type="button" class="btn btn-primary button-xsm save-qa-btn" data-id="${escapeHtml(item.id)}">${escapeHtml(t.saveBtn)}</button>
                <button type="button" class="btn btn-ghost button-xsm cancel-edit-btn">${escapeHtml(t.cancelBtn)}</button>
              </div>
            </article>
          `;
        }
        return `
          <article class="record-card" data-qa-id="${escapeHtml(item.id)}">
            <div class="record-meta">
              <div class="badge-group">
                <span class="badge caption-4 font-mono">${escapeHtml(item.language.toUpperCase())}</span>
                <span class="badge caption-4">${escapeHtml(item.source_file)}</span>
              </div>
              <div class="action-row">
                <button type="button" class="btn btn-ghost button-xsm edit-qa-btn" data-id="${escapeHtml(item.id)}">${escapeHtml(t.editBtn)}</button>
                <button type="button" class="btn btn-ghost button-xsm delete-qa-btn" data-id="${escapeHtml(item.id)}">${escapeHtml(t.deleteBtn)}</button>
              </div>
            </div>
            <h4 class="title-3">${escapeHtml(item.question)}</h4>
            <p class="body-6 record-text">${escapeHtml(item.answer)}</p>
          </article>
        `;
      })
      .join('');
  }

  function renderDatasetViews() {
    if (!els.workspaceEmpty) return;
    renderSources();
    const hasData = state.chunks.length > 0 || state.qaPairs.length > 0;
    const isKiosk = state.activeTab === 'kiosk';

    els.inspectorFilters.classList.toggle('is-hidden', isKiosk || !hasData);
    els.workspaceEmpty.classList.toggle('is-hidden', hasData || isKiosk);
    els.panelChunks.classList.toggle('is-hidden', !hasData || state.activeTab !== 'chunks');
    els.panelQa.classList.toggle('is-hidden', !hasData || state.activeTab !== 'qa');
    els.panelKiosk.classList.toggle('is-hidden', state.activeTab !== 'kiosk');

    if (hasData) {
      if (state.activeTab === 'chunks') renderChunksList();
      if (state.activeTab === 'qa') renderQaList();
    }
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    state.editingId = null;
    if (els.tabChunks) els.tabChunks.setAttribute('aria-selected', tabName === 'chunks' ? 'true' : 'false');
    if (els.tabQa) els.tabQa.setAttribute('aria-selected', tabName === 'qa' ? 'true' : 'false');
    if (els.tabKiosk) els.tabKiosk.setAttribute('aria-selected', tabName === 'kiosk' ? 'true' : 'false');
    renderDatasetViews();
  }

  /* ---------- API Calls ---------- */
  async function fetchHealthAndDataset() {
    try {
      const [healthRes, dataRes] = await Promise.all([fetch('/api/health'), fetch('/api/dataset')]);
      if (healthRes.ok) {
        const health = await healthRes.json();
        const t = dict();
        if (health.ollama && health.ollama.available && els.healthOllamaLabel) {
          els.healthOllamaLabel.textContent = t.statusOllamaOnline;
          if (els.healthOllamaDot) els.healthOllamaDot.classList.remove('is-warn');
        }
        if (health.ollama && health.ollama.available && els.ollamaModel) {
          const chatModels = (health.ollama.models || []).filter((m) => !m.toLowerCase().includes('embed'));
          if (chatModels.length) {
            const currentVal = els.ollamaModel.value;
            els.ollamaModel.innerHTML =
              chatModels
                .map((m) => `<option value="${escapeHtml(m)}">Ollama · ${escapeHtml(m)}</option>`)
                .join('') + `<option value="rag_only">ChromaDB RAG only (instant)</option>`;
            if (chatModels.includes(currentVal) || currentVal === 'rag_only') {
              els.ollamaModel.value = currentVal;
            } else {
              const preferred = chatModels.find((m) => m.toLowerCase().includes('phi3')) || chatModels[0];
              els.ollamaModel.value = preferred;
            }
          }
        }
        if (health.rag && els.healthChromaLabel) {
          const vecCount = health.rag.indexed_vectors || 0;
          const hasOllama = health.ollama && health.ollama.available;
          els.healthChromaLabel.textContent = hasOllama
            ? `Ollama + ChromaDB (${vecCount} vec)`
            : health.rag.chromadb_active
              ? `ChromaDB live (${vecCount} vec)`
              : `Local RAG (${vecCount} vec)`;
        }
      }
      if (dataRes.ok) {
        const data = await dataRes.json();
        state.sources = data.sources || [];
        state.chunks = data.chunks || [];
        state.qaPairs = data.qa_pairs || [];
        updateStats(data.stats || {});
        renderDatasetViews();
      }
    } catch (_err) {
      if (els.healthFlaskDot) els.healthFlaskDot.classList.add('is-warn');
    }
  }

  async function handleUploadSubmit(event) {
    event.preventDefault();
    hideBanner();
    const t = dict();
    if (!state.queuedFiles.length) {
      showBanner(t.errNoFiles, 'error');
      return;
    }
    const courseVal = els.courseName.value.trim();
    if (!courseVal) {
      els.courseName.focus();
      showBanner(t.errBadCourse, 'error');
      return;
    }

    const formData = new FormData();
    state.queuedFiles.forEach((f) => formData.append('files', f));
    formData.append('course_name', courseVal);
    formData.append('department', els.department.value);
    formData.append('chunk_size', els.chunkSize.value);
    formData.append('chunk_overlap', els.chunkOverlap.value);
    formData.append('use_ollama', els.useOllama.checked ? 'true' : 'false');
    formData.append('ollama_model', els.ollamaModel.value);

    setLoading(true);
    try {
      const res = await fetch('/api/upload', { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok) {
        showBanner(data.error || 'Upload failed. Check the file format and try again.', 'error');
        return;
      }
      state.queuedFiles = [];
      els.fileInput.value = '';
      renderFileQueue();
      state.sources = data.sources || [];
      state.chunks = data.chunks || [];
      state.qaPairs = data.qa_pairs || [];
      updateStats(data.stats || {});
      const note = data.warnings && data.warnings.length ? `${data.message} ${data.warnings.join(' ')}` : data.message;
      showBanner(note, 'success');
    } catch (_err) {
      showBanner('Could not reach the local Flask server. Verify app.py is running.', 'error');
    } finally {
      setLoading(false);
    }
  }

  async function handleLoadSample() {
    hideBanner();
    setLoading(true);
    try {
      const res = await fetch('/api/load-sample', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          chunk_size: Number(els.chunkSize.value),
          chunk_overlap: Number(els.chunkOverlap.value),
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        showBanner(data.error || 'Failed to load sample dataset.', 'error');
        return;
      }
      state.sources = data.sources || [];
      state.chunks = data.chunks || [];
      state.qaPairs = data.qa_pairs || [];
      updateStats(data.stats || {});
      showBanner(data.message, 'success');
    } catch (_err) {
      showBanner('Could not reach the local Flask server.', 'error');
    } finally {
      setLoading(false);
    }
  }

  async function handleClearAll() {
    hideBanner();
    try {
      const res = await fetch('/api/dataset/clear', { method: 'DELETE' });
      const data = await res.json();
      state.queuedFiles = [];
      state.sources = [];
      state.chunks = [];
      state.qaPairs = [];
      renderFileQueue();
      updateStats(data.stats || {});
      renderDatasetViews();
      showBanner(data.message, 'success');
    } catch (_err) {
      showBanner('Could not clear dataset.', 'error');
    }
  }

  async function handleAddManualQa(event) {
    event.preventDefault();
    hideBanner();
    const question = els.manualQ.value.trim();
    const answer = els.manualA.value.trim();
    if (question.length < 4 || answer.length < 4) {
      showBanner('Enter both a question and a verified faculty answer.', 'error');
      return;
    }
    try {
      const res = await fetch('/api/qa', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
          answer,
          course: els.courseName.value.trim() || 'Faculty FAQ',
          department: els.department.value,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        showBanner(data.error || 'Could not save Q&A pair.', 'error');
        return;
      }
      state.qaPairs.unshift(data.qa);
      els.manualQ.value = '';
      els.manualA.value = '';
      updateStats(data.stats || {});
      renderDatasetViews();
      showBanner(data.message, 'success');
    } catch (_err) {
      showBanner('Could not save Q&A pair.', 'error');
    }
  }

  async function handleChromaSync() {
    hideBanner();
    els.btnChromaSync.disabled = true;
    try {
      const res = await fetch('/api/chroma/ingest', { method: 'POST' });
      const data = await res.json();
      showBanner(data.message, res.ok ? 'success' : 'error');
    } catch (_err) {
      showBanner('Could not connect to local ChromaDB endpoint.', 'error');
    } finally {
      els.btnChromaSync.disabled = state.chunks.length === 0;
    }
  }

  async function handleInlineKioskAsk(event) {
    event.preventDefault();
    const question = els.kioskInput.value.trim();
    if (!question) {
      els.kioskInput.focus();
      return;
    }
    els.kioskAnswerText.textContent = state.lang === 'ar' ? 'جاري البحث في قاعدة المعرفة المحلية...' : 'Searching local knowledge base...';
    els.kioskSources.innerHTML = '';

    try {
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
          use_ollama: els.useOllama.checked,
          ollama_model: els.ollamaModel.value,
          entry_gate: els.entryGate ? els.entryGate.value : '',
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        els.kioskAnswerText.textContent = data.error || 'Query failed.';
        return;
      }
      state.lastAnswer = data.answer || '';
      els.kioskAnswerText.textContent = state.lastAnswer;
      els.kioskLatency.textContent = `${data.latency_ms} ms · ${data.mode}`;
      els.btnVoiceOut.disabled = !state.lastAnswer;
      if (els.avatarSpeakBtn) els.avatarSpeakBtn.disabled = !state.lastAnswer;

      els.kioskSources.innerHTML = (data.matches || [])
        .map(
          (m) => `
          <div class="file-chip">
            <div style="min-width: 0;">
              <div class="body-5">${escapeHtml(m.title)}</div>
              <div class="caption-5 text-muted">${escapeHtml(m.source_file)} · ${escapeHtml(m.course)}</div>
            </div>
            <span class="badge caption-4 font-mono">${Math.round((m.confidence || 0) * 100)}%</span>
          </div>
        `
        )
        .join('');
    } catch (_err) {
      els.kioskAnswerText.textContent = 'Could not reach the local RAG endpoint.';
    }
  }

  /* ---------- Event Binding ---------- */
  function bindEvents() {
    if (els.themeToggle) {
      els.themeToggle.addEventListener('click', () => applyTheme(state.theme === 'dark' ? 'light' : 'dark'));
    }
    if (els.langToggle) {
      els.langToggle.addEventListener('click', () => applyLanguage(state.lang === 'en' ? 'ar' : 'en'));
    }
    if (els.menuToggle) {
      els.menuToggle.addEventListener('click', () => {
        const isOpen = els.menuToggle.getAttribute('aria-expanded') === 'true';
        setMobileMenu(!isOpen);
      });
    }
    document.querySelectorAll('.drawer-link').forEach((link) => {
      link.addEventListener('click', () => setMobileMenu(false));
    });

    /* Avatar & Multimodal Voice bindings */
    if (els.avatarMicBtn) els.avatarMicBtn.addEventListener('click', () => toggleAvatarMic(''));
    if (els.avatarMicArBtn) els.avatarMicArBtn.addEventListener('click', () => toggleAvatarMic('ar'));
    const jarvisOrb = document.querySelector('.jarvis-figure-wrap');
    if (jarvisOrb) {
      jarvisOrb.style.cursor = 'pointer';
      jarvisOrb.setAttribute('title', 'Tap Jarvis, hold K (EN), or hold L (Arabic) to speak');
      jarvisOrb.addEventListener('click', () => toggleAvatarMic(''));
    }

    /* Push-to-Talk & 1-Click Keyboard Shortcuts:
       - K (or physical KeyK): Speak in current language (EN by default, AR when UI is عربي)
       - L (or physical KeyL): Always speak in Arabic (even when UI is English!) */
    document.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const tag = (document.activeElement && document.activeElement.tagName || '').toLowerCase();
      const isTyping = tag === 'input' || tag === 'textarea' || tag === 'select' || (document.activeElement && document.activeElement.isContentEditable);
      if (e.key === 'Escape') {
        if (state.listening) {
          toggleAvatarMic('');
        } else {
          stopSpeaking();
        }
        return;
      }
      if (isTyping) return;
      const isKeyK = e.key === 'k' || e.key === 'K' || e.code === 'KeyK';
      const isKeyL = e.key === 'l' || e.key === 'L' || e.code === 'KeyL';
      if (isKeyK || isKeyL) {
        if (e.repeat) return;
        e.preventDefault();
        if (state.listening) {
          state.pttActive = false;
          state.pttKeyDownAt = 0;
          state.pttKeyCode = '';
          toggleAvatarMic('');
          return;
        }
        state.pttActive = true;
        state.pttKeyDownAt = Date.now();
        state.pttKeyCode = isKeyL ? 'KeyL' : 'KeyK';
        toggleAvatarMic(isKeyL ? 'ar' : '');
      }
    });

    document.addEventListener('keyup', (e) => {
      if (!state.pttActive) return;
      const isKeyK = e.key === 'k' || e.key === 'K' || e.code === 'KeyK';
      const isKeyL = e.key === 'l' || e.key === 'L' || e.code === 'KeyL';
      const matchesActive = (state.pttKeyCode === 'KeyL' && isKeyL) || (state.pttKeyCode === 'KeyK' && isKeyK);
      if (matchesActive) {
        const heldMs = Date.now() - (state.pttKeyDownAt || 0);
        state.pttActive = false;
        state.pttKeyDownAt = 0;
        state.pttKeyCode = '';
        // If held >= 350ms (Push-to-Talk walkie-talkie style), release immediately stops & transcribes!
        // If quick-tapped (< 350ms), stays in hands-free Siri mode until silence auto-stop or next tap.
        if (heldMs >= 350 && state.listening) {
          toggleAvatarMic('');
        }
      }
    });
    if (els.avatarSpeakBtn) els.avatarSpeakBtn.addEventListener('click', () => speakText(state.lastAnswer, true));
    if (els.avatarStopBtn) els.avatarStopBtn.addEventListener('click', stopSpeaking);
    if (els.avatarMuteBtn) els.avatarMuteBtn.addEventListener('click', () => applyMuteState(!state.muted));
    if (els.avatarClearBtn) els.avatarClearBtn.addEventListener('click', clearChatFeed);
    if (els.ttsAutoSpeak) {
      els.ttsAutoSpeak.addEventListener('change', () => applyMuteState(!els.ttsAutoSpeak.checked));
    }
    if (els.avatarChatForm) {
      els.avatarChatForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const q = els.avatarChatInput.value.trim();
        if (!q) {
          els.avatarChatInput.focus();
          return;
        }
        els.avatarChatInput.value = '';
        askAvatar(q);
      });
    }
    if (els.quickPrompts) {
      els.quickPrompts.addEventListener('click', (e) => {
        const btn = e.target.closest('.quick-prompt-btn');
        if (!btn) return;
        const prompt = btn.getAttribute('data-prompt');
        if (prompt) askAvatar(prompt);
      });
    }
    if (els.avatarChatFeed) {
      els.avatarChatFeed.addEventListener('click', (e) => {
        const followupBtn = e.target.closest('.followup-btn');
        if (followupBtn) {
          const query = followupBtn.getAttribute('data-followup-query') || '';
          const wrap = followupBtn.closest('.followup-wrap');
          if (wrap) {
            wrap.querySelectorAll('.followup-btn').forEach((b) => {
              b.disabled = true;
            });
          }
          if (query) askAvatar(query);
          return;
        }
        const btn = e.target.closest('.gate-choice-btn');
        if (!btn) return;
        const gate = btn.getAttribute('data-gate') || '';
        const target = btn.getAttribute('data-target') || '';
        const query = btn.getAttribute('data-query') || `Gate ${gate}`;
        const row = btn.closest('.gate-choice-row');
        if (row) {
          row.querySelectorAll('.gate-choice-btn').forEach((b) => {
            b.disabled = true;
          });
        }
        askAvatar(query, gate, target);
      });
    }

    if (isStandaloneKiosk) return;

    if (els.statusBannerClose) els.statusBannerClose.addEventListener('click', hideBanner);

    if (els.dropzone && els.fileInput) {
      els.dropzone.addEventListener('click', () => els.fileInput.click());
      els.dropzone.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          els.fileInput.click();
        }
      });
      els.dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        els.dropzone.classList.add('is-dragover');
      });
      els.dropzone.addEventListener('dragleave', () => els.dropzone.classList.remove('is-dragover'));
      els.dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        els.dropzone.classList.remove('is-dragover');
        if (e.dataTransfer && e.dataTransfer.files) addFilesToQueue(e.dataTransfer.files);
      });
      els.fileInput.addEventListener('change', (e) => {
        if (e.target.files) addFilesToQueue(e.target.files);
      });
    }

    if (els.fileQueue) {
      els.fileQueue.addEventListener('click', (e) => {
        const btn = e.target.closest('.remove-queued-btn');
        if (!btn) return;
        state.queuedFiles.splice(Number(btn.getAttribute('data-queue-idx')), 1);
        renderFileQueue();
      });
    }

    if (els.useOllama) {
      els.useOllama.addEventListener('change', () => {
        els.ollamaModelWrap.classList.toggle('is-hidden', !els.useOllama.checked);
      });
    }

    if (els.uploadForm) els.uploadForm.addEventListener('submit', handleUploadSubmit);
    if (els.btnLoadSample) els.btnLoadSample.addEventListener('click', handleLoadSample);
    if (els.btnClearAll) els.btnClearAll.addEventListener('click', handleClearAll);
    if (els.manualQaForm) els.manualQaForm.addEventListener('submit', handleAddManualQa);
    if (els.kioskForm) els.kioskForm.addEventListener('submit', handleInlineKioskAsk);
    if (els.btnVoiceIn) els.btnVoiceIn.addEventListener('click', toggleAvatarMic);
    if (els.btnVoiceOut) els.btnVoiceOut.addEventListener('click', () => speakText(state.lastAnswer));
    if (els.btnChromaSync) els.btnChromaSync.addEventListener('click', handleChromaSync);

    if (els.tabChunks) els.tabChunks.addEventListener('click', () => switchTab('chunks'));
    if (els.tabQa) els.tabQa.addEventListener('click', () => switchTab('qa'));
    if (els.tabKiosk) els.tabKiosk.addEventListener('click', () => switchTab('kiosk'));
    if (els.searchInput) els.searchInput.addEventListener('input', renderDatasetViews);
    if (els.langFilter) els.langFilter.addEventListener('change', renderDatasetViews);

    els.exportBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const fmt = btn.getAttribute('data-format');
        window.location.href = `/api/export/${fmt}`;
        showBanner(dict().msgExportStarted, 'success');
      });
    });

    if (els.chunksList) {
      els.chunksList.addEventListener('click', async (e) => {
        const editBtn = e.target.closest('.edit-chunk-btn');
        if (editBtn) {
          state.editingId = editBtn.getAttribute('data-id');
          renderChunksList();
          return;
        }
        if (e.target.closest('.cancel-edit-btn')) {
          state.editingId = null;
          renderChunksList();
          return;
        }
        const saveBtn = e.target.closest('.save-chunk-btn');
        if (saveBtn) {
          const id = saveBtn.getAttribute('data-id');
          const card = saveBtn.closest('.record-card');
          const heading = card.querySelector('.edit-chunk-heading').value.trim();
          const text = card.querySelector('.edit-chunk-text').value.trim();
          const res = await fetch(`/api/chunks/${id}`, {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ heading, text }),
          });
          const data = await res.json();
          if (res.ok) {
            state.chunks = state.chunks.map((c) => (c.id === id ? data.chunk : c));
            state.editingId = null;
            updateStats(data.stats);
            renderChunksList();
            showBanner(data.message, 'success');
          } else {
            showBanner(data.error, 'error');
          }
          return;
        }
        const delBtn = e.target.closest('.delete-chunk-btn');
        if (delBtn) {
          const id = delBtn.getAttribute('data-id');
          const res = await fetch(`/api/chunks/${id}`, { method: 'DELETE' });
          const data = await res.json();
          if (res.ok) {
            state.chunks = state.chunks.filter((c) => c.id !== id);
            updateStats(data.stats);
            renderDatasetViews();
            showBanner(data.message, 'success');
          }
        }
      });
    }

    if (els.qaList) {
      els.qaList.addEventListener('click', async (e) => {
        const editBtn = e.target.closest('.edit-qa-btn');
        if (editBtn) {
          state.editingId = editBtn.getAttribute('data-id');
          renderQaList();
          return;
        }
        if (e.target.closest('.cancel-edit-btn')) {
          state.editingId = null;
          renderQaList();
          return;
        }
        const saveBtn = e.target.closest('.save-qa-btn');
        if (saveBtn) {
          const id = saveBtn.getAttribute('data-id');
          const card = saveBtn.closest('.record-card');
          const question = card.querySelector('.edit-qa-q').value.trim();
          const answer = card.querySelector('.edit-qa-a').value.trim();
          const res = await fetch(`/api/qa/${id}`, {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question, answer }),
          });
          const data = await res.json();
          if (res.ok) {
            state.qaPairs = state.qaPairs.map((q) => (q.id === id ? data.qa : q));
            state.editingId = null;
            updateStats(data.stats);
            renderQaList();
            showBanner(data.message, 'success');
          } else {
            showBanner(data.error, 'error');
          }
          return;
        }
        const delBtn = e.target.closest('.delete-qa-btn');
        if (delBtn) {
          const id = delBtn.getAttribute('data-id');
          const res = await fetch(`/api/qa/${id}`, { method: 'DELETE' });
          const data = await res.json();
          if (res.ok) {
            state.qaPairs = state.qaPairs.filter((q) => q.id !== id);
            updateStats(data.stats);
            renderDatasetViews();
            showBanner(data.message, 'success');
          }
        }
      });
    }

    window.addEventListener('scroll', scheduleTaglineUpdate, { passive: true });
    window.addEventListener('resize', scheduleTaglineUpdate, { passive: true });
  }

  /* Preload browser TTS voices */
  if ('speechSynthesis' in window) {
    window.speechSynthesis.getVoices();
  }

  /* ---------- Boot ---------- */
  applyLanguage(state.lang);
  bindEvents();
  fetchHealthAndDataset();
  if (!isStandaloneKiosk) {
    initObservers();
  }
})();
