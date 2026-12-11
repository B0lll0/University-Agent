/* Main client controller for the Offline Edge AI Campus Assistant & Dataset Portal.
   Runs seamlessly on both `/` (full landing + Avatar + Dataset Studio) and `/kiosk` (standalone touch kiosk). */

(() => {
  const MAX_FILE_BYTES = 20 * 1024 * 1024;
  const isStandaloneKiosk = document.body.getAttribute('data-kiosk-standalone') === 'true';

  const state = {
    lang: localStorage.getItem('campus_lang') || 'en',
    theme: localStorage.getItem('campus_theme') || 'dark',
    queuedFiles: [],
    sources: [],
    chunks: [],
    qaPairs: [],
    activeTab: 'chunks',
    editingId: null,
    lastAnswer: '',
    pendingTarget: '',
    muted: localStorage.getItem('campus_muted') === 'true',
    avatarState: 'idle',
    listening: false,
    recognition: null,
    activeAudio: null,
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
    localStorage.setItem('campus_theme', state.theme);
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
    // Quick question chips: label and the question they send follow the UI language.
    const chipsAr = window.CAMPUS_CHIPS_AR || {};
    document.querySelectorAll('.quick-prompt-btn').forEach((btn) => {
      if (!btn.dataset.promptEn) {
        btn.dataset.promptEn = btn.getAttribute('data-prompt') || '';
        btn.dataset.labelEn = btn.textContent.trim();
      }
      const ar = state.lang === 'ar' ? chipsAr[btn.dataset.promptEn] : null;
      btn.textContent = ar ? ar[0] : btn.dataset.labelEn;
      btn.setAttribute('data-prompt', ar && ar[1] ? ar[1] : btn.dataset.promptEn);
    });

    if (els.langToggleLabel) els.langToggleLabel.textContent = t.langSwitchLabel;
    if (els.avatarChatInput) els.avatarChatInput.placeholder = t.placeholderAvatarChat;
    if (els.searchInput) els.searchInput.placeholder = t.placeholderSearch;
    if (els.courseName) els.courseName.placeholder = t.placeholderCourse;
    if (els.manualQ) els.manualQ.placeholder = t.placeholderManualQ;
    if (els.manualA) els.manualA.placeholder = t.placeholderManualA;
    if (els.kioskInput) els.kioskInput.placeholder = t.placeholderKiosk;

    applyTheme(state.theme);
    applyMuteState(state.muted);
    setAvatarState(state.avatarState);
    try { updateWakeLabel(); } catch (_e) { /* wake-word module not set up yet on first load */ }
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
    // Tag the new welcome bubble so applyLanguage() translates it like the one in the HTML.
    const row = els.avatarChatFeed.lastElementChild;
    const sender = row && row.querySelector('.chat-bubble > .caption-3');
    const body = row && row.querySelector('.chat-bubble > p.body-5');
    if (sender) sender.setAttribute('data-i18n', 'avatarSenderName');
    if (body) body.setAttribute('data-i18n', 'avatarWelcomeMsg');
  }

  /* Jarvis avatar: live loudness (0..1) drives listening rings and speaking lip-sync via CSS --level. */
  function setVoiceLevel(level) {
    if (!els.avatarStage) return;
    const v = Math.max(0, Math.min(1, level || 0));
    els.avatarStage.style.setProperty('--level', v.toFixed(3));
  }

  /* Lip-sync: measure the real loudness of the Piper voice while it plays. */
  function lipSyncAudio(audio) {
    try {
      state.lipCtx = state.lipCtx || new (window.AudioContext || window.webkitAudioContext)();
      const ctx = state.lipCtx;
      if (ctx.state === 'suspended') ctx.resume();
      const src = ctx.createMediaElementSource(audio);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      src.connect(analyser);
      analyser.connect(ctx.destination);
      const buf = new Float32Array(analyser.fftSize);
      let smooth = 0;
      const tick = () => {
        if (audio.paused || audio.ended) { setVoiceLevel(0); return; }
        analyser.getFloatTimeDomainData(buf);
        let sum = 0;
        for (let i = 0; i < buf.length; i += 1) sum += buf[i] * buf[i];
        const rms = Math.sqrt(sum / buf.length);
        smooth = smooth * 0.55 + Math.min(1, rms * 5) * 0.45;
        setVoiceLevel(smooth);
        requestAnimationFrame(tick);
      };
      audio.addEventListener('play', () => requestAnimationFrame(tick));
    } catch (_e) { /* lip-sync is decorative; never block speech */ }
  }

  /* Eyes follow the student's finger / pointer on the touchscreen. */
  if (els.avatarStage && els.avatarStage.classList.contains('jarvis-stage')) {
    let lookTimer = null;
    const look = (x, y) => {
      const r = els.avatarStage.getBoundingClientRect();
      const cx = r.left + r.width / 2;
      const cy = r.top + r.height / 2;
      const lx = Math.max(-1, Math.min(1, (x - cx) / (window.innerWidth / 2)));
      const ly = Math.max(-1, Math.min(1, (y - cy) / (window.innerHeight / 2)));
      els.avatarStage.style.setProperty('--look-x', lx.toFixed(2));
      els.avatarStage.style.setProperty('--look-y', ly.toFixed(2));
      clearTimeout(lookTimer);
      lookTimer = setTimeout(() => {
        els.avatarStage.style.setProperty('--look-x', '0');
        els.avatarStage.style.setProperty('--look-y', '0');
      }, 2500);
    };
    window.addEventListener('pointermove', (e) => look(e.clientX, e.clientY), { passive: true });
    window.addEventListener('pointerdown', (e) => look(e.clientX, e.clientY), { passive: true });
  }

  function setAvatarState(nextState) {
    if (nextState === 'idle' || nextState === 'thinking') setVoiceLevel(0);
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

  /* ---------- Dual-Layer Text-to-Speech (Browser Voices + Offline Flask WAV) ---------- */
  function stopSpeaking() {
    state.speechSession = (state.speechSession || 0) + 1; // cancels queued Piper pieces
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    if (state.activeAudio) {
      state.activeAudio.pause();
      state.activeAudio = null;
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

  /* Split an answer into speakable pieces. The first piece is only a few words, so
     Piper returns it in a fraction of a second; later pieces are made while earlier
     ones play, so the student hears no gaps. */
  function splitForSpeech(text, isArabic, shortOpener = true) {
    const clean = String(text || '')
      .replace(/https?:\/\/\S+/g, '')
      .replace(/[•*#_`]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
    if (!clean) return [];
    // A dot followed by a letter or digit is not a sentence end: keeps "1.5" and "info@msa.edu.eg" whole.
    const sentences = clean.match(/(?:[^.!?؟\n]|\.(?=\S))+[.!?؟]*/g) || [clean];
    const pieces = [];
    sentences.forEach((s) => {
      let rest = s.trim();
      while (rest.length > 140) {
        const probe = rest.replace(/(\d),(?=\d)/g, '$1\u0000'); // never cut "274,680" at its comma
        const cut = Math.max(probe.lastIndexOf('،', 140), probe.lastIndexOf(',', 140), probe.lastIndexOf(':', 140), probe.lastIndexOf(' ', 140));
        const at = cut > 40 ? cut + 1 : 140;
        pieces.push(rest.slice(0, at).trim());
        rest = rest.slice(at).trim();
      }
      if (rest) pieces.push(rest);
    });
    // Short opener: first clause, at most ~5 Arabic / ~8 English words.
    const maxWords = isArabic ? 5 : 8;
    const first = pieces[0];
    const words = first.split(' ');
    if (shortOpener && words.length > maxWords + 2) {
      let cutAt = maxWords;
      for (let i = 2; i <= maxWords; i += 1) {
        if (/[,،:;]$/.test(words[i - 1])) { cutAt = i; break; }
      }
      pieces.splice(0, 1, words.slice(0, cutAt).join(' '), words.slice(cutAt).join(' '));
    }
    return pieces.filter((p) => /[\p{L}\p{N}]/u.test(p));
  }

  /* A queue of Piper pieces: text can be added while earlier pieces are already playing
     (used for streamed LLM answers). Pieces are synthesized one after another and played
     in order; stopSpeaking() cancels everything still queued. */
  function createSpeechQueue(isArabic, rate) {
    const session = (state.speechSession = (state.speechSession || 0) + 1);
    const lang = isArabic ? 'ar' : 'en';
    const blobs = [];
    let fetchChain = Promise.resolve(null);
    let idx = 0;
    let playing = false;
    let closed = false;
    let spokeAny = false;
    let finished = false;
    let resolveDone;
    const done = new Promise((r) => { resolveDone = r; });
    const alive = () => state.speechSession === session;

    const fetchPiece = (piece) => {
      if (!alive()) return Promise.resolve(null);
      return fetch('/api/tts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: piece, lang, rate }),
      }).then((r) => (r.ok ? r.blob() : null)).catch(() => null);
    };
    const playOne = (blob) =>
      new Promise((resolve) => {
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        state.activeAudio = audio;
        lipSyncAudio(audio);
        const end = () => { URL.revokeObjectURL(url); resolve(); };
        audio.onended = end;
        audio.onerror = end;
        audio.onpause = () => { if (!audio.ended) end(); };
        audio.play().catch(end);
      });
    const finish = () => {
      if (finished) return;
      finished = true;
      if (alive()) {
        state.activeAudio = null;
        setAvatarState('idle');
      }
      resolveDone(spokeAny);
    };
    const pump = async () => {
      if (playing) return;
      playing = true;
      while (idx < blobs.length) {
        const blob = await blobs[idx];
        idx += 1;
        if (!alive()) { finish(); return; }
        if (blob) {
          if (!spokeAny) setAvatarState('speaking');
          spokeAny = true;
          await playOne(blob);
          if (!alive()) { finish(); return; }
        }
      }
      playing = false;
      if (closed) finish();
    };
    return {
      add(text) {
        if (!alive()) return;
        splitForSpeech(text, isArabic, blobs.length === 0).forEach((p) => {
          const next = fetchChain.then(() => fetchPiece(p));
          blobs.push(next);
          fetchChain = next;
        });
        pump();
      },
      close() {
        closed = true;
        if (!playing) finish();
      },
      done,
    };
  }

  function isArabicText(text) {
    const s = String(text || '');
    const ar = (s.match(/[\u0600-\u06FF]/g) || []).length;
    if (!ar) return false;
    const en = (s.match(/[A-Za-z]/g) || []).length;
    return ar >= en || en < 4;
  }

  /* Keep spoken kiosk replies brief (~5-10 s): full tables & long bullet lists stay on screen,
     while Jarvis speaks a concise summary instead of reading 10+ rows aloud. Short answers play in full. */
  function summarizeForSpeech(text, isArabic) {
    let raw = String(text || '').trim();
    if (!raw) return '';
    // Strip parenthetical Arabic glosses like "(قدرة)" when speaking English so English TTS never chokes on Arabic script.
    if (!isArabic) {
      raw = raw.replace(/\s*\([^)]*[\u0600-\u06FF][^)]*\)/g, '').replace(/[\u0600-\u06FF]+/g, '').replace(/\s{2,}/g, ' ').trim();
    }
    const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const bulletLines = lines.filter((l) => /^[•\-*]/.test(l) || l.includes('|'));
    if (bulletLines.length >= 4 && raw.length > 260) {
      const firstLine = lines.find((l) => !/^[•\-*]/.test(l) && !l.includes('|')) || lines[0];
      const tailLine = lines.length > 2 && !/^[•\-*]/.test(lines[lines.length - 1]) && !lines[lines.length - 1].includes('|')
        ? lines[lines.length - 1]
        : '';
      const intro = firstLine.replace(/[:：]\s*$/, '').trim();
      const tail = tailLine && tailLine !== firstLine && tailLine.length <= 130 ? ` ${tailLine}` : '';
      const suffix = isArabic ? 'التفاصيل الكاملة معروضة أمامك على الشاشة.' : 'The full details are shown on the screen.';
      return `${intro}. ${suffix}${tail}`.trim();
    }
    if (raw.length <= 340) return raw;
    const flat = raw.replace(/\s+/g, ' ').trim();
    const sents = flat.match(/(?:[^.!?؟]|\.(?=\S))+[.!?؟]*/g) || [flat];
    let out = '';
    for (let i = 0; i < sents.length && i < 2; i += 1) {
      const candidate = (out ? `${out} ` : '') + sents[i].trim();
      if (out && candidate.length > 260) break;
      out = candidate;
    }
    if (!out) out = flat.slice(0, 220).trim();
    if (out.length < flat.length - 40) {
      out += isArabic ? ' وباقي التفاصيل معروضة على الشاشة.' : ' Full details are shown on the screen.';
    }
    return out;
  }

  async function playServerTtsWav(text, isArabic, rate) {
    if (!splitForSpeech(text, isArabic).length) return false;
    const q = createSpeechQueue(isArabic, rate);
    q.add(text);
    q.close();
    return q.done;
  }

  async function speakText(text, force = false) {
    if (!text) return;
    if (state.muted && !force) return;
    stopSpeaking();
    const isArabic = isArabicText(text);
    const rate = els.ttsRate ? Number(els.ttsRate.value) || 1.0 : 1.0;
    const engine = els.ttsEngine ? els.ttsEngine.value : 'server'; // kiosk default: offline Piper

    if (engine === 'server') {
      const ok = await playServerTtsWav(text, isArabic, rate);
      if (ok || isArabic) return; // Never fall back to robotic browser Arabic voices
    }

    if ('speechSynthesis' in window) {
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = isArabic ? 'ar-EG' : 'en-US';
      utter.rate = rate;
      const chosen = pickBrowserVoice(isArabic);
      if (chosen) utter.voice = chosen;

      utter.onstart = () => setAvatarState('speaking');
      utter.onend = () => setAvatarState('idle');
      utter.onerror = () => setAvatarState('idle');
      setAvatarState('speaking');
      window.speechSynthesis.speak(utter);
    } else {
      await playServerTtsWav(text, isArabic, rate);
    }
  }

  /* ---------- Offline main-building map (from the MSA wall map) ---------- */
  const CAMPUS_GEO = {
    wings: {
      C: { a: [110, 50], b: [180, 120], mid: [145, 85], color: '#5BC0DE', side: 'science', label: [158, 62] },
      D: { a: [75, 85], b: [145, 155], mid: [110, 120], color: '#D64541', side: 'science', label: [62, 74] },
      E: { a: [40, 120], b: [110, 190], mid: [75, 155], color: '#4CAF50', side: 'science', label: [60, 192] },
      A: { a: [290, 50], b: [360, 120], mid: [325, 85], color: '#E8912D', side: 'arts', label: [342, 62] },
      B: { a: [220, 120], b: [290, 190], mid: [255, 155], color: '#2F5DA8', side: 'arts', label: [234, 192] },
    },
    entrances: { I: [370, 120], II: [290, 200], III: [151, 161], IV: [30, 120] },
    entranceSide: { I: 'arts', II: 'arts', III: 'science', IV: 'science' },
    hubs: { science: [110, 120], arts: [290, 120] },
    tops: { science: [145, 85], arts: [255, 85] },
    hall: [200, 46],
    // SSB (Student Services Building, Building 2): a separate building in front of the Roman theatre,
    // just beyond the round central hall where the two halves meet (Google Maps satellite view).
    ssb: { box: [178, 2, 44, 18], door: [200, 20] },
  };

  function campusRoute(kiosk, wing) {
    const g = CAMPUS_GEO;
    const start = g.entrances[kiosk] || g.entrances.III;
    const fromSide = g.entranceSide[kiosk] || 'science';
    if (wing === 'SSB') return [start, g.hubs[fromSide], g.tops[fromSide], g.hall, g.ssb.door];
    const target = g.wings[wing];
    if (!target) return [];
    if (target.side === fromSide) return [start, g.hubs[fromSide], target.mid];
    return [start, g.hubs[fromSide], g.tops[fromSide], g.hall, g.tops[target.side], g.hubs[target.side], target.mid];
  }

  function renderCampusMap(map) {
    if (!map || !Array.isArray(map.highlight)) return '';
    const g = CAMPUS_GEO;
    const isAr = state.lang === 'ar';
    const lit = new Set(map.highlight);
    const frame = [
      [[40, 120], [110, 50]], [[110, 190], [180, 120]],
      [[220, 120], [290, 50]], [[290, 190], [360, 120]],
      [[145, 85], [184, 52]], [[255, 85], [216, 52]],
    ]
      .map(([p, q]) => `<line x1="${p[0]}" y1="${p[1]}" x2="${q[0]}" y2="${q[1]}" class="cm-corridor"/>`)
      .join('');
    const wings = Object.entries(g.wings)
      .map(([k, w]) => {
        const on = lit.has(k);
        return `<g class="cm-wing ${on ? 'is-lit' : 'is-dim'}">
          <line x1="${w.a[0]}" y1="${w.a[1]}" x2="${w.b[0]}" y2="${w.b[1]}" stroke="${w.color}" stroke-width="${on ? 17 : 13}" stroke-linecap="round"/>
          <text x="${w.label[0]}" y="${w.label[1]}" class="cm-wing-label" fill="${w.color}">${k}</text>
        </g>`;
      })
      .join('');
    const ssbOn = map.route_to === 'SSB' || lit.has('SSB');
    const [sx, sy, sw, sh] = g.ssb.box;
    const ssbSvg = `<g class="cm-ssb ${ssbOn ? 'is-lit' : 'is-dim'}">
        <rect x="${sx}" y="${sy}" width="${sw}" height="${sh}" rx="4" class="cm-ssb-box"/>
        <text x="${sx + sw / 2}" y="${sy + 13}" class="cm-ssb-label">SSB</text>
      </g>`;
    const entrances = Object.entries(g.entrances)
      .map(([k, p]) => `<text x="${p[0]}" y="${p[1] + 4}" class="cm-entrance">${k}</text>`)
      .join('');
    const route = map.route_to ? campusRoute(map.kiosk, map.route_to) : [];
    const routeSvg = route.length
      ? `<polyline points="${route.map((p) => p.join(',')).join(' ')}" class="cm-route"/>
         <circle cx="${route[route.length - 1][0]}" cy="${route[route.length - 1][1]}" r="6" class="cm-target"/>`
      : '';
    const sciLabel = isAr ? 'العلوم والتكنولوجيا' : 'Science & Technology';
    const artsLabel = isAr ? 'الآداب والعلوم الإنسانية' : 'Arts & Humanities';
    const detail = map.floor != null
      ? (isAr
          ? `الدور ${map.floor} · غرفة ${map.room}`
          : `Floor ${map.floor} · Room ${map.room}`)
      : '';
    const qrCaption = isAr ? 'امسح الكود لفتح خرائط جوجل على موبايلك' : 'Scan to open Google Maps on your phone';
    const svg = `
      <svg class="cm-svg" viewBox="0 0 400 232" role="img" aria-label="${escapeHtml(isAr ? 'خريطة المبنى الرئيسي' : 'MSA main building map')}">
        <circle cx="${g.hall[0]}" cy="${g.hall[1]}" r="16" class="cm-hall"/>
        ${frame}
        ${ssbSvg}
        ${wings}
        ${routeSvg}
        ${entrances}
        <text x="110" y="226" class="cm-side">${escapeHtml(sciLabel)}</text>
        <text x="290" y="226" class="cm-side">${escapeHtml(artsLabel)}</text>
      </svg>`;
    const qr = map.qr
      ? `<figure class="cm-qr"><img src="${escapeHtml(map.qr)}" alt="${escapeHtml(qrCaption)}" width="96" height="96" onerror="this.parentNode.remove()"><figcaption class="caption-5 text-muted">${escapeHtml(qrCaption)}</figcaption></figure>`
      : '';
    return `<div class="campus-map-card">
      <div class="cm-map">${svg}${detail ? `<p class="caption-3 cm-detail">${escapeHtml(detail)}</p>` : ''}</div>
      ${qr}
    </div>`;
  }

  /* ---------- Avatar Conversation & Local RAG Query ---------- */
  function appendChatBubble(role, text, matches = [], gateOptions = [], ragTrace = null, suggestedQuestions = [], campusMap = null) {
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
        ? `<span class="chat-bubble-avatar" aria-hidden="true">
            <svg width="20" height="20" viewBox="40 30 160 180" fill="none"><rect x="48" y="74" width="144" height="122" rx="54" fill="#F4F1EA"/><rect x="66" y="96" width="108" height="78" rx="36" fill="#042B49"/><ellipse cx="98" cy="128" rx="11" ry="14" fill="#8ACB7C"/><ellipse cx="142" cy="128" rx="11" ry="14" fill="#8ACB7C"/><path d="M108 154C114 160 126 160 132 154" stroke="#FFB606" stroke-width="6" stroke-linecap="round"/><path d="M120 36L182 58L120 80L58 58Z" fill="#549648"/><rect x="90" y="66" width="60" height="18" rx="6" fill="#549648"/></svg>
          </span>`
        : '';

    row.innerHTML = `
      ${avatarIconHtml}
      <div class="chat-bubble ${role === 'student' ? 'is-student' : 'is-avatar'}">
        <span class="caption-3 text-muted">${escapeHtml(sender)}</span>
        <p class="body-5" style="white-space: pre-wrap;">${escapeHtml(text)}</p>
        ${role === 'avatar' ? renderCampusMap(campusMap) : ''}
        ${gateButtonsHtml}
        ${followupsHtml}
        ${sourcesHtml}
        ${traceHtml}
      </div>
    `;
    els.avatarChatFeed.appendChild(row);
    els.avatarChatFeed.scrollTop = els.avatarChatFeed.scrollHeight;
  }

  async function askAvatar(question, explicitGate = '', explicitTarget = '') {
    const cleanQ = (question || '').trim();
    if (!cleanQ) return;
    stopSpeaking();
    appendChatBubble('student', cleanQ);
    setAvatarState('thinking');
    if (els.avatarLiveTranscript) {
      els.avatarLiveTranscript.textContent = cleanQ;
    }

    const targetToSend = explicitTarget || state.pendingTarget || '';

    // Streamed answer: LLM sentences arrive as soon as they pass the checks, so Jarvis
    // starts talking after the first sentence instead of after the whole answer.
    const wantsVoice = !state.muted && (!els.ttsAutoSpeak || els.ttsAutoSpeak.checked)
      && (!els.ttsEngine || els.ttsEngine.value === 'server');
    const rate = els.ttsRate ? Number(els.ttsRate.value) || 1.0 : 1.0;
    let speechQ = null;
    let streamed = false; // true once a real answer sentence was queued
    let gotReply = false;
    // Prepared answers arrive in ~0.2 s. When the LLM is needed, nothing may be ready for
    // 1-3 s, so after 0.7 s Jarvis says a short cached "One moment." and the answer follows.
    const hasArabicChars = /[؀-ۿ]/.test(cleanQ);
    const hasEnglishWords = /[A-Za-z]{3,}/.test(cleanQ.replace(/\b(?:SSB|MSA|[A-Za-z]\s*[-#]?\s*\d{3})\b/gi, ''));
    const qIsArabic = hasArabicChars || (state.lang === 'ar' && !hasEnglishWords);
    const thinkingTimer = wantsVoice ? setTimeout(() => {
      if (gotReply || speechQ) return;
      stopSpeaking();
      speechQ = createSpeechQueue(qIsArabic, rate);
      speechQ.add(qIsArabic ? 'لحظة واحدة.' : 'One moment.');
    }, 700) : null;

    try {
      const edgeModel = document.body.getAttribute('data-edge-model') || '';
      const selectedModel = els.ollamaModel ? els.ollamaModel.value : edgeModel;
      const useOllama = selectedModel !== 'rag_only';
      const res = await fetch('/api/ask_stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: cleanQ,
          lang: state.lang || '',
          use_ollama: useOllama,
          ollama_model: useOllama ? selectedModel : '',
          entry_gate: explicitGate || '',
          pending_target: targetToSend,
        }),
      });
      if (!res.ok || !res.body) {
        clearTimeout(thinkingTimer);
        gotReply = true;
        if (speechQ) stopSpeaking();
        const err = await res.json().catch(() => ({}));
        setAvatarState('idle');
        appendChatBubble('avatar', err.error || 'Could not process this question.');
        return;
      }

      let data = null;
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      for (;;) {
        const { value, done } = await reader.read();
        if (value) buf += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf('\n')) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line) continue;
          const ev = JSON.parse(line);
          if (ev.type === 'sentence' && wantsVoice) {
            gotReply = true;
            clearTimeout(thinkingTimer);
            if (!speechQ) {
              stopSpeaking();
              speechQ = createSpeechQueue(isArabicText(ev.text), rate);
            }
            streamed = true;
            speechQ.add(ev.text);
          } else if (ev.type === 'final') {
            gotReply = true;
            clearTimeout(thinkingTimer);
            data = ev;
          }
        }
        if (done) break;
      }
      if (!data || data.error) {
        if (speechQ) stopSpeaking();
        setAvatarState('idle');
        appendChatBubble('avatar', (data && data.error) || 'Could not process this question.');
        return;
      }
      if (speechQ && streamed && data.retract) {
        stopSpeaking(); // a later check rejected what was being said; say the final answer instead
        speechQ = null;
      }
      if (speechQ && !streamed) {
        // Only "One moment." was queued: the answer follows it in the same queue (no cut-off).
        const ans = data.spoken_answer || summarizeForSpeech(data.answer || '', isArabicText(data.answer || ''));
        if (ans && isArabicText(ans) === qIsArabic) {
          speechQ.add(ans);
          streamed = true;
        } else {
          // Answer in the other language (other voice): let "One moment." finish, then speak it.
          speechQ.close();
          await speechQ.done;
          speechQ = null;
        }
      }

      const answer = data.answer || '';
      const spokenText = data.spoken_answer || summarizeForSpeech(answer, isArabicText(answer));
      state.lastAnswer = spokenText || answer;
      state.pendingTarget = (data.needs_gate || (data.pending_target || '').startsWith('MSA_TOP_FAQ:'))
        ? (data.pending_target || '')
        : '';
      let followups = Array.isArray(data.suggested_questions) ? data.suggested_questions : [];
      const hasInteractiveOptions = Array.isArray(data.gate_options) && data.gate_options.length > 0;
      if (!followups.length && !data.needs_gate && !hasInteractiveOptions) {
        const isArAns = isArabicText(answer || cleanQ);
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
      appendChatBubble('avatar', answer, data.matches || [], data.gate_options || [], data.rag_trace || null, followups, data.campus_map || null);

      if (els.avatarLatencyBadge) {
        els.avatarLatencyBadge.textContent = `${data.latency_ms} ms · ${data.mode}`;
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
      if (speechQ) {
        speechQ.close(); // already speaking the streamed sentences
        await speechQ.done;
      } else if (shouldAutoSpeak && spokenText) {
        await speakText(spokenText);
      } else {
        setAvatarState('idle');
      }
    } catch (_err) {
      clearTimeout(thinkingTimer);
      gotReply = true;
      if (speechQ) stopSpeaking();
      setAvatarState('idle');
      appendChatBubble('avatar', 'Could not reach the local Flask server. Verify app.py is running.');
    }
  }

  /* ---------- Voice-to-Text (Speech Recognition) ---------- */
  function resolveSpeechLang() {
    const selected = els.sttLang ? els.sttLang.value : 'auto';
    if (selected && selected !== 'auto') return selected;
    return state.lang === 'ar' ? 'ar-EG' : 'en-US';
  }

  /* 100% offline Speech-to-Text: record locally -> 16 kHz WAV -> Flask /api/stt -> Whisper.cpp.
     (The browser's built-in SpeechRecognition is NOT used because Chrome sends that audio to Google.)
     Includes a simple energy-based Voice Activity Detector (VAD): recording stops automatically
     ~1.2 s after the student stops talking, or after 15 s max. */
  // silenceMs: 950 ms gives enough room for natural pauses like "فين قاعة ... C111" without
  // cutting off the room code, while keeping response snappy; threshold 0.012 catches softer voices.
  const VAD = { threshold: 0.012, silenceMs: 950, noSpeechMs: 6500, maxMs: 15000 };

  function encodeWav16k(float32Chunks, inputRate) {
    const total = float32Chunks.reduce((n, c) => n + c.length, 0);
    const merged = new Float32Array(total);
    let off = 0;
    float32Chunks.forEach((c) => { merged.set(c, off); off += c.length; });
    const ratio = inputRate / 16000;
    const outLen = Math.floor(merged.length / ratio);
    const mono = new Float32Array(outLen);
    let mean = 0;
    for (let i = 0; i < outLen; i += 1) {
      // simple averaging downsampler (acts as a low-pass anti-aliasing filter)
      const start = Math.floor(i * ratio);
      const end = Math.min(merged.length, Math.floor((i + 1) * ratio));
      let sum = 0;
      for (let j = start; j < end; j += 1) sum += merged[j];
      const v = sum / Math.max(1, end - start);
      mono[i] = v;
      mean += v;
    }
    if (outLen > 0) {
      mean /= outLen;
      for (let i = 0; i < outLen; i += 1) mono[i] -= mean;
    }

    // Trim long leading/trailing silence (keep 180 ms before speech and 220 ms after)
    // so Whisper doesn't waste encoder frames or hallucinate on empty mic padding.
    let trimStart = 0;
    let trimEnd = outLen;
    const frameSize = 320; // 20 ms at 16 kHz
    let firstActive = -1;
    let lastActive = -1;
    for (let pos = 0; pos + frameSize <= outLen; pos += frameSize) {
      let sq = 0;
      for (let j = 0; j < frameSize; j += 1) {
        const s = mono[pos + j];
        sq += s * s;
      }
      if (Math.sqrt(sq / frameSize) > 0.008) {
        if (firstActive === -1) firstActive = pos;
        lastActive = pos + frameSize;
      }
    }
    if (firstActive !== -1 && lastActive > firstActive) {
      trimStart = Math.max(0, firstActive - 2880);   // 180 ms lead-in
      trimEnd = Math.min(outLen, lastActive + 3520); // 220 ms tail
    }
    const trimmed = mono.subarray(trimStart, trimEnd);

    // Gentle peak normalization for softer mics (capped at 3.5x so background hiss isn't boosted)
    let peak = 0;
    for (let i = 0; i < trimmed.length; i += 1) {
      const a = Math.abs(trimmed[i]);
      if (a > peak) peak = a;
    }
    const gain = peak > 0.03 && peak < 0.65 ? Math.min(3.5, 0.80 / peak) : 1.0;

    const pcm = new Int16Array(trimmed.length);
    for (let i = 0; i < trimmed.length; i += 1) {
      const s = Math.max(-1, Math.min(1, trimmed[i] * gain));
      pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    const buf = new ArrayBuffer(44 + pcm.length * 2);
    const v = new DataView(buf);
    const str = (o, s) => { for (let i = 0; i < s.length; i += 1) v.setUint8(o + i, s.charCodeAt(i)); };
    str(0, 'RIFF'); v.setUint32(4, 36 + pcm.length * 2, true); str(8, 'WAVE');
    str(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, 16000, true); v.setUint32(28, 32000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    str(36, 'data'); v.setUint32(40, pcm.length * 2, true);
    new Int16Array(buf, 44).set(pcm);
    return new Blob([buf], { type: 'audio/wav' });
  }

  function resetMicUi() {
    state.listening = false;
    if (els.avatarMicBtn) els.avatarMicBtn.classList.remove('is-active');
    if (els.avatarMicLabel) els.avatarMicLabel.textContent = dict().avatarMicStart;
  }

  async function finishRecording(rec, hadSpeech) {
    if (!rec || rec.finished) return;
    rec.finished = true;
    try { rec.processor.disconnect(); rec.source.disconnect(); } catch (_e) { /* noop */ }
    rec.stream.getTracks().forEach((tr) => tr.stop());
    const inputRate = rec.ctx.sampleRate;
    rec.ctx.close();
    state.recognition = null;
    resetMicUi();

    if (!hadSpeech) {
      if (els.avatarLiveTranscript) els.avatarLiveTranscript.textContent = dict().avatarMicHint;
      setAvatarState('idle');
      return;
    }
    setAvatarState('thinking');
    if (els.avatarLiveTranscript) {
      els.avatarLiveTranscript.textContent = state.lang === 'ar' ? 'جارٍ التعرف على الصوت محلياً (Whisper.cpp)…' : 'Transcribing locally with Whisper.cpp…';
    }
    try {
      const form = new FormData();
      form.append('audio', encodeWav16k(rec.chunks, inputRate), 'question.wav');
      const lang = resolveSpeechLang().slice(0, 2);
      const res = await fetch(`/api/stt?lang=${encodeURIComponent(lang)}`, { method: 'POST', body: form });
      const data = await res.json();
      const query = (data.text || '').trim();
      if (!res.ok || !query) {
        if (els.avatarLiveTranscript) {
          els.avatarLiveTranscript.textContent = data.error || (state.lang === 'ar' ? 'لم أسمعك جيداً، حاول مرة أخرى.' : "I didn't catch that. Please try again.");
        }
        setAvatarState('idle');
        return;
      }
      if (els.avatarLiveTranscript) els.avatarLiveTranscript.textContent = `${query}  · ${data.latency_ms} ms STT`;
      askAvatar(query);
    } catch (_err) {
      setAvatarState('idle');
      if (els.avatarLiveTranscript) els.avatarLiveTranscript.textContent = 'Local speech service unreachable.';
    }
  }

  /* ---------- Offline wake word: "Jarvis" ----------
     A light microphone watch runs while the kiosk is idle. When someone speaks, the short clip
     (with a 0.4 s pre-roll so the first syllable is kept) goes to /api/stt?wake=1, which uses the
     fast Whisper tiny model. Small Whisper models spell the name loosely ("Chorvis", "Jafisa",
     "جارفيس"), so the match is fuzzy. "Jarvis, where is C211?" is answered straight away;
     "Jarvis" alone opens the normal listening mode for the question. */
  function levenshtein(a, b) {
    const d = Array.from({ length: a.length + 1 }, (_, i) => [i]);
    for (let j = 1; j <= b.length; j += 1) d[0][j] = j;
    for (let i = 1; i <= a.length; i += 1) {
      for (let j = 1; j <= b.length; j += 1) {
        d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      }
    }
    return d[a.length][b.length];
  }

  function findWakeWord(text) {
    const words = (text || '').split(/\s+/).filter(Boolean);
    const clean = (w) => w.toLowerCase().replace(/[^a-z؀-ۿ]/g, '');
    for (let i = 0; i < words.length && i < 4; i += 1) {
      const w = clean(words[i]);
      const pair = i + 1 < words.length ? w + clean(words[i + 1]) : '';
      const latin = /^(j|ch|dj|g|sh|zh|y)[aeiou]{1,2}r?[vfwb][aeiouy]{1,2}[sz]+[aeo]?$/;
      const arabic = /^(يا)?[جغچ][اى]?ر?[فڤو][يى]?[سص]/;
      if (latin.test(w) || arabic.test(w) || (w.length >= 5 && w.length <= 8 && levenshtein(w, 'jarvis') <= 2)) {
        return { index: i, rest: words.slice(i + 1).join(' ').replace(/^[\s,.!?،]+/, '') };
      }
      if (pair && (latin.test(pair) || levenshtein(pair, 'jarvis') <= 1)) {
        return { index: i, rest: words.slice(i + 2).join(' ').replace(/^[\s,.!?،]+/, '') };
      }
    }
    return null;
  }
  window.__findWakeWord = findWakeWord; // exposed for the browser test harness

  const wake = { enabled: false, rec: null, busy: false };
  const WAKE = { threshold: 0.03, silenceMs: 700, maxMs: 4500, minMs: 300, preRollChunks: 4 };

  function wakeIsPaused() {
    return wake.busy || state.listening || state.avatarState === 'thinking' || state.avatarState === 'speaking';
  }

  async function startWakeWord() {
    if (wake.rec || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return false;
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    } catch (_e) { return false; }
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const source = ctx.createMediaStreamSource(stream);
    const processor = ctx.createScriptProcessor(4096, 1, 1);
    const rec = { ctx, source, processor, stream, ring: [], seg: null, lastVoice: 0 };
    processor.onaudioprocess = (evt) => {
      const data = new Float32Array(evt.inputBuffer.getChannelData(0));
      const now = performance.now();
      if (wakeIsPaused()) { rec.ring = []; rec.seg = null; return; }
      let sum = 0;
      for (let i = 0; i < data.length; i += 1) sum += data[i] * data[i];
      const rms = Math.sqrt(sum / data.length);
      if (!rec.seg) {
        rec.ring.push(data);
        if (rec.ring.length > WAKE.preRollChunks) rec.ring.shift();
        if (rms > WAKE.threshold) { rec.seg = { chunks: rec.ring.slice(), start: now }; rec.lastVoice = now; }
        return;
      }
      rec.seg.chunks.push(data);
      if (rms > WAKE.threshold) rec.lastVoice = now;
      const len = now - rec.seg.start;
      if (now - rec.lastVoice > WAKE.silenceMs || len > WAKE.maxMs) {
        const seg = rec.seg;
        rec.seg = null; rec.ring = [];
        if (len >= WAKE.minMs) checkWakeSegment(seg.chunks, ctx.sampleRate);
      }
    };
    source.connect(processor);
    processor.connect(ctx.destination);
    wake.rec = rec;
    return true;
  }

  function stopWakeWord() {
    if (!wake.rec) return;
    try { wake.rec.processor.disconnect(); wake.rec.source.disconnect(); } catch (_e) { /* noop */ }
    wake.rec.stream.getTracks().forEach((tr) => tr.stop());
    wake.rec.ctx.close();
    wake.rec = null;
  }

  async function checkWakeSegment(chunks, rate) {
    wake.busy = true;
    try {
      const form = new FormData();
      form.append('audio', encodeWav16k(chunks, rate), 'wake.wav');
      const res = await fetch('/api/stt?wake=1', { method: 'POST', body: form });
      const data = await res.json();
      const hit = res.ok ? findWakeWord(data.text || '') : null;
      if (!hit) return;
      if (els.avatarLiveTranscript) els.avatarLiveTranscript.textContent = state.lang === 'ar' ? 'نعم؟ أنا أسمعك…' : 'Yes? I am listening…';
      if (hit.rest.split(/\s+/).filter(Boolean).length >= 3 && !/[؀-ۿ]/.test(hit.rest) && state.lang !== 'ar') {
        askAvatar(hit.rest); // "Jarvis, where is the library?" in one breath
      } else {
        await toggleAvatarMic(); // "Jarvis" alone: listen for the question in the UI language
      }
    } catch (_e) {
      /* wake word is best effort; tapping Speak always works */
    } finally {
      wake.busy = false;
    }
  }

  async function setWakeEnabled(on) {
    wake.enabled = on;
    if (on) wake.enabled = await startWakeWord(); else stopWakeWord();
    try { localStorage.setItem('campus_wake', wake.enabled ? 'on' : 'off'); } catch (_e) { /* noop */ }
    const btn = document.getElementById('wake-toggle');
    if (btn) btn.setAttribute('aria-pressed', String(wake.enabled));
    updateWakeLabel();
  }

  function updateWakeLabel() {
    const label = document.getElementById('wake-toggle-label');
    if (label) label.textContent = state.lang === 'ar' ? (wake.enabled ? 'جارفيس: يعمل' : 'جارفيس: متوقف') : (wake.enabled ? '"Jarvis" on' : '"Jarvis" off');
  }

  const wakeBtn = document.getElementById('wake-toggle');
  if (wakeBtn) {
    wakeBtn.addEventListener('click', () => setWakeEnabled(!wake.enabled));
    let saved = 'on';
    try { saved = localStorage.getItem('campus_wake') || 'on'; } catch (_e) { /* noop */ }
    if (saved === 'on') setTimeout(() => setWakeEnabled(true), 800);
  }

  async function toggleAvatarMic() {
    if (state.listening && state.recognition) {
      finishRecording(state.recognition, state.recognition.hadSpeech);
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      if (els.avatarLiveTranscript) els.avatarLiveTranscript.textContent = dict().errNoSpeech;
      return;
    }
    stopSpeaking();
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (_err) {
      if (els.avatarLiveTranscript) els.avatarLiveTranscript.textContent = dict().errNoSpeech;
      return;
    }
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const source = ctx.createMediaStreamSource(stream);
    const processor = ctx.createScriptProcessor(4096, 1, 1);
    const rec = { ctx, source, processor, stream, chunks: [], hadSpeech: false, finished: false };
    const startedAt = performance.now();
    let lastVoiceAt = startedAt;

    processor.onaudioprocess = (evt) => {
      if (rec.finished) return;
      const data = evt.inputBuffer.getChannelData(0);
      rec.chunks.push(new Float32Array(data));
      let sumSq = 0;
      for (let i = 0; i < data.length; i += 1) sumSq += data[i] * data[i];
      const rms = Math.sqrt(sumSq / data.length);
      const now = performance.now();
      if (rms > VAD.threshold) { rec.hadSpeech = true; lastVoiceAt = now; }
      setVoiceLevel(rms * 10);
      if (els.avatarLiveTranscript && rec.hadSpeech) {
        const bars = '▮'.repeat(Math.min(12, Math.round(rms * 120)));
        els.avatarLiveTranscript.textContent = `${state.lang === 'ar' ? 'أستمع…' : 'Listening…'} ${bars}`;
      }
      const silentFor = now - lastVoiceAt;
      if ((rec.hadSpeech && silentFor > VAD.silenceMs) || now - startedAt > VAD.maxMs) {
        finishRecording(rec, rec.hadSpeech);
      } else if (!rec.hadSpeech && now - startedAt > VAD.noSpeechMs) {
        finishRecording(rec, false);
      }
    };
    source.connect(processor);
    processor.connect(ctx.destination);

    state.recognition = rec;
    state.listening = true;
    setAvatarState('listening');
    if (els.avatarMicBtn) els.avatarMicBtn.classList.add('is-active');
    if (els.avatarMicLabel) els.avatarMicLabel.textContent = dict().avatarMicStop;
    if (els.avatarLiveTranscript) els.avatarLiveTranscript.textContent = state.lang === 'ar' ? 'تكلّم الآن…' : 'Speak now…';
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
          lang: state.lang || '',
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
    if (els.avatarMicBtn) els.avatarMicBtn.addEventListener('click', toggleAvatarMic);
    if (els.avatarSpeakBtn) els.avatarSpeakBtn.addEventListener('click', () => speakText(state.lastAnswer, true));
    if (els.avatarStopBtn) els.avatarStopBtn.addEventListener('click', stopSpeaking);
    if (els.avatarStage) {
      els.avatarStage.addEventListener('click', () => {
        if (state.avatarState === 'speaking') stopSpeaking();
      });
    }
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && state.avatarState === 'speaking') stopSpeaking();
    });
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
        if (prompt) {
          state.pendingTarget = '';
          askAvatar(prompt);
        }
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
          if (query) {
            state.pendingTarget = '';
            askAvatar(query);
          }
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
