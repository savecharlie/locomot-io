(() => {
  const PP = window.PhosphorPitch || (window.PhosphorPitch = {});

  const SOUNDS = {
    throw:          { src: './audio/throw.wav',          volume: 0.35, pool: 4 },
    hit_player:     { src: './audio/hit_player.wav',     volume: 0.25, pool: 3 },
    damage:         { src: './audio/damage.wav',         volume: 0.3,  pool: 2 },
    teammate_death: { src: './audio/teammate_death.wav', volume: 0.3,  pool: 1 },
    enemy_death:    { src: './audio/enemy_death.wav',    volume: 0.35, pool: 1 },
    goal_scored:    { src: './audio/goal_scored.mp3',    volume: 0.7,  pool: 1 },
    goal_against:   { src: './audio/goal_against.wav',   volume: 0.5,  pool: 1 },
    goal_prehit:    { src: './audio/goal_prehit.wav',    volume: 0.4,  pool: 1 },
    shield_up:      { src: './audio/shield_up.wav',      volume: 0.5,  pool: 1 },
    shield_expired: { src: './audio/shield_expired.wav', volume: 0.35, pool: 1 },
    heal_tick:      { src: './audio/heal_tick.wav',      volume: 0.15, pool: 2 },
    respawn:        { src: './audio/respawn.wav',        volume: 0.4,  pool: 2 },
    cover_spawn:    { src: './audio/cover_spawn.wav',    volume: 0.3,  pool: 1 },
    cover_break:    { src: './audio/cover_break.mp3',    volume: 0.45, pool: 2 },
    collision:      { src: './audio/collision.wav',      volume: 0.2,  pool: 3 },
    surface_contact:{ src: './audio/surface_contact.wav',volume: 0.15, pool: 3 },
    countdown_tick: { src: './audio/countdown_tick.wav', volume: 0.4,  pool: 1 },
    sudden_death:   { src: './audio/sudden_death.wav',   volume: 0.8,  pool: 1 },
    cold_warning:   { src: './audio/cold_warning.mp3',   volume: 0.35, pool: 1 },
    ui_confirm:     { src: './audio/ui_confirm.wav',     volume: 0.3,  pool: 1 },
    pause:          { src: './audio/pause.wav',          volume: 0.3,  pool: 1 },
    reward:         { src: './audio/reward.wav',         volume: 0.45, pool: 1 },
    level_up:       { src: './audio/level_up.wav',       volume: 0.5,  pool: 1 },
    bass_impact:    { src: './audio/bass_impact.wav',    volume: 0.4,  pool: 2 },
  };

  const STORAGE_KEY = 'phosphor_pitch_music';
  const pools = {};
  const music = { element: null, playing: false, enabled: false };

  function init() {
    // Load cached preference
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved !== null) music.enabled = saved === '1';

    for (const [name, config] of Object.entries(SOUNDS)) {
      pools[name] = [];
      for (let i = 0; i < config.pool; i++) {
        const audio = new Audio(config.src);
        audio.volume = config.volume;
        audio.preload = 'auto';
        pools[name].push(audio);
      }
    }

    // Music
    music.element = new Audio('./audio/music_main.mp3');
    music.element.loop = true;
    music.element.volume = 0.25;

    // M key toggles music
    window.addEventListener('keydown', (e) => {
      if (e.code === 'KeyM') toggleMusic();
    });
  }

  function play(name) {
    const pool = pools[name];
    if (!pool) return;
    for (const audio of pool) {
      if (audio.paused || audio.ended) {
        audio.currentTime = 0;
        audio.play().catch(() => {});
        return;
      }
    }
    // All busy — steal the first one
    pool[0].currentTime = 0;
    pool[0].play().catch(() => {});
  }

  function playWithBass(name) {
    play(name);
    play('bass_impact');
  }

  function startMusic() {
    if (!music.enabled) return;
    if (!music.playing && music.element) {
      music.element.play().catch(() => {});
      music.playing = true;
    }
  }

  function stopMusic() {
    if (music.element) {
      music.element.pause();
      music.element.currentTime = 0;
      music.playing = false;
    }
  }

  function toggleMusic() {
    music.enabled = !music.enabled;
    localStorage.setItem(STORAGE_KEY, music.enabled ? '1' : '0');
    if (music.enabled) {
      startMusic();
    } else {
      stopMusic();
    }
    return music.enabled;
  }

  function isMusicEnabled() {
    return music.enabled;
  }

  function setMusicVolume(v) {
    if (music.element) music.element.volume = v;
  }

  // Haptic feedback
  function vibrate(pattern) {
    if (navigator.vibrate) {
      navigator.vibrate(pattern);
    }
  }

  const haptics = {
    throw:         () => vibrate(30),
    hit_player:    () => vibrate([20, 10, 20]),
    damage:        () => vibrate([30, 15, 30]),
    collision:     () => vibrate(40),
    goal_scored:   () => vibrate([50, 30, 50, 30, 80]),
    goal_against:  () => vibrate([80, 40, 80]),
    shield_up:     () => vibrate([10, 10, 10, 10, 10, 10, 20]),
    death:         () => vibrate(200),
    respawn:       () => vibrate([15, 15, 15]),
    sudden_death:  () => vibrate([60, 40, 60, 40, 60]),
    cold_warning:  () => vibrate([8, 8, 8, 8, 8, 8, 8, 8, 8, 8]),
    cover_break:   () => vibrate(50),
  };

  function haptic(event) {
    if (haptics[event]) haptics[event]();
  }

  PP.audio = {
    init,
    play,
    playWithBass,
    startMusic,
    stopMusic,
    toggleMusic,
    isMusicEnabled,
    setMusicVolume,
    haptic,
  };
})();
