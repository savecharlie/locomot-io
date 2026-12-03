(() => {
  const PP = window.PhosphorPitch || (window.PhosphorPitch = {});
  const C = PP.constants;

  function init() {
    const canvas = document.getElementById("game");
    const renderer = PP.rendering.createRenderer(canvas);
    const input = PP.input.createInputSystem(canvas);
    const state = PP.physics.createInitialState();
    const audio = PP.audio;

    audio.init();

    // Load bots
    if (PP.neuralBot) PP.neuralBot.init();
    if (PP.cloneBot) PP.cloneBot.init();
    if (PP.commanderBot) PP.commanderBot.init();

    // Start music on first interaction
    let musicStarted = false;
    function ensureMusic() {
      if (!musicStarted) {
        audio.startMusic();
        musicStarted = true;
      }
    }
    canvas.addEventListener('click', ensureMusic, { once: true });
    window.addEventListener('keydown', ensureMusic, { once: true });

    const humanTeam = 0;

    // ── Recording system ────────────────────────────────────────
    const recordBuffer = [];
    let recording = true;

    function saveRecording() {
      if (recordBuffer.length === 0) return;
      const data = JSON.stringify({ frames: recordBuffer.length, data: recordBuffer });
      fetch('/record', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: data,
      }).then(r => r.json()).then(r => {
        console.log(`Saved ${r.frames} frames to ${r.saved}`);
      }).catch(e => console.warn('Record save failed:', e));
      recordBuffer.length = 0;
    }

    let accumulator = 0;
    let lastTime = performance.now();

    function processEvents() {
      const events = PP.physics.drainEvents();
      for (const e of events) {
        switch (e.type) {
          case 'throw':
            audio.play('throw');
            if (e.isHuman) audio.haptic('throw');
            break;
          case 'hit_ball':
            audio.play('collision');
            audio.haptic('collision');
            break;
          case 'hit_player':
            audio.play('hit_player');
            if (e.isHuman) {
              audio.play('damage');
              audio.haptic('damage');
            }
            break;
          case 'kill':
            if (e.team === humanTeam) {
              if (e.isHuman) {
                audio.playWithBass('teammate_death');
                audio.haptic('death');
              } else {
                audio.play('teammate_death');
              }
            } else {
              audio.play('enemy_death');
            }
            break;
          case 'respawn':
            audio.play('respawn');
            if (e.isHuman) audio.haptic('respawn');
            break;
          case 'goal':
            if (e.team === humanTeam) {
              audio.play('goal_prehit');
              setTimeout(() => audio.play('goal_scored'), 150);
              audio.haptic('goal_scored');
            } else {
              audio.playWithBass('goal_against');
              audio.haptic('goal_against');
            }
            break;
          case 'sudden_death':
            audio.play('sudden_death');
            audio.haptic('sudden_death');
            break;
          case 'countdown_tick':
            audio.play('countdown_tick');
            break;
          case 'collision':
            audio.play('collision');
            audio.haptic('collision');
            break;
          case 'cover_spawn':
            audio.play('cover_spawn');
            break;
          case 'cover_break':
            audio.play('cover_break');
            audio.haptic('cover_break');
            break;
          case 'cover_hit':
            audio.play('surface_contact');
            break;
          case 'power_claimed':
            audio.play('reward');
            audio.haptic('goal_scored');
            break;
          case 'ball_charged':
            audio.play('level_up');
            break;
        }
      }
    }

    function frame(now) {
      const deltaSeconds = Math.min(C.MAX_FRAME_TIME, (now - lastTime) / 1000);
      lastTime = now;
      accumulator += deltaSeconds;
      input.update(deltaSeconds);

      if (input.consumeReset()) {
        PP.physics.resetMatch(state);
        audio.play('ui_confirm');
      }

      while (accumulator >= C.FIXED_DT) {
        const commanderReady = PP.commanderBot && PP.commanderBot.isReady();
        const commanderAlly = commanderReady ? PP.commanderBot.getCommanderCommands(state, humanTeam) : null;
        const commanderEnemy = commanderReady ? PP.commanderBot.getCommanderCommands(state, 1 - humanTeam) : null;
        const botCommands = !commanderReady ? PP.botAI.getBotCommands(state) : {};
        const commands = {};
        for (const player of state.players) {
          if (player.isHuman) {
            commands[player.id] = input.getCommand(player);
          } else if (commanderReady && player.team === humanTeam && commanderAlly) {
            commands[player.id] = commanderAlly[player.id];
          } else if (commanderReady && player.team !== humanTeam && commanderEnemy) {
            commands[player.id] = commanderEnemy[player.id];
          } else {
            commands[player.id] = botCommands[player.id]
              || { moveX: 0, moveY: 0, aimX: player.aimX, aimY: player.aimY, fire: false };
          }
        }

        // Record human player's obs + action
        if (recording && state.phase === 'play' && PP.neuralBot) {
          const humanPlayer = state.players.find(p => p.isHuman);
          if (humanPlayer && humanPlayer.alive) {
            const obs = PP.neuralBot.getObs(state, humanPlayer.id);
            const cmd = commands[humanPlayer.id];
            if (obs && cmd) {
              recordBuffer.push({
                o: Array.from(obs),
                a: [cmd.moveX, cmd.moveY, cmd.aimX, cmd.aimY, cmd.fire ? 1 : 0],
              });
            }
          }
        }

        PP.physics.stepGame(state, commands, C.FIXED_DT);
        accumulator -= C.FIXED_DT;
      }

      // Auto-save recording on match end
      if (state.phase === 'finished' && recordBuffer.length > 0) {
        saveRecording();
      }

      processEvents();
      state.cursorPos = input.getCursorPos();
      renderer.draw(state);
      requestAnimationFrame(frame);
    }

    requestAnimationFrame(frame);
  }

  window.addEventListener("load", init);
})();
