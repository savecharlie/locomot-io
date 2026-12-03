(() => {
  const PP = window.PhosphorPitch || (window.PhosphorPitch = {});
  const C = PP.constants;
  const M = PP.math;

  // Commander: picks modes for a team every ACTION_REPEAT ticks.
  // Network: 320 -> 64 (tanh) -> 64 (tanh) -> 25 (logits for 5×5 MultiDiscrete)
  const OBS_SIZE = 64;
  const NUM_PLAYERS = 5;
  const NUM_MODES = 5;
  const ACTION_REPEAT = 60; // 1 decision per second at 60fps

  let w1, b1, w2, b2, w3, b3;
  let ready = false;
  const teamTicks = [0, 0];
  const teamModes = [{}, {}]; // per-team mode assignments

  async function init() {
    try {
      const resp = await fetch('./commander_weights.bin');
      if (!resp.ok) { console.log('No commander weights found'); return; }
      const buf = await resp.arrayBuffer();
      const data = new Float32Array(buf);

      let offset = 0;
      function take(n) { const s = data.subarray(offset, offset + n); offset += n; return s; }

      // w1: (64, 320), b1: (64), w2: (64, 64), b2: (64), w3: (25, 64), b3: (25)
      w1 = take(64 * 320); b1 = take(64);
      w2 = take(64 * 64);  b2 = take(64);
      w3 = take(25 * 64);  b3 = take(25);

      ready = true;
      console.log('Commander loaded (' + (data.length * 4 / 1024).toFixed(0) + 'KB)');
    } catch (e) {
      console.log('Commander not available:', e.message);
    }
  }

  function linearTanh(W, b, x, outSize, inSize) {
    const y = new Float32Array(outSize);
    for (let i = 0; i < outSize; i++) {
      let sum = b[i];
      const rowOff = i * inSize;
      for (let j = 0; j < inSize; j++) {
        sum += W[rowOff + j] * x[j];
      }
      y[i] = Math.tanh(sum);
    }
    return y;
  }

  function forward(obs) {
    const h1 = linearTanh(w1, b1, obs, 64, 320);
    const h2 = linearTanh(w2, b2, h1, 64, 64);
    // Action head: no activation (raw logits)
    const logits = new Float32Array(25);
    for (let i = 0; i < 25; i++) {
      let sum = b3[i];
      const rowOff = i * 64;
      for (let j = 0; j < 64; j++) {
        sum += w3[rowOff + j] * h2[j];
      }
      logits[i] = sum;
    }
    return logits;
  }

  function argmaxSlice(logits, start, count) {
    let best = 0;
    let bestVal = logits[start];
    for (let i = 1; i < count; i++) {
      if (logits[start + i] > bestVal) {
        bestVal = logits[start + i];
        best = i;
      }
    }
    return best;
  }

  function getCommanderCommands(state, team) {
    if (!ready || !PP.neuralBot) return null;

    teamTicks[team]++;
    const currentModes = teamModes[team];
    const ppt = C.PLAYERS_PER_TEAM;
    const teamStart = team * ppt;
    const playerIds = [];
    for (let i = 0; i < ppt; i++) playerIds.push(teamStart + i);

    // Re-evaluate modes every ACTION_REPEAT ticks
    if (teamTicks[team] % ACTION_REPEAT === 1 || Object.keys(currentModes).length === 0) {
      const obs = new Float32Array(NUM_PLAYERS * OBS_SIZE);
      for (let i = 0; i < ppt; i++) {
        obs.set(PP.neuralBot.getObs(state, playerIds[i]), i * OBS_SIZE);
      }

      const logits = forward(obs);

      for (let i = 0; i < ppt; i++) {
        currentModes[playerIds[i]] = argmaxSlice(logits, i * NUM_MODES, NUM_MODES);
      }
    }

    const MODES = PP.botAI.MODES;
    const commands = {};
    const attackSign = PP.physics.getAttackDirection(team);
    const ownGoal = PP.physics.getGoalCenter(team);
    const enemyGoal = PP.physics.getGoalCenter(1 - team);
    const ball = state.ball;
    const goalThreat = team === 0
      ? 1 - M.clamp(ball.x / (C.FIELD_WIDTH * 0.42), 0, 1)
      : M.clamp((ball.x - C.FIELD_WIDTH * 0.58) / (C.FIELD_WIDTH * 0.42), 0, 1);

    for (const pid of playerIds) {
      const player = state.players[pid];
      if (!player.alive || state.phase !== 'play') {
        commands[pid] = { moveX: 0, moveY: 0, aimX: player.aimX, aimY: player.aimY, fire: false };
      } else {
        const modeIdx = currentModes[pid] || 0;
        const mode = player.isGoalie ? 'goalie' : MODES[modeIdx];
        commands[pid] = PP.botAI.buildBotCommandForMode(
          mode, state, player, ownGoal, enemyGoal, attackSign, goalThreat
        );
      }
    }

    return commands;
  }

  PP.commanderBot = { init, getCommanderCommands, isReady: () => ready };
})();
