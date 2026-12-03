(() => {
  const PP = window.PhosphorPitch || (window.PhosphorPitch = {});
  const C = PP.constants;
  const OBS_SIZE = 48;
  const ACTION_SIZE = 5;

  // Clone network: 48 -> 128 (tanh) -> 128 (tanh) -> 5 (tanh)
  let cw1, cb1, cw2, cb2, cw3, cb3;
  let ready = false;
  let blendAlpha = 0; // 0=pure clone, 1=pure RL

  async function init() {
    try {
      const resp = await fetch('./clone_weights.bin');
      if (!resp.ok) { console.log('No clone weights found'); return; }
      const buf = await resp.arrayBuffer();
      const data = new Float32Array(buf);

      let offset = 0;
      function take(n) { const s = data.subarray(offset, offset + n); offset += n; return s; }

      // Clone architecture: 48->128->128->5
      cw1 = take(128 * 48); cb1 = take(128);
      cw2 = take(128 * 128); cb2 = take(128);
      cw3 = take(5 * 128); cb3 = take(5);

      ready = true;
      console.log('Clone bot loaded (' + (data.length * 4 / 1024).toFixed(0) + 'KB)');

      // Check for blend config
      try {
        const cfg = await fetch('./blend_config.json');
        if (cfg.ok) {
          const config = await cfg.json();
          blendAlpha = config.blend_alpha || 0;
          console.log('Blend alpha:', blendAlpha);
        }
      } catch (e) {}
    } catch (e) {
      console.log('Clone bot not available:', e.message);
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
    const h1 = linearTanh(cw1, cb1, obs, 128, 48);
    const h2 = linearTanh(cw2, cb2, h1, 128, 128);
    return linearTanh(cw3, cb3, h2, 5, 128);
  }

  function getCloneCommand(state, playerId) {
    if (!ready) return null;
    if (!PP.neuralBot) return null;

    const player = state.players[playerId];
    if (!player.alive || state.phase !== 'play') {
      return { moveX: 0, moveY: 0, aimX: player.aimX, aimY: player.aimY, fire: false };
    }

    const obs = PP.neuralBot.getObs(state, playerId);
    const cloneActions = forward(obs);

    let moveX = cloneActions[0];
    let moveY = cloneActions[1];
    let aimX = cloneActions[2];
    let aimY = cloneActions[3];
    let fire = cloneActions[4];

    // Blend with RL bot if configured
    if (blendAlpha > 0 && PP.neuralBot.isReady()) {
      // Get RL action for this player's team
      const team = player.team;
      const teamStart = team * 3;
      const playerIdx = playerId - teamStart;
      // Run full RL inference for team, extract this player's slice
      const rlCommands = PP.neuralBot.getNeuralCommands(state, team);
      const rlCmd = rlCommands[playerId];
      if (rlCmd) {
        const a = blendAlpha;
        moveX = (1 - a) * moveX + a * rlCmd.moveX;
        moveY = (1 - a) * moveY + a * rlCmd.moveY;
        aimX = (1 - a) * aimX + a * rlCmd.aimX;
        aimY = (1 - a) * aimY + a * rlCmd.aimY;
        fire = (1 - a) * fire + a * (rlCmd.fire ? 1 : 0);
      }
    }

    const aimLen = Math.hypot(aimX, aimY);
    return {
      moveX: Math.max(-1, Math.min(1, moveX)),
      moveY: Math.max(-1, Math.min(1, moveY)),
      aimX: aimLen > 0.001 ? aimX / aimLen : player.aimX,
      aimY: aimLen > 0.001 ? aimY / aimLen : player.aimY,
      fire: fire > 0,
    };
  }

  PP.cloneBot = { init, getCloneCommand, isReady: () => ready };
})();
