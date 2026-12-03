(() => {
  const PP = window.PhosphorPitch || (window.PhosphorPitch = {});
  const C = PP.constants;
  const M = PP.math;

  const BALL_SPEED_NORM = 60;
  const DIAG = Math.hypot(C.FIELD_WIDTH, C.FIELD_HEIGHT);
  const OBS_SIZE = 64;
  const ACTION_SIZE = 5;

  // Network: 144 -> 256 (tanh) -> 256 (tanh) -> 15 (tanh)
  let w1, b1, w2, b2, w3, b3;
  let ready = false;

  async function init() {
    try {
      const resp = await fetch('./bot_weights.bin');
      const buf = await resp.arrayBuffer();
      const data = new Float32Array(buf);

      let offset = 0;
      function take(n) { const s = data.subarray(offset, offset + n); offset += n; return s; }

      // w1: (256, 144) row-major, b1: (256,)
      w1 = take(256 * 144);
      b1 = take(256);
      w2 = take(256 * 256);
      b2 = take(256);
      w3 = take(15 * 256);
      b3 = take(15);

      ready = true;
      console.log('Neural bot loaded (' + (data.length * 4 / 1024).toFixed(0) + 'KB)');
    } catch (e) {
      console.error('Failed to load neural bot:', e);
    }
  }

  // y = tanh(W @ x + b), W is (out, in) row-major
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
    const h1 = linearTanh(w1, b1, obs, 256, 144);
    const h2 = linearTanh(w2, b2, h1, 256, 256);
    const out = linearTanh(w3, b3, h2, 15, 256);
    return out;
  }

  function relDir(fromX, fromY, toX, toY) {
    const dx = toX - fromX;
    const dy = toY - fromY;
    const dist = Math.hypot(dx, dy);
    if (dist < 0.001) return [0, 0, 0];
    return [dx / dist, dy / dist, Math.min(dist / DIAG, 1.0)];
  }

  function nearest(list, player, n) {
    const sorted = [...list].sort((a, b) =>
      M.dist(player.x, player.y, a.x, a.y) - M.dist(player.x, player.y, b.x, b.y));
    // Pad with dummy zeros if fewer than n
    while (sorted.length < n) sorted.push({ x: player.x, y: player.y, alive: false, hp: 0, vx: 0, vy: 0, invulnTimer: 0 });
    return sorted.slice(0, n);
  }

  function getObs(state, playerId) {
    const player = state.players[playerId];
    const ball = state.ball;
    const team = player.team;
    const enemyTeam = 1 - team;

    const teammates = state.players.filter(p => p.team === team && p.id !== playerId);
    const enemies = state.players.filter(p => p.team === enemyTeam);

    const ownGoal = PP.physics.getGoalCenter(team);
    const enemyGoal = PP.physics.getGoalCenter(enemyTeam);

    if (!player.alive) {
      return new Float32Array(OBS_SIZE);
    }

    let nearestCoverDist = Infinity;
    let nearestCover = { x: C.CENTER_X, y: C.CENTER_Y };
    for (const cover of state.covers) {
      if (!cover.active) continue;
      const d = M.dist(player.x, player.y, cover.x, cover.y);
      if (d < nearestCoverDist) {
        nearestCoverDist = d;
        nearestCover = cover;
      }
    }

    let nearestBulletDist = Infinity;
    let nearestBullet = null;
    for (const bullet of state.bullets) {
      if (bullet.team === team) continue;
      const d = M.dist(player.x, player.y, bullet.x, bullet.y);
      if (d < nearestBulletDist) {
        nearestBulletDist = d;
        nearestBullet = bullet;
      }
    }

    const nbDir = nearestBullet ? relDir(player.x, player.y, nearestBullet.x, nearestBullet.y) : [0, 0, 0];
    const coverDir = relDir(player.x, player.y, nearestCover.x, nearestCover.y);
    const ballDir = relDir(player.x, player.y, ball.x, ball.y);
    const ownGoalDir = relDir(player.x, player.y, ownGoal.x, ownGoal.y);
    const enemyGoalDir = relDir(player.x, player.y, enemyGoal.x, enemyGoal.y);

    return new Float32Array([
      (player.x - C.CENTER_X) / C.CENTER_X,
      (player.y - C.CENTER_Y) / C.CENTER_Y,
      Math.max(-1, Math.min(1, player.vx / C.PLAYER_SPEED)),
      Math.max(-1, Math.min(1, player.vy / C.PLAYER_SPEED)),
      player.hp / C.PLAYER_MAX_HP,
      player.cooldown / C.BULLET_COOLDOWN,
      player.aimX,
      player.aimY,
      player.invulnTimer > 0 ? 1 : 0,
      state.phase === 'play' ? 1 : 0,

      ...ballDir,
      Math.max(-1, Math.min(1, ball.vx / BALL_SPEED_NORM)),
      Math.max(-1, Math.min(1, ball.vy / BALL_SPEED_NORM)),

      ...ownGoalDir,
      ...enemyGoalDir,

      ...nearest(teammates, player, 4).flatMap(t => relDir(player.x, player.y, t.x, t.y)),

      ...nearest(enemies, player, 5).flatMap(e => [
        ...relDir(player.x, player.y, e.x, e.y),
        e.alive ? e.hp / C.PLAYER_MAX_HP : 0,
        e.invulnTimer > 0 ? 1 : 0,
      ]),

      ...nbDir,
      ...coverDir,
    ]);
  }

  // ── Instinct layer (must match game_env.js exactly) ──────────
  let frameCount = 0;
  const MAX_TURN_RATE = 8 * (Math.PI / 180);
  const REVERSE_THRESHOLD = 120 * (Math.PI / 180);
  const REVERSE_COOLDOWN = 30;
  const prevMoveAngles = {};
  const prevAimAngles = {};
  const reverseCooldowns = {};
  const MAX_AIM_RATE = 12 * (Math.PI / 180);

  function smoothAngle(prevAngle, targetAngle, maxDelta) {
    let delta = targetAngle - prevAngle;
    while (delta > Math.PI) delta -= 2 * Math.PI;
    while (delta < -Math.PI) delta += 2 * Math.PI;
    if (Math.abs(delta) <= maxDelta) return targetAngle;
    return prevAngle + Math.sign(delta) * maxDelta;
  }

  function applyInstincts(cmd, state, playerId) {
    const player = state.players[playerId];
    if (!player.alive || state.phase !== 'play') return cmd;

    const ball = state.ball;
    const team = player.team;
    const enemyTeam = 1 - team;
    const enemies = state.players.filter(p => p.team === enemyTeam);
    const teammates = state.players.filter(p => p.team === team && p.id !== playerId);
    const attackDir = PP.physics.getAttackDirection(team);

    let { moveX, moveY, aimX, aimY, fire } = cmd;

    // 1. Aim assist — snap to nearest target in NN's aim cone
    if (fire) {
      const rawAngle = Math.atan2(aimY, aimX);
      const CONE = Math.PI * 0.6;
      let bestTarget = null;
      let bestScore = -Infinity;

      const bDx = ball.x - player.x;
      const bDy = ball.y - player.y;
      const bDist = Math.hypot(bDx, bDy);
      if (bDist > 1) {
        const bAngle = Math.atan2(bDy, bDx);
        let bDelta = bAngle - rawAngle;
        while (bDelta > Math.PI) bDelta -= 2 * Math.PI;
        while (bDelta < -Math.PI) bDelta += 2 * Math.PI;
        if (Math.abs(bDelta) < CONE) {
          const score = (1 - Math.abs(bDelta) / CONE) * (1 - Math.min(bDist / 600, 1)) * 1.2;
          if (score > bestScore) { bestScore = score; bestTarget = { x: ball.x + ball.vx * 0.02, y: ball.y + ball.vy * 0.02 }; }
        }
      }

      for (const e of enemies) {
        if (!e.alive || e.invulnTimer > 0) continue;
        const eDx = e.x - player.x;
        const eDy = e.y - player.y;
        const eDist = Math.hypot(eDx, eDy);
        if (eDist < 1 || eDist > 500) continue;
        const eAngle = Math.atan2(eDy, eDx);
        let eDelta = eAngle - rawAngle;
        while (eDelta > Math.PI) eDelta -= 2 * Math.PI;
        while (eDelta < -Math.PI) eDelta += 2 * Math.PI;
        if (Math.abs(eDelta) < CONE) {
          const lead = eDist / C.BULLET_SPEED;
          const score = (1 - Math.abs(eDelta) / CONE) * (1 - eDist / 500);
          if (score > bestScore) { bestScore = score; bestTarget = { x: e.x + e.vx * lead, y: e.y + e.vy * lead }; }
        }
      }

      if (bestTarget) {
        const dx = bestTarget.x - player.x;
        const dy = bestTarget.y - player.y;
        const len = Math.hypot(dx, dy);
        if (len > 0.001) { aimX = dx / len; aimY = dy / len; }
      }
    }

    // Smooth aim — no flicking between targets
    const targetAimAngle = Math.atan2(aimY, aimX);
    const prevAim = prevAimAngles[playerId];
    if (prevAim !== undefined) {
      const smoothedAim = smoothAngle(prevAim, targetAimAngle, MAX_AIM_RATE);
      aimX = Math.cos(smoothedAim);
      aimY = Math.sin(smoothedAim);
      prevAimAngles[playerId] = smoothedAim;
    } else {
      prevAimAngles[playerId] = targetAimAngle;
    }

    // 2. Bullet dodge
    for (const bullet of state.bullets) {
      if (bullet.team === team) continue;
      const dx = bullet.x - player.x;
      const dy = bullet.y - player.y;
      const dist = Math.hypot(dx, dy);
      if (dist > 150 || dist < 1) continue;
      const bLen = Math.hypot(bullet.vx, bullet.vy);
      if (bLen < 1) continue;
      const bDirX = bullet.vx / bLen, bDirY = bullet.vy / bLen;
      const tpLen = Math.hypot(-dx, -dy);
      const tpX = -dx / tpLen, tpY = -dy / tpLen;
      const approach = bDirX * tpX + bDirY * tpY;
      if (approach < 0.5) continue;
      const perpX = -bDirY, perpY = bDirX;
      const sideSign = (moveX * perpX + moveY * perpY) >= 0 ? 1 : -1;
      const urgency = 0.5 * (1 - dist / 150) * approach;
      moveX += perpX * sideSign * urgency;
      moveY += perpY * sideSign * urgency;
    }

    // 3. Teammate spacing
    for (const t of teammates) {
      if (!t.alive) continue;
      const dx = player.x - t.x;
      const dy = player.y - t.y;
      const dist = Math.hypot(dx, dy);
      if (dist < 80 && dist > 1) {
        const push = 0.3 * (1 - dist / 80);
        moveX += (dx / dist) * push;
        moveY += (dy / dist) * push;
      }
    }

    // 4. Kickoff contest
    if (frameCount < 120) {
      const toBallX = ball.x - player.x;
      const toBallY = ball.y - player.y;
      const toBallDist = Math.hypot(toBallX, toBallY);
      if (toBallDist > 1) {
        moveX += 0.4 * toBallX / toBallDist;
        moveY += 0.4 * toBallY / toBallDist;
      }
    }

    // 5. Defensive ball save
    const ownGoal = PP.physics.getGoalCenter(team);
    const ballToGoal = M.dist(ball.x, ball.y, ownGoal.x, ownGoal.y);
    const ballMovingToGoal = (ball.vx * -attackDir) > 10;
    const playerToBall = M.dist(player.x, player.y, ball.x, ball.y);
    if (ballToGoal < 350 && ballMovingToGoal && playerToBall < 300) {
      const dx = ball.x - player.x;
      const dy = ball.y - player.y;
      const len = Math.hypot(dx, dy);
      if (len > 1) { aimX = dx / len; aimY = dy / len; fire = true; }
    }

    // Normalize move
    const moveLen = Math.hypot(moveX, moveY);
    if (moveLen > 1) { moveX /= moveLen; moveY /= moveLen; }

    // 6. Turn rate limiting with reverse
    if (reverseCooldowns[playerId] === undefined) reverseCooldowns[playerId] = 0;
    if (reverseCooldowns[playerId] > 0) reverseCooldowns[playerId]--;

    const speed = Math.hypot(moveX, moveY);
    if (speed > 0.1) {
      const targetAngle = Math.atan2(moveY, moveX);
      const prev = prevMoveAngles[playerId];
      if (prev !== undefined) {
        let delta = targetAngle - prev;
        while (delta > Math.PI) delta -= 2 * Math.PI;
        while (delta < -Math.PI) delta += 2 * Math.PI;

        if (Math.abs(delta) > REVERSE_THRESHOLD && reverseCooldowns[playerId] <= 0) {
          prevMoveAngles[playerId] = targetAngle;
          reverseCooldowns[playerId] = REVERSE_COOLDOWN;
        } else {
          const smoothed = smoothAngle(prev, targetAngle, MAX_TURN_RATE);
          moveX = Math.cos(smoothed) * speed;
          moveY = Math.sin(smoothed) * speed;
          prevMoveAngles[playerId] = smoothed;
        }
      } else {
        prevMoveAngles[playerId] = targetAngle;
      }
    }

    return { moveX, moveY, aimX, aimY, fire };
  }

  function getNeuralCommands(state, team) {
    if (!ready) return {};
    frameCount++;

    const start = team * 3;
    const playerIds = [start, start + 1, start + 2];

    const obs = new Float32Array(3 * OBS_SIZE);
    for (let i = 0; i < 3; i++) {
      obs.set(getObs(state, playerIds[i]), i * OBS_SIZE);
    }

    const actions = forward(obs);

    const commands = {};
    for (let i = 0; i < 3; i++) {
      const pid = playerIds[i];
      const player = state.players[pid];
      const off = i * ACTION_SIZE;

      if (!player.alive || state.phase !== 'play') {
        commands[pid] = {
          moveX: 0, moveY: 0,
          aimX: player.aimX, aimY: player.aimY,
          fire: false,
        };
      } else {
        const aimX = actions[off + 2];
        const aimY = actions[off + 3];
        const aimLen = Math.hypot(aimX, aimY);

        const raw = {
          moveX: Math.max(-1, Math.min(1, actions[off])),
          moveY: Math.max(-1, Math.min(1, actions[off + 1])),
          aimX: aimLen > 0.001 ? aimX / aimLen : player.aimX,
          aimY: aimLen > 0.001 ? aimY / aimLen : player.aimY,
          fire: actions[off + 4] > 0,
        };
        commands[pid] = applyInstincts(raw, state, pid);
      }
    }

    return commands;
  }

  PP.neuralBot = { init, getNeuralCommands, isReady: () => ready, getObs };
})();
