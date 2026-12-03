(() => {
  const PP = window.PhosphorPitch || (window.PhosphorPitch = {});
  const C = PP.constants;

  const events = [];
  function emit(type, data) { events.push({ type, ...data }); }
  function drainEvents() { return events.splice(0); }

  const math = {
    clamp(value, min, max) {
      return Math.max(min, Math.min(max, value));
    },

    lerp(a, b, t) {
      return a + (b - a) * t;
    },

    length(x, y) {
      return Math.hypot(x, y);
    },

    normalize(x, y, fallbackX = 0, fallbackY = 0) {
      const length = Math.hypot(x, y);
      if (length < 0.0001) {
        return { x: fallbackX, y: fallbackY };
      }

      return { x: x / length, y: y / length };
    },

    dot(ax, ay, bx, by) {
      return ax * bx + ay * by;
    },

    dist(ax, ay, bx, by) {
      return Math.hypot(bx - ax, by - ay);
    },

    approach(current, target, delta) {
      if (current < target) {
        return Math.min(target, current + delta);
      }
      if (current > target) {
        return Math.max(target, current - delta);
      }
      return target;
    },
  };

  // ── Corner planes ────────────────────────────────────────────────
  // Each corner: { signedDist(x,y), nx, ny } where positive = inside arena
  const S = C.CORNER_INV_SQRT2;
  const corners = [
    { nx:  S, ny:  S, offset: C.CORNER_CUT },  // top-left:     x + y >= CUT
    { nx: -S, ny:  S, offset: C.CORNER_CUT },  // top-right:    (W-x) + y >= CUT
    { nx: -S, ny: -S, offset: C.CORNER_CUT },  // bottom-right: (W-x) + (H-y) >= CUT
    { nx:  S, ny: -S, offset: C.CORNER_CUT },  // bottom-left:  x + (H-y) >= CUT
  ];

  function cornerSignedDist(idx, x, y) {
    switch (idx) {
      case 0: return (x + y - C.CORNER_CUT) * S;
      case 1: return ((C.FIELD_WIDTH - x) + y - C.CORNER_CUT) * S;
      case 2: return ((C.FIELD_WIDTH - x) + (C.FIELD_HEIGHT - y) - C.CORNER_CUT) * S;
      case 3: return (x + (C.FIELD_HEIGHT - y) - C.CORNER_CUT) * S;
    }
    return Infinity;
  }

  function isInCornerTriangle(x, y) {
    for (let i = 0; i < 4; i++) {
      if (cornerSignedDist(i, x, y) < 0) return true;
    }
    return false;
  }

  function confineToCorners(entity, radius, bounce) {
    for (let i = 0; i < 4; i++) {
      const d = cornerSignedDist(i, entity.x, entity.y);
      if (d >= radius) continue;

      const c = corners[i];
      const push = radius - d;
      entity.x += c.nx * push;
      entity.y += c.ny * push;

      const normalVel = math.dot(entity.vx, entity.vy, c.nx, c.ny);
      if (normalVel < 0) {
        entity.vx -= (1 + bounce) * normalVel * c.nx;
        entity.vy -= (1 + bounce) * normalVel * c.ny;
      }
    }
  }

  function pointInArena(x, y) {
    if (x < 0 || x > C.FIELD_WIDTH || y < 0 || y > C.FIELD_HEIGHT) return false;
    return !isInCornerTriangle(x, y);
  }

  // ── Heat map ─────────────────────────────────────────────────────
  const HEAT_COLS = Math.ceil(C.FIELD_WIDTH / C.HEAT_CELL_SIZE);
  const HEAT_ROWS = Math.ceil(C.FIELD_HEIGHT / C.HEAT_CELL_SIZE);

  function createHeatMap() {
    const cells = new Float32Array(HEAT_COLS * HEAT_ROWS);
    return cells;
  }

  function heatIndex(x, y) {
    const col = math.clamp(Math.floor(x / C.HEAT_CELL_SIZE), 0, HEAT_COLS - 1);
    const row = math.clamp(Math.floor(y / C.HEAT_CELL_SIZE), 0, HEAT_ROWS - 1);
    return row * HEAT_COLS + col;
  }

  function addHeat(heat, x, y, amount) {
    const col = Math.floor(x / C.HEAT_CELL_SIZE);
    const row = Math.floor(y / C.HEAT_CELL_SIZE);
    if (col < 0 || col >= HEAT_COLS || row < 0 || row >= HEAT_ROWS) return;
    heat[row * HEAT_COLS + col] += amount;
  }

  function addHeatSpread(heat, x, y, amount) {
    const centerCol = Math.floor(x / C.HEAT_CELL_SIZE);
    const centerRow = Math.floor(y / C.HEAT_CELL_SIZE);
    const r = C.HEAT_SPREAD_RADIUS;
    for (let dr = -r; dr <= r; dr++) {
      for (let dc = -r; dc <= r; dc++) {
        const col = centerCol + dc;
        const row = centerRow + dr;
        if (col < 0 || col >= HEAT_COLS || row < 0 || row >= HEAT_ROWS) continue;
        const dist = Math.sqrt(dr * dr + dc * dc);
        if (dist > r) continue;
        const falloff = 1 - dist / (r + 1);
        heat[row * HEAT_COLS + col] += amount * falloff;
      }
    }
  }

  function decayHeat(heat) {
    for (let i = 0; i < heat.length; i++) {
      heat[i] *= C.HEAT_DECAY;
      if (heat[i] > C.HEAT_MAX) heat[i] = C.HEAT_MAX;
      if (heat[i] < 0.01) heat[i] = 0;
    }
  }

  // ── Entity factories ─────────────────────────────────────────────

  function createPlayer(id, team, slotIndex, isHuman) {
    const spawn = getSpawnPoint(team, slotIndex);
    return {
      id,
      team,
      slotIndex,
      isHuman,
      x: spawn.x,
      y: spawn.y,
      vx: 0,
      vy: 0,
      aimX: team === 0 ? 1 : -1,
      aimY: 0,
      hp: C.PLAYER_MAX_HP,
      cooldown: 0,
      radius: C.PLAYER_RADIUS,
      alive: true,
      respawnTimer: 0,
      invulnTimer: C.PLAYER_INVULN_TIME,
      regenDelay: 0,
      shotFlash: 0,
      hurtFlash: 0,
      ballTouching: false,
      ballTouchCooldown: 0,
      fireRateBoost: 0, // seconds remaining on fire rate buff
      isGoalie: false,
    };
  }

  let nextCoverId = 0;

  function createCover(x, y) {
    return {
      id: nextCoverId++,
      x,
      y,
      size: C.COVER_SIZE,
      height: C.COVER_HEIGHT,
      maxHp: C.COVER_MAX_HP,
      hp: C.COVER_MAX_HP,
      active: true,
      totalDamage: 0,
      hitFlash: 0,
      spawnFlash: 1,
      ballContactCooldown: 0,
    };
  }

  function seedCovers() {
    nextCoverId = 0;
    return [];
  }

  function createInitialState() {
    const players = [];
    let nextId = 0;
    for (let team = 0; team < C.TEAMS; team += 1) {
      for (let slot = 0; slot < C.PLAYERS_PER_TEAM; slot += 1) {
        const centerSlot = Math.floor(C.PLAYERS_PER_TEAM / 2);
        const p = createPlayer(nextId, team, slot, team === 0 && slot === centerSlot);
        if (slot === 0) p.isGoalie = true; // first slot = goalie
        players.push(p);
        nextId += 1;
      }
    }

    const state = {
      time: 0,
      frame: 0,
      phase: "countdown",
      kickoffTimer: C.KICKOFF_COUNTDOWN,
      goalFreezeTimer: 0,
      announcement: { text: "OPENING RUSH", timer: 1.4 },
      timeRemaining: C.MATCH_LENGTH,
      postRegulation: false,
      winner: null,
      score: [0, 0],
      players,
      covers: seedCovers(),
      heat: createHeatMap(),
      heatGrowthTimer: C.HEAT_GROWTH_CHECK_INTERVAL,
      bullets: [],
      particles: [],
      rings: [],
      cameraTrauma: 0,
      screenFlash: 0,
      lastScorer: null,
      humanPlayerId: players.find((player) => player.isHuman).id,
      ball: {
        x: C.CENTER_X,
        y: C.CENTER_Y,
        vx: 0,
        vy: 0,
        radius: C.BALL_RADIUS,
        hitFlash: 0,
        hitEnergy: 0,
        trail: [],
        chargeTimer: 15,
        charged: false,
        grabbed: false,
        grabbedBy: -1,
        puntTimer: 0,
        puntAngle: 0,
        puntSpeed: 3.5, // oscillation speed (rad/s)
        puntReady: false,
      },
    };

    return state;
  }

  function resetMatch(state) {
    nextCoverId = 0;
    const fresh = createInitialState();
    for (const key of Object.keys(state)) {
      delete state[key];
    }
    Object.assign(state, fresh);
  }

  function getGoalCenter(team) {
    return {
      x: team === 0 ? 0 : C.FIELD_WIDTH,
      y: C.CENTER_Y,
    };
  }

  function getAttackDirection(team) {
    return team === 0 ? 1 : -1;
  }

  function getSpawnPoint(team, slotIndex) {
    return {
      x: team === 0 ? C.SPAWN_X_OFFSET : C.FIELD_WIDTH - C.SPAWN_X_OFFSET,
      y: C.CENTER_Y + C.SLOT_Y_OFFSETS[slotIndex],
    };
  }

  function respawnPlayer(player, silent) {
    const spawn = getSpawnPoint(player.team, player.slotIndex);
    player.x = spawn.x;
    player.y = spawn.y;
    player.vx = 0;
    player.vy = 0;
    player.hp = C.PLAYER_MAX_HP;
    player.cooldown = 0;
    player.alive = true;
    player.invulnTimer = C.PLAYER_INVULN_TIME;
    player.regenDelay = 0;
    player.hurtFlash = 0;
    player.shotFlash = 0;
    player.ballTouching = false;
    player.ballTouchCooldown = 0;
    player.aimX = player.team === 0 ? 1 : -1;
    player.aimY = 0;
    if (!silent) emit('respawn', { team: player.team, isHuman: player.isHuman });
  }

  function resetRound(state, announcementText) {
    state.phase = "countdown";
    state.kickoffTimer = C.KICKOFF_COUNTDOWN;
    state.goalFreezeTimer = 0;
    state.announcement = { text: announcementText, timer: 1.35 };
    state.ball.x = C.CENTER_X;
    state.ball.y = C.CENTER_Y;
    state.ball.vx = 0;
    state.ball.vy = 0;
    state.ball.hitFlash = 0;
    state.ball.hitEnergy = 0;
    state.ball.trail = [];
    state.bullets.length = 0;

    for (const player of state.players) {
      respawnPlayer(player, true);
    }
  }

  function applyPhaseTimers(state, dt) {
    if (state.announcement.timer > 0) {
      state.announcement.timer = Math.max(0, state.announcement.timer - dt);
    }

    state.screenFlash = Math.max(0, state.screenFlash - dt * 1.7);
    state.cameraTrauma = Math.max(0, state.cameraTrauma - dt * C.CAMERA_SHAKE_DECAY);
    state.ball.hitFlash = Math.max(0, state.ball.hitFlash - dt * 5);

    for (const player of state.players) {
      player.shotFlash = Math.max(0, player.shotFlash - dt * 7);
      player.hurtFlash = Math.max(0, player.hurtFlash - dt * 5);
      player.cooldown = Math.max(0, player.cooldown - dt);
      player.invulnTimer = Math.max(0, player.invulnTimer - dt);
      player.ballTouchCooldown = Math.max(0, player.ballTouchCooldown - dt);
      player.fireRateBoost = Math.max(0, player.fireRateBoost - dt);
    }

    // Ball charge cycle
    if (state.phase === 'play' && !state.ball.charged) {
      state.ball.chargeTimer -= dt;
      if (state.ball.chargeTimer <= 0) {
        state.ball.charged = true;
        emit('ball_charged');
      }
    }

    if (state.phase === "goal") {
      state.goalFreezeTimer -= dt;
      if (state.goalFreezeTimer <= 0) {
        resetRound(state, "CENTER RESET");
      }
      return false;
    }

    if (state.phase === "countdown") {
      const prevSec = Math.ceil(state.kickoffTimer);
      state.kickoffTimer -= dt;
      const curSec = Math.ceil(state.kickoffTimer);
      if (curSec < prevSec && curSec > 0) emit('countdown_tick');
      if (state.kickoffTimer <= 0) {
        state.phase = "play";
        state.kickoffTimer = 0;
        state.announcement = {
          text: state.postRegulation ? "SUDDEN DEATH" : "PLAY LIVE",
          timer: 0.9,
        };
      }
      return false;
    }

    if (state.phase === "finished") {
      return false;
    }

    return true;
  }

  // ── Main step ────────────────────────────────────────────────────

  function stepGame(state, commands, dt) {
    state.time += dt;
    state.frame += 1;

    const canSimulate = applyPhaseTimers(state, dt);

    updateParticles(state, dt);
    updateBallTrail(state, dt);
    updateCoverTimers(state, dt);
    decayHeat(state.heat);

    if (!canSimulate) {
      return;
    }

    if (!state.postRegulation) {
      state.timeRemaining = Math.max(0, state.timeRemaining - dt);
      if (state.timeRemaining === 0) {
        if (getScoreLead(state) >= C.POST_REGULATION_LEAD) {
          finishMatch(state, getLeadingTeam(state), `${C.TEAM_COLORS[getLeadingTeam(state)].name} WINS`);
          return;
        }

        state.postRegulation = true;
        state.announcement = { text: "SUDDEN DEATH", timer: 1.9 };
        emit('sudden_death');
        addRing(state, C.CENTER_X, C.CENTER_Y, 180, "rgba(255, 246, 180, 0.7)");
        state.screenFlash = 0.35;
        state.cameraTrauma = Math.min(1, state.cameraTrauma + 0.4);
      }
    }

    // Heat: ball presence
    const ballSpeed = math.length(state.ball.vx, state.ball.vy);
    if (ballSpeed > 20) {
      addHeat(state.heat, state.ball.x, state.ball.y, C.HEAT_BALL_PRESENCE * dt * (ballSpeed / 200));
    }

    // Heat: player presence (arena responds to where people play)
    for (const player of state.players) {
      if (player.alive) {
        addHeat(state.heat, player.x, player.y, C.HEAT_PLAYER_PRESENCE);
      }
    }

    // Organic cover growth
    updateCoverGrowth(state, dt);

    const subDt = dt / C.SUBSTEPS;
    for (let substep = 0; substep < C.SUBSTEPS; substep += 1) {
      updatePlayers(state, commands, subDt);
      updateBullets(state, subDt);
      updateBall(state, subDt);
      resolvePlayerCollisions(state);
      resolveCoverCollisions(state);
      resolveBallContacts(state);
      resolveCoverCollisions(state);
      if (checkGoal(state)) {
        return;
      }
    }
  }

  // ── Player ───────────────────────────────────────────────────────

  function updatePlayers(state, commands, dt) {
    const drag = Math.pow(C.PLAYER_DRAG, dt * 60);

    for (const player of state.players) {
      player.ballTouching = false;

      if (!player.alive) {
        player.respawnTimer -= dt;
        if (player.respawnTimer <= 0) {
          respawnPlayer(player);
        }
        continue;
      }

      if (player.regenDelay > 0) {
        player.regenDelay = Math.max(0, player.regenDelay - dt);
      } else if (player.hp < C.PLAYER_MAX_HP) {
        player.hp = Math.min(C.PLAYER_MAX_HP, player.hp + C.PLAYER_REGEN_PER_SEC * dt);
      }

      const command = commands[player.id] || {
        moveX: 0,
        moveY: 0,
        aimX: player.aimX,
        aimY: player.aimY,
        fire: false,
      };

      const aim = math.normalize(command.aimX, command.aimY, player.aimX, player.aimY);
      player.aimX = aim.x;
      player.aimY = aim.y;

      player.vx += command.moveX * C.PLAYER_ACCEL * dt;
      player.vy += command.moveY * C.PLAYER_ACCEL * dt;

      player.vx *= drag;
      player.vy *= drag;

      const speed = math.length(player.vx, player.vy);
      if (speed > C.PLAYER_SPEED) {
        const capped = C.PLAYER_SPEED / speed;
        player.vx *= capped;
        player.vy *= capped;
      }

      player.x += player.vx * dt;
      player.y += player.vy * dt;

      confinePlayer(player);

      if (command.fire && player.cooldown <= 0) {
        fireBullet(state, player);
      }
    }
  }

  function confinePlayer(player) {
    if (player.x - player.radius < 0) {
      player.x = player.radius;
      player.vx = Math.abs(player.vx) + C.PLAYER_WALL_IMPULSE;
    }
    if (player.x + player.radius > C.FIELD_WIDTH) {
      player.x = C.FIELD_WIDTH - player.radius;
      player.vx = -(Math.abs(player.vx) + C.PLAYER_WALL_IMPULSE);
    }
    if (player.y - player.radius < 0) {
      player.y = player.radius;
      player.vy = Math.abs(player.vy) + C.PLAYER_WALL_IMPULSE;
    }
    if (player.y + player.radius > C.FIELD_HEIGHT) {
      player.y = C.FIELD_HEIGHT - player.radius;
      player.vy = -(Math.abs(player.vy) + C.PLAYER_WALL_IMPULSE);
    }
    confineToCorners(player, player.radius, C.PLAYER_WALL_BOUNCE);

    // Goalies allowed in the crease
    if (player.isGoalie) return;
    const creaseTop = C.CENTER_Y - C.GOAL_WIDTH * 0.5 - C.GOAL_CREASE_PAD;
    const creaseBot = C.CENTER_Y + C.GOAL_WIDTH * 0.5 + C.GOAL_CREASE_PAD;
    const r = player.radius;
    const bounce = C.PLAYER_WALL_BOUNCE;

    // Left crease box (0 to CREASE_DEPTH, creaseTop to creaseBot)
    if (player.x - r < C.GOAL_CREASE_DEPTH && player.y + r > creaseTop && player.y - r < creaseBot) {
      // Find smallest push-out direction
      const pushRight = C.GOAL_CREASE_DEPTH - (player.x - r);
      const pushDown = (player.y + r) - creaseTop;
      const pushUp = creaseBot - (player.y - r);
      if (pushRight <= pushDown && pushRight <= pushUp) {
        player.x = C.GOAL_CREASE_DEPTH + r;
        player.vx = Math.abs(player.vx) * bounce;
      } else if (pushDown <= pushUp) {
        player.y = creaseTop - r;
        player.vy = -Math.abs(player.vy) * bounce;
      } else {
        player.y = creaseBot + r;
        player.vy = Math.abs(player.vy) * bounce;
      }
    }
    // Right crease box
    const rightCreaseX = C.FIELD_WIDTH - C.GOAL_CREASE_DEPTH;
    if (player.x + r > rightCreaseX && player.y + r > creaseTop && player.y - r < creaseBot) {
      const pushLeft = (player.x + r) - rightCreaseX;
      const pushDown = (player.y + r) - creaseTop;
      const pushUp = creaseBot - (player.y - r);
      if (pushLeft <= pushDown && pushLeft <= pushUp) {
        player.x = rightCreaseX - r;
        player.vx = -Math.abs(player.vx) * bounce;
      } else if (pushDown <= pushUp) {
        player.y = creaseTop - r;
        player.vy = -Math.abs(player.vy) * bounce;
      } else {
        player.y = creaseBot + r;
        player.vy = Math.abs(player.vy) * bounce;
      }
    }
  }

  // ── Bullets ──────────────────────────────────────────────────────

  function fireBullet(state, player) {
    const spawnX = player.x + player.aimX * (player.radius + 10);
    const spawnY = player.y + player.aimY * (player.radius + 10);
    state.bullets.push({
      ownerId: player.id,
      team: player.team,
      x: spawnX,
      y: spawnY,
      prevX: spawnX,
      prevY: spawnY,
      vx: player.aimX * C.BULLET_SPEED + player.vx * 0.25,
      vy: player.aimY * C.BULLET_SPEED + player.vy * 0.25,
      age: 0,
      distance: 0,
      radius: C.BULLET_RADIUS,
      alive: true,
    });

    player.cooldown = player.fireRateBoost > 0 ? C.BULLET_COOLDOWN * 0.45 : C.BULLET_COOLDOWN;
    player.vx -= player.aimX * C.BULLET_RECOIL;
    player.vy -= player.aimY * C.BULLET_RECOIL;
    player.shotFlash = 1;
    emit('throw', { team: player.team, isHuman: player.isHuman });
    addParticleBurst(
      state,
      spawnX,
      spawnY,
      C.TEAM_COLORS[player.team].primary,
      4,
      90,
      0.2
    );
  }

  function updateBullets(state, dt) {
    const nextBullets = [];

    for (const bullet of state.bullets) {
      if (!bullet.alive) {
        continue;
      }

      bullet.prevX = bullet.x;
      bullet.prevY = bullet.y;
      bullet.x += bullet.vx * dt;
      bullet.y += bullet.vy * dt;
      bullet.age += dt;
      bullet.distance += math.dist(bullet.prevX, bullet.prevY, bullet.x, bullet.y);

      // Heat from bullet travel (flat per substep, not scaled by dt)
      addHeat(state.heat, bullet.x, bullet.y, C.HEAT_BULLET_PASS);

      if (
        bullet.age >= C.BULLET_LIFETIME ||
        !pointInArena(bullet.x, bullet.y)
      ) {
        addParticleBurst(state, bullet.x, bullet.y, "rgba(255,255,255,0.26)", 2, 40, 0.16);
        continue;
      }

      if (hitCoverWithBullet(state, bullet)) {
        continue;
      }

      if (hitBallWithBullet(state, bullet)) {
        continue;
      }

      if (hitPlayerWithBullet(state, bullet)) {
        continue;
      }

      nextBullets.push(bullet);
    }

    // Bullet-bullet collisions (opposing teams only)
    for (let i = 0; i < nextBullets.length; i++) {
      const a = nextBullets[i];
      if (!a.alive) continue;
      for (let j = i + 1; j < nextBullets.length; j++) {
        const b = nextBullets[j];
        if (!b.alive || a.team === b.team) continue;
        const d = math.dist(a.x, a.y, b.x, b.y);
        if (d < a.radius + b.radius + 4) {
          a.alive = false;
          b.alive = false;
          const mx = (a.x + b.x) * 0.5;
          const my = (a.y + b.y) * 0.5;
          addParticleBurst(state, mx, my, "rgba(255,255,255,0.6)", 6, 80, 0.2);
          emit('collision');
        }
      }
    }

    state.bullets = nextBullets.filter(b => b.alive);
  }

  function hitCoverWithBullet(state, bullet) {
    for (const cover of state.covers) {
      if (!cover.active) {
        continue;
      }

      if (!circleHitsCover(cover, bullet.x, bullet.y, bullet.radius)) {
        continue;
      }

      bullet.alive = false;
      cover.totalDamage += C.BULLET_DAMAGE;
      cover.hp = Math.max(0, cover.hp - C.BULLET_DAMAGE);
      cover.hitFlash = 1;
      addHeat(state.heat, bullet.x, bullet.y, C.HEAT_BULLET_HIT);
      addParticleBurst(
        state,
        bullet.x,
        bullet.y,
        "rgba(169, 231, 255, 0.85)",
        6,
        120,
        0.22
      );

      if (cover.hp <= 0) {
        destroyCover(state, cover, bullet);
      } else {
        emit('cover_hit', { hp: cover.hp, maxHp: cover.maxHp });
      }

      return true;
    }

    return false;
  }

  function closestPointOnSegment(ax, ay, bx, by, px, py) {
    const abx = bx - ax;
    const aby = by - ay;
    const denom = abx * abx + aby * aby;
    if (denom <= 0.0001) {
      return { x: ax, y: ay, t: 0 };
    }

    const t = math.clamp(((px - ax) * abx + (py - ay) * aby) / denom, 0, 1);
    return {
      x: ax + abx * t,
      y: ay + aby * t,
      t,
    };
  }

  function hitBallWithBullet(state, bullet) {
    const ball = state.ball;
    const contact = closestPointOnSegment(
      bullet.prevX,
      bullet.prevY,
      bullet.x,
      bullet.y,
      ball.x,
      ball.y
    );
    const distance = math.dist(contact.x, contact.y, ball.x, ball.y);
    if (distance > ball.radius + bullet.radius) {
      return false;
    }

    const shooter = state.players[bullet.ownerId];
    const boosted = shooter && shooter.fireRateBoost > 0;
    const falloff = boosted ? 1.0 : Math.exp(-bullet.distance / C.PROXIMITY_FALLOFF_DISTANCE);
    const elapsed = (C.MATCH_LENGTH - state.timeRemaining) / C.MATCH_LENGTH;
    const urgency = 2 + elapsed * 2 + Math.max(0, -state.timeRemaining) * 0.05;
    const impulse = math.lerp(C.BALL_HIT_IMPULSE_MIN, C.BALL_HIT_IMPULSE_MAX, falloff) * urgency;
    const heal = math.lerp(C.BALL_HIT_HEAL_MIN, C.BALL_HIT_HEAL_MAX, falloff);
    const direction = math.normalize(bullet.vx, bullet.vy, 1, 0);
    ball.vx += (direction.x * impulse) / C.BALL_MASS;
    ball.vy += (direction.y * impulse) / C.BALL_MASS;
    ball.hitFlash = 1;
    ball.hitEnergy = impulse;

    if (shooter && shooter.alive) {
      shooter.hp = Math.min(C.PLAYER_MAX_HP, shooter.hp + heal);
    }

    addHeat(state.heat, ball.x, ball.y, C.HEAT_BULLET_HIT);

    state.cameraTrauma = Math.min(1, state.cameraTrauma + 0.08 + falloff * 0.16);
    state.screenFlash = Math.min(0.65, state.screenFlash + falloff * 0.12);
    emit('hit_ball', { impulse, team: bullet.team, ownerId: bullet.ownerId });
    // ball hit ring removed — clutters the pearl
    addParticleBurst(
      state,
      ball.x,
      ball.y,
      C.TEAM_COLORS[bullet.team].accent,
      8,
      150 + impulse * 0.2,
      0.3
    );
    bullet.alive = false;
    return true;
  }

  function hitPlayerWithBullet(state, bullet) {
    for (const player of state.players) {
      if (!player.alive || player.id === bullet.ownerId) {
        continue;
      }

      const contact = closestPointOnSegment(
        bullet.prevX,
        bullet.prevY,
        bullet.x,
        bullet.y,
        player.x,
        player.y
      );
      const distance = math.dist(contact.x, contact.y, player.x, player.y);
      if (distance > player.radius + bullet.radius) {
        continue;
      }

      addParticleBurst(
        state,
        player.x,
        player.y,
        C.TEAM_COLORS[player.team].primary,
        5,
        95,
        0.24
      );
      bullet.alive = false;

      if (player.team === bullet.team || player.invulnTimer > 0) {
        return true;
      }

      const direction = math.normalize(bullet.vx, bullet.vy, 1, 0);
      player.vx += direction.x * C.PLAYER_HIT_KNOCKBACK;
      player.vy += direction.y * C.PLAYER_HIT_KNOCKBACK;
      player.hp -= C.BULLET_DAMAGE;
      player.regenDelay = C.PLAYER_REGEN_DELAY;
      player.hurtFlash = 1;
      state.cameraTrauma = Math.min(1, state.cameraTrauma + 0.05);
      emit('hit_player', { team: player.team, isHuman: player.isHuman, hp: player.hp });

      if (player.hp <= 0) {
        killPlayer(state, player, bullet.team);
      }

      return true;
    }

    return false;
  }

  function killPlayer(state, player, killerTeam) {
    player.alive = false;
    player.respawnTimer = C.PLAYER_RESPAWN_TIME;
    player.vx = 0;
    player.vy = 0;
    player.hp = 0;
    addHeatSpread(state.heat, player.x, player.y, C.HEAT_KILL);
    emit('kill', { team: player.team, killerTeam, isHuman: player.isHuman });
    addRing(state, player.x, player.y, 40, C.TEAM_COLORS[killerTeam].glow);
    addParticleBurst(
      state,
      player.x,
      player.y,
      C.TEAM_COLORS[killerTeam].accent,
      18,
      210,
      0.48
    );
    state.cameraTrauma = Math.min(1, state.cameraTrauma + 0.18);
  }

  // ── Ball ─────────────────────────────────────────────────────────

  function updateBall(state, dt) {
    const ball = state.ball;
    const drag = Math.pow(C.BALL_DRAG_FRAME, dt * 60);

    ball.x += ball.vx * dt;
    ball.y += ball.vy * dt;
    ball.vx *= drag;
    ball.vy *= drag;

    if (ball.y - ball.radius < 0) {
      ball.y = ball.radius;
      ball.vy = Math.abs(ball.vy) + C.WALL_BOUNCE_IMPULSE;
      emit('collision');
      addParticleBurst(state, ball.x, ball.y, "rgba(255,255,255,0.3)", 4, 80, 0.18);
    }
    if (ball.y + ball.radius > C.FIELD_HEIGHT) {
      ball.y = C.FIELD_HEIGHT - ball.radius;
      ball.vy = -(Math.abs(ball.vy) + C.WALL_BOUNCE_IMPULSE);
      emit('collision');
      addParticleBurst(state, ball.x, ball.y, "rgba(255,255,255,0.3)", 4, 80, 0.18);
    }

    const inGoalMouth =
      Math.abs(ball.y - C.CENTER_Y) <= C.GOAL_WIDTH * 0.5 - ball.radius * 0.2;

    if (!inGoalMouth && ball.x - ball.radius < 0) {
      ball.x = ball.radius;
      ball.vx = Math.abs(ball.vx) + C.WALL_BOUNCE_IMPULSE;
      emit('collision');
      addParticleBurst(state, ball.x, ball.y, "rgba(255,255,255,0.3)", 4, 80, 0.18);
    }

    if (!inGoalMouth && ball.x + ball.radius > C.FIELD_WIDTH) {
      ball.x = C.FIELD_WIDTH - ball.radius;
      ball.vx = -(Math.abs(ball.vx) + C.WALL_BOUNCE_IMPULSE);
      emit('collision');
      addParticleBurst(state, ball.x, ball.y, "rgba(255,255,255,0.3)", 4, 80, 0.18);
    }

    // Corner ramps deflect the ball
    confineToCorners(ball, ball.radius, C.BALL_WALL_DAMP);
  }

  // ── Cover collisions ────────────────────────────────────────────

  function resolveCoverCollisions(state) {
    for (const cover of state.covers) {
      if (!cover.active) {
        continue;
      }

      for (const player of state.players) {
        if (!player.alive) {
          continue;
        }

        resolveCircleAgainstCover(player, player.radius, cover, 0);
      }

      const ballImpact = resolveCircleAgainstCover(state.ball, state.ball.radius, cover, C.COVER_BALL_BOUNCE);
      if (ballImpact && ballImpact.impact > 50 && cover.ballContactCooldown <= 0) {
        cover.ballContactCooldown = 0.1;
        cover.hitFlash = Math.max(cover.hitFlash, 0.45);
        addParticleBurst(
          state,
          state.ball.x - ballImpact.nx * state.ball.radius,
          state.ball.y - ballImpact.ny * state.ball.radius,
          "rgba(242, 248, 255, 0.55)",
          4,
          85,
          0.2
        );
        state.cameraTrauma = Math.min(1, state.cameraTrauma + 0.03);
      }
    }
  }

  function resolvePlayerCollisions(state) {
    for (let i = 0; i < state.players.length; i += 1) {
      const a = state.players[i];
      if (!a.alive) {
        continue;
      }

      for (let j = i + 1; j < state.players.length; j += 1) {
        const b = state.players[j];
        if (!b.alive) {
          continue;
        }

        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const distance = Math.hypot(dx, dy);
        const minDistance = a.radius + b.radius;
        if (distance >= minDistance || distance < 0.0001) {
          continue;
        }

        const nx = dx / distance;
        const ny = dy / distance;
        const overlap = minDistance - distance;
        a.x -= nx * overlap * 0.5;
        a.y -= ny * overlap * 0.5;
        b.x += nx * overlap * 0.5;
        b.y += ny * overlap * 0.5;

        a.vx -= nx * overlap * C.PLAYER_COLLISION_PUSH;
        a.vy -= ny * overlap * C.PLAYER_COLLISION_PUSH;
        b.vx += nx * overlap * C.PLAYER_COLLISION_PUSH;
        b.vy += ny * overlap * C.PLAYER_COLLISION_PUSH;
      }
    }
  }

  function resolveBallContacts(state) {
    const ball = state.ball;

    // Goalie punt — ball is grabbed
    if (ball.grabbed) {
      const goalie = state.players[ball.grabbedBy];
      if (!goalie || !goalie.alive) {
        // Goalie died, release ball
        ball.grabbed = false;
        return;
      }
      // Lock ball to goalie
      const attackDir = math.normalize(goalie.team === 0 ? 1 : -1, 0, 1, 0);
      ball.x = goalie.x + attackDir.x * (goalie.radius + ball.radius + 4);
      ball.y = goalie.y;
      ball.vx = 0;
      ball.vy = 0;

      // Oscillate aim arrow
      ball.puntTimer += C.FIXED_DT;
      ball.puntAngle = Math.sin(ball.puntTimer * ball.puntSpeed) * 0.8; // ±0.8 rad (~45°)

      // Launch after 2 seconds
      if (ball.puntTimer >= 2.0) {
        const baseAngle = Math.atan2(0, goalie.team === 0 ? 1 : -1);
        const launchAngle = baseAngle + ball.puntAngle;
        const launchPower = 500;
        ball.vx = Math.cos(launchAngle) * launchPower;
        ball.vy = Math.sin(launchAngle) * launchPower;
        ball.grabbed = false;
        ball.puntReady = false;
        ball.puntTimer = 0;
        ball.hitFlash = 1;
        emit('throw', { team: goalie.team, isHuman: goalie.isHuman });
      }
      // Turn green in last 0.3s
      ball.puntReady = ball.puntTimer >= 1.7;
      return;
    }

    // Check if goalie can grab a slow ball
    const ballSpeed = Math.hypot(ball.vx, ball.vy);
    if (ballSpeed < 30) {
      for (const player of state.players) {
        if (!player.isGoalie || !player.alive) continue;
        const d = Math.hypot(ball.x - player.x, ball.y - player.y);
        if (d < ball.radius + player.radius + 10) {
          ball.grabbed = true;
          ball.grabbedBy = player.id;
          ball.puntTimer = 0;
          ball.puntAngle = 0;
          ball.puntReady = false;
          ball.vx = 0;
          ball.vy = 0;
          return;
        }
      }
    }

    for (const player of state.players) {
      if (!player.alive) {
        continue;
      }

      const dx = ball.x - player.x;
      const dy = ball.y - player.y;
      const distance = Math.hypot(dx, dy);
      const minDistance = ball.radius + player.radius;

      if (distance >= minDistance || distance < 0.0001) {
        if (!player.ballTouching) {
          player.ballTouchCooldown = Math.max(0, player.ballTouchCooldown - C.FIXED_DT);
        }
        continue;
      }

      const nx = dx / distance;
      const ny = dy / distance;
      const overlap = minDistance - distance;
      player.ballTouching = true;

      // Claim charged ball on body contact
      if (ball.charged) {
        player.fireRateBoost = 5;
        player.invulnTimer = 1.5;
        ball.charged = false;
        ball.chargeTimer = 12 + Math.random() * 8;
        emit('power_claimed', { team: player.team, playerId: player.id, isHuman: player.isHuman });
      }

      player.x -= nx * overlap * 0.85;
      player.y -= ny * overlap * 0.85;
      ball.x += nx * overlap * 0.15;
      ball.y += ny * overlap * 0.15;

      const approach = Math.max(0, math.dot(player.vx, player.vy, nx, ny));
      if (player.ballTouchCooldown <= 0) {
        ball.vx *= C.BALL_BODY_SINK;
        ball.vy *= C.BALL_BODY_SINK;
        ball.vx += (nx * approach * C.BALL_BODY_PUSH_TRANSFER) / C.BALL_MASS;
        ball.vy += (ny * approach * C.BALL_BODY_PUSH_TRANSFER) / C.BALL_MASS;
        player.vx -= nx * (C.PLAYER_BALL_BOUNCE + approach * 0.45);
        player.vy -= ny * (C.PLAYER_BALL_BOUNCE + approach * 0.45);
        player.ballTouchCooldown = C.BALL_CONTACT_COOLDOWN;
        state.cameraTrauma = Math.min(1, state.cameraTrauma + 0.05);
        emit('collision', { type: 'ball_body', team: player.team });
        addParticleBurst(
          state,
          ball.x,
          ball.y,
          C.TEAM_COLORS[player.team].glow,
          5,
          90,
          0.22
        );
      }
    }
  }

  // ── Goal ─────────────────────────────────────────────────────────

  function checkGoal(state) {
    const ball = state.ball;
    const inGoalMouth =
      Math.abs(ball.y - C.CENTER_Y) <= C.GOAL_WIDTH * 0.5 - ball.radius * 0.15;

    if (!inGoalMouth) {
      return false;
    }

    if (ball.x - ball.radius <= 0) {
      scoreGoal(state, 1);
      return true;
    }

    if (ball.x + ball.radius >= C.FIELD_WIDTH) {
      scoreGoal(state, 0);
      return true;
    }

    return false;
  }

  function scoreGoal(state, team) {
    state.score[team] += 1;
    state.lastScorer = team;
    state.goalFreezeTimer = C.GOAL_FREEZE;
    state.phase = "goal";
    state.announcement = { text: `${C.TEAM_COLORS[team].name} SCORES`, timer: 1.6 };
    state.screenFlash = 0.75;
    state.cameraTrauma = 1;
    emit('goal', { team, score: state.score.slice() });
    addRing(state, state.ball.x, state.ball.y, 240, C.TEAM_COLORS[team].glow);
    addParticleBurst(
      state,
      state.ball.x,
      state.ball.y,
      C.TEAM_COLORS[team].accent,
      42,
      360,
      0.85
    );

    if (state.postRegulation && getScoreLead(state) >= C.POST_REGULATION_LEAD) {
      finishMatch(state, team, `${C.TEAM_COLORS[team].name} WINS`);
    }
  }

  function getScoreLead(state) {
    return Math.abs(state.score[0] - state.score[1]);
  }

  function getLeadingTeam(state) {
    if (state.score[0] === state.score[1]) {
      return null;
    }

    return state.score[0] > state.score[1] ? 0 : 1;
  }

  function finishMatch(state, winner, text) {
    if (winner === null) {
      return;
    }

    state.phase = "finished";
    state.winner = winner;
    state.goalFreezeTimer = 0;
    state.announcement = {
      text,
      timer: 1000,
    };
  }

  // ── Cover lifecycle (organic) ────────────────────────────────────

  function updateCoverTimers(state, dt) {
    for (const cover of state.covers) {
      cover.hitFlash = Math.max(0, cover.hitFlash - dt * 4.8);
      cover.spawnFlash = Math.max(0, cover.spawnFlash - dt * 1.6);
      cover.ballContactCooldown = Math.max(0, cover.ballContactCooldown - dt);
    }
  }

  function updateCoverGrowth(state, dt) {
    if (state.phase === "finished") return;

    state.heatGrowthTimer -= dt;
    if (state.heatGrowthTimer > 0) return;
    state.heatGrowthTimer = C.HEAT_GROWTH_CHECK_INTERVAL * (0.8 + Math.random() * 0.5);

    const activeCount = state.covers.filter(c => c.active).length;
    if (activeCount >= C.COVER_MAX_COUNT) return;

    const candidate = findGrowthCandidate(state);
    if (!candidate) return;

    // Covers disabled
    return;
  }

  function findGrowthCandidate(state) {
    let bestIdx = -1;
    let bestHeat = C.HEAT_GROWTH_THRESHOLD;

    for (let i = 0; i < state.heat.length; i++) {
      if (state.heat[i] <= bestHeat) continue;

      const col = i % HEAT_COLS;
      const row = Math.floor(i / HEAT_COLS);
      const cx = (col + 0.5) * C.HEAT_CELL_SIZE;
      const cy = (row + 0.5) * C.HEAT_CELL_SIZE;

      if (!isValidCoverSpot(state, cx, cy)) continue;

      bestIdx = i;
      bestHeat = state.heat[i];
    }

    if (bestIdx < 0) return null;

    const col = bestIdx % HEAT_COLS;
    const row = Math.floor(bestIdx / HEAT_COLS);
    // Small random offset within cell for organic feel
    const cx = (col + 0.3 + Math.random() * 0.4) * C.HEAT_CELL_SIZE;
    const cy = (row + 0.3 + Math.random() * 0.4) * C.HEAT_CELL_SIZE;

    // Drain heat from this area so it doesn't immediately spawn another
    const r = C.HEAT_SPREAD_RADIUS;
    for (let dr = -r; dr <= r; dr++) {
      for (let dc = -r; dc <= r; dc++) {
        const c = col + dc;
        const rr = row + dr;
        if (c < 0 || c >= HEAT_COLS || rr < 0 || rr >= HEAT_ROWS) continue;
        state.heat[rr * HEAT_COLS + c] *= 0.3;
      }
    }

    return { x: cx, y: cy };
  }

  function isValidCoverSpot(state, x, y) {
    // Must be inside arena
    if (!pointInArena(x, y)) return false;

    // Not too close to goals
    if (x < C.COVER_GOAL_EXCLUSION || x > C.FIELD_WIDTH - C.COVER_GOAL_EXCLUSION) return false;

    // Not in a corner triangle (with padding)
    const halfSize = C.COVER_SIZE * 0.5 + 20;
    if (isInCornerTriangle(x - halfSize, y - halfSize)) return false;
    if (isInCornerTriangle(x + halfSize, y - halfSize)) return false;
    if (isInCornerTriangle(x - halfSize, y + halfSize)) return false;
    if (isInCornerTriangle(x + halfSize, y + halfSize)) return false;

    // Not too close to edge
    if (y < halfSize + 10 || y > C.FIELD_HEIGHT - halfSize - 10) return false;

    // Not too close to existing cover
    for (const cover of state.covers) {
      if (!cover.active) continue;
      if (math.dist(x, y, cover.x, cover.y) < C.COVER_MIN_SPACING) return false;
    }

    // Not on top of players or ball
    for (const player of state.players) {
      if (!player.alive) continue;
      if (circleHitsCover({ x, y, size: C.COVER_SIZE }, player.x, player.y, player.radius + C.COVER_SAFE_PLAYER_RADIUS)) return false;
    }

    if (circleHitsCover({ x, y, size: C.COVER_SIZE }, state.ball.x, state.ball.y, state.ball.radius + C.COVER_SAFE_BALL_RADIUS)) return false;

    return true;
  }

  function destroyCover(state, cover, bullet) {
    cover.active = false;
    cover.hp = 0;
    // Redistribute heat to nearby cells — destruction feeds new growth
    addHeatSpread(state.heat, cover.x, cover.y, C.HEAT_COVER_DESTROY + cover.totalDamage * 0.02);
    addRing(state, cover.x, cover.y, 48, "rgba(169, 231, 255, 0.28)");
    addParticleBurst(
      state,
      cover.x,
      cover.y,
      C.TEAM_COLORS[bullet.team].accent,
      18,
      180,
      0.38
    );
    state.cameraTrauma = Math.min(1, state.cameraTrauma + 0.06);

    emit('cover_break', { x: cover.x, y: cover.y });
    // Remove dead cover from array (it won't respawn — new ones grow elsewhere)
    const idx = state.covers.indexOf(cover);
    if (idx >= 0) state.covers.splice(idx, 1);
  }

  // ── Cover collision helpers ──────────────────────────────────────

  function circleHitsCover(cover, x, y, radius) {
    const half = (cover.size || C.COVER_SIZE) * 0.5;
    const nearestX = math.clamp(x, cover.x - half, cover.x + half);
    const nearestY = math.clamp(y, cover.y - half, cover.y + half);
    const dx = x - nearestX;
    const dy = y - nearestY;
    return dx * dx + dy * dy < radius * radius;
  }

  function resolveCircleAgainstCover(entity, radius, cover, restitution) {
    const half = cover.size * 0.5;
    const localX = entity.x - cover.x;
    const localY = entity.y - cover.y;
    const nearestX = math.clamp(localX, -half, half);
    const nearestY = math.clamp(localY, -half, half);
    let dx = localX - nearestX;
    let dy = localY - nearestY;
    let overlap;
    let nx;
    let ny;
    const distanceSq = dx * dx + dy * dy;

    if (distanceSq >= radius * radius) {
      return null;
    }

    if (distanceSq > 0.0001) {
      const distance = Math.sqrt(distanceSq);
      nx = dx / distance;
      ny = dy / distance;
      overlap = radius - distance;
    } else {
      const pushX = half + radius - Math.abs(localX);
      const pushY = half + radius - Math.abs(localY);
      if (pushX < pushY) {
        nx = localX === 0 ? (entity.vx >= 0 ? 1 : -1) : Math.sign(localX);
        ny = 0;
        overlap = pushX;
      } else {
        nx = 0;
        ny = localY === 0 ? (entity.vy >= 0 ? 1 : -1) : Math.sign(localY);
        overlap = pushY;
      }
    }

    entity.x += nx * overlap;
    entity.y += ny * overlap;

    const normalVelocity = math.dot(entity.vx, entity.vy, nx, ny);
    if (normalVelocity < 0) {
      entity.vx -= (1 + restitution) * normalVelocity * nx;
      entity.vy -= (1 + restitution) * normalVelocity * ny;
    }

    return {
      nx,
      ny,
      overlap,
      impact: Math.abs(normalVelocity),
    };
  }

  // ── Particles ────────────────────────────────────────────────────

  function updateParticles(state, dt) {
    const nextParticles = [];
    for (const particle of state.particles) {
      particle.life -= dt;
      if (particle.life <= 0) {
        continue;
      }
      particle.x += particle.vx * dt;
      particle.y += particle.vy * dt;
      particle.vx *= Math.pow(0.88, dt * 60);
      particle.vy *= Math.pow(0.88, dt * 60);
      nextParticles.push(particle);
    }
    state.particles = nextParticles.slice(-C.PARTICLE_LIMIT);

    const nextRings = [];
    for (const ring of state.rings) {
      ring.life -= dt;
      if (ring.life <= 0) {
        continue;
      }
      ring.radius += ring.expand * dt;
      nextRings.push(ring);
    }
    state.rings = nextRings;
  }

  function updateBallTrail(state, dt) {
    const ball = state.ball;
    for (const sample of ball.trail) {
      sample.life -= dt;
    }
    ball.trail = ball.trail.filter((sample) => sample.life > 0);

    const speed = math.length(ball.vx, ball.vy);
    if (speed > 25) {
      ball.trail.push({
        x: ball.x,
        y: ball.y,
        speed,
        life: 0.3,
      });
      if (ball.trail.length > C.TRAIL_LIMIT) {
        ball.trail.shift();
      }
    }
  }

  function addParticleBurst(state, x, y, color, count, speed, life) {
    for (let i = 0; i < count; i += 1) {
      const angle = Math.random() * Math.PI * 2;
      const magnitude = speed * (0.4 + Math.random() * 0.9);
      state.particles.push({
        x,
        y,
        vx: Math.cos(angle) * magnitude,
        vy: Math.sin(angle) * magnitude,
        radius: 1 + Math.random() * 2.7,
        life: life * (0.65 + Math.random() * 0.8),
        maxLife: life,
        color,
      });
    }
  }

  function addRing(state, x, y, radius, color) {
    state.rings.push({
      x,
      y,
      radius,
      expand: 150,
      life: 0.45,
      maxLife: 0.45,
      color,
    });
  }

  // ── Exports ──────────────────────────────────────────────────────

  PP.math = math;
  PP.physics = {
    createInitialState,
    resetMatch,
    stepGame,
    drainEvents,
    getGoalCenter,
    getAttackDirection,
    getSpawnPoint,
    pointInArena,
    isInCornerTriangle,
    HEAT_COLS,
    HEAT_ROWS,
  };
})();
