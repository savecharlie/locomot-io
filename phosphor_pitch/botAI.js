(() => {
  const PP = window.PhosphorPitch || (window.PhosphorPitch = {});
  const C = PP.constants;
  const M = PP.math;

  function getBotCommands(state) {
    const commands = {};

    for (let team = 0; team < C.TEAMS; team += 1) {
      const teamPlayers = state.players.filter((player) => player.team === team && !player.isHuman);
      assignTeamCommands(state, team, teamPlayers, commands);
    }

    return commands;
  }

  function assignTeamCommands(state, team, teamPlayers, commands) {
    const ball = state.ball;
    const ownGoal = PP.physics.getGoalCenter(team);
    const enemyGoal = PP.physics.getGoalCenter(1 - team);
    const attackSign = PP.physics.getAttackDirection(team);
    const goalThreat =
      team === 0
        ? 1 - M.clamp(ball.x / (C.FIELD_WIDTH * 0.42), 0, 1)
        : M.clamp((ball.x - C.FIELD_WIDTH * 0.58) / (C.FIELD_WIDTH * 0.42), 0, 1);
    const ballToEnemy = M.normalize(enemyGoal.x - ball.x, enemyGoal.y - ball.y, attackSign, 0);
    const strikerSpot = {
      x: ball.x - ballToEnemy.x * (118 + goalThreat * 42),
      y: ball.y - ballToEnemy.y * (118 + goalThreat * 42),
    };

    const claimOrder = [...teamPlayers].sort((a, b) => {
      const aDist = M.dist(a.x, a.y, strikerSpot.x, strikerSpot.y);
      const bDist = M.dist(b.x, b.y, strikerSpot.x, strikerSpot.y);
      return aDist - bDist;
    });

    const strikerId = claimOrder[0] ? claimOrder[0].id : -1;
    const supportId = claimOrder[1] ? claimOrder[1].id : -1;

    for (const player of teamPlayers) {
      commands[player.id] = buildBotCommand(
        state,
        player,
        ownGoal,
        enemyGoal,
        attackSign,
        goalThreat,
        player.id === strikerId,
        player.id === supportId
      );
    }
  }

  // ── Mode names (shared with commander RL) ────────────────────
  // 0=striker, 1=support, 2=defender, 3=aggressor, 4=retreat, 5=goalie
  const MODES = ['striker', 'support', 'defender', 'aggressor', 'retreat', 'goalie'];

  function getModeTarget(mode, state, player, ownGoal, enemyGoal, attackSign, goalThreat) {
    const ball = state.ball;
    const lateralSign = ((player.id % 2) * 2 - 1) || 1;
    const towardEnemy = M.normalize(enemyGoal.x - ball.x, enemyGoal.y - ball.y, attackSign, 0);
    const lateral = { x: -towardEnemy.y, y: towardEnemy.x };
    const defensiveThird =
      player.team === 0 ? ball.x < C.FIELD_WIDTH * 0.34 : ball.x > C.FIELD_WIDTH * 0.66;
    const attackingThird =
      player.team === 0 ? ball.x > C.FIELD_WIDTH * 0.66 : ball.x < C.FIELD_WIDTH * 0.34;

    switch (mode) {
      case 'striker':
        if (defensiveThird) {
          return { x: ball.x - towardEnemy.x * 128 + lateral.x * lateralSign * 34,
                   y: ball.y - towardEnemy.y * 128 + lateral.y * lateralSign * 34 };
        } else if (attackingThird) {
          return { x: ball.x - towardEnemy.x * 96 + lateral.x * lateralSign * 24,
                   y: ball.y - towardEnemy.y * 96 + lateral.y * lateralSign * 24 };
        }
        return { x: ball.x - towardEnemy.x * 124 + lateral.x * lateralSign * 26,
                 y: ball.y - towardEnemy.y * 124 + lateral.y * lateralSign * 26 };

      case 'support':
        if (defensiveThird) {
          return { x: ball.x - towardEnemy.x * 180 + lateral.x * lateralSign * C.BOT_DEFENSE_SPACING,
                   y: ball.y - towardEnemy.y * 180 + lateral.y * lateralSign * C.BOT_DEFENSE_SPACING };
        } else if (attackingThird) {
          return { x: ball.x - towardEnemy.x * 148 + lateral.x * lateralSign * C.BOT_SUPPORT_SPACING,
                   y: ball.y - towardEnemy.y * 148 + lateral.y * lateralSign * C.BOT_SUPPORT_SPACING };
        }
        return { x: ball.x - towardEnemy.x * 178 + lateral.x * lateralSign * C.BOT_SUPPORT_SPACING,
                 y: ball.y - towardEnemy.y * 178 + lateral.y * lateralSign * C.BOT_SUPPORT_SPACING };

      case 'defender':
        if (defensiveThird) {
          return { x: M.lerp(ownGoal.x, ball.x, 0.28),
                   y: M.lerp(ownGoal.y, ball.y, 0.42) + lateralSign * 72 };
        } else if (attackingThird) {
          return { x: ball.x - towardEnemy.x * 216,
                   y: C.CENTER_Y + lateralSign * 130 };
        }
        return { x: M.lerp(ownGoal.x, ball.x, 0.38),
                 y: M.lerp(ownGoal.y, ball.y, 0.48) + lateralSign * 90 };

      case 'aggressor': {
        // Rush nearest alive enemy
        const enemies = state.players.filter(p => p.team !== player.team && p.alive);
        let closest = null;
        let closestDist = Infinity;
        for (const e of enemies) {
          const d = M.dist(player.x, player.y, e.x, e.y);
          if (d < closestDist) { closestDist = d; closest = e; }
        }
        if (closest) {
          return { x: closest.x, y: closest.y };
        }
        return { x: ball.x, y: ball.y };
      }

      case 'retreat':
        return { x: M.lerp(player.x, ownGoal.x, 0.5),
                 y: M.lerp(player.y, ownGoal.y, 0.5) + lateralSign * 40 };

      case 'goalie': {
        // Stay between the ball and own goal — never further from goal than the ball
        const goalX = ownGoal.x;
        const ballDistX = Math.abs(ball.x - goalX);
        // Position X: stay closer to goal than the ball, lerp between goal and ball
        const targetX = M.lerp(goalX, ball.x, 0.35);
        // Position Y: track ball's Y but bias toward goal center
        const targetY = M.lerp(C.CENTER_Y, ball.y, 0.7);
        return { x: targetX, y: targetY };
      }

      default:
        return { x: ball.x, y: ball.y };
    }
  }

  function buildBotCommandForMode(mode, state, player, ownGoal, enemyGoal, attackSign, goalThreat) {
    if (!player.alive || state.phase !== "play") {
      return idleCommand(player);
    }

    const ball = state.ball;
    const lateralSign = ((player.id % 2) * 2 - 1) || 1;

    // Rainbow ball chase — reaction delay + distance check
    if (ball.charged) {
      // Each bot gets a unique reaction delay (0.6–1.2s) — human sees it instantly
      if (!player._chargeReactAt) {
        const delay = 1.2 + ((player.id * 37 + 17) % 100) / 100; // 1.2–2.2s
        player._chargeReactAt = state.time + delay;
      }
      if (state.time >= player._chargeReactAt) {
        const dist = M.dist(player.x, player.y, ball.x, ball.y);
        const chaseChance = Math.max(0, 1 - dist / 600);
        const roll = ((player.id * 7 + 13) % 100) / 100;
        if (roll < chaseChance) {
          const toBall = M.normalize(ball.x - player.x, ball.y - player.y, 0, 0);
          return { moveX: toBall.x, moveY: toBall.y, aimX: toBall.x, aimY: toBall.y, fire: false };
        }
      }
    } else {
      player._chargeReactAt = 0;
    }

    let target = getModeTarget(mode, state, player, ownGoal, enemyGoal, attackSign, goalThreat);

    // Boosted bots stay near the ball to press the advantage
    if (player.fireRateBoost > 0 && mode !== 'goalie') {
      const dist = M.dist(player.x, player.y, ball.x, ball.y);
      if (dist > 120) {
        target = getModeTarget('striker', state, player, ownGoal, enemyGoal, attackSign, goalThreat);
      }
    }

    target = adjustTargetForCovers(state, player, target, lateralSign);
    target.x = M.clamp(target.x, 64, C.FIELD_WIDTH - 64);
    target.y = M.clamp(target.y, 64, C.FIELD_HEIGHT - 64);
    if (!PP.physics.pointInArena(target.x, target.y)) {
      target = pushOutOfCorners(target);
    }

    const move = M.normalize(target.x - player.x, target.y - player.y, 0, 0);
    const shootBall = shouldShootBall(player, ball, enemyGoal, attackSign);
    const enemyTarget = choosePlayerPressureTarget(state, player, ownGoal, enemyGoal);

    let aimX, aimY, fire = false, shotTargetX, shotTargetY;

    if (shootBall) {
      const lead = 0.03;
      shotTargetX = ball.x + ball.vx * lead;
      shotTargetY = ball.y + ball.vy * lead;
      aimX = shotTargetX - player.x;
      aimY = shotTargetY - player.y;
      fire = M.dist(player.x, player.y, ball.x, ball.y) <= C.BOT_SHOOT_DISTANCE;
    } else if (enemyTarget) {
      shotTargetX = enemyTarget.x;
      shotTargetY = enemyTarget.y;
      aimX = shotTargetX - player.x;
      aimY = shotTargetY - player.y;
      fire = true;
    } else {
      shotTargetX = ball.x;
      shotTargetY = ball.y;
      aimX = ball.x - player.x;
      aimY = ball.y - player.y;
    }

    const aim = M.normalize(aimX, aimY, player.aimX, player.aimY);

    if (goalThreat > 0.7 && !shootBall) {
      fire = Boolean(enemyTarget);
    }

    if (fire && lineBlockedByCover(player.x, player.y, shotTargetX, shotTargetY, state.covers, 10)) {
      fire = false;
    }

    // Aggressor mode: always try to fire at enemies
    if (mode === 'aggressor' && enemyTarget && !fire) {
      fire = true;
    }

    return { moveX: move.x, moveY: move.y, aimX: aim.x, aimY: aim.y, fire };
  }

  function buildBotCommand(state, player, ownGoal, enemyGoal, attackSign, goalThreat, isStriker, isSupport) {
    const mode = player.isGoalie ? 'goalie' : isStriker ? 'striker' : isSupport ? 'support' : 'defender';
    return buildBotCommandForMode(mode, state, player, ownGoal, enemyGoal, attackSign, goalThreat);
  }

  function shouldShootBall(player, ball, enemyGoal, attackSign) {
    const toBall = M.normalize(ball.x - player.x, ball.y - player.y, attackSign, 0);
    const toEnemy = M.normalize(enemyGoal.x - ball.x, enemyGoal.y - ball.y, attackSign, 0);
    const alignment = M.dot(toBall.x, toBall.y, toEnemy.x, toEnemy.y);
    const correctSide = attackSign === 1 ? player.x <= ball.x - 8 : player.x >= ball.x + 8;
    const closeEnough = M.dist(player.x, player.y, ball.x, ball.y) < C.BOT_SHOOT_DISTANCE;
    return correctSide && alignment > C.BOT_SHOOT_ARC && closeEnough;
  }

  function choosePlayerPressureTarget(state, player, ownGoal, enemyGoal) {
    let best = null;
    let bestScore = -Infinity;

    for (const enemy of state.players) {
      if (!enemy.alive || enemy.team === player.team || enemy.invulnTimer > 0) {
        continue;
      }

      const distToBall = M.dist(enemy.x, enemy.y, state.ball.x, state.ball.y);
      const distToOwnGoal = M.dist(enemy.x, enemy.y, ownGoal.x, ownGoal.y);
      const distFromPlayer = M.dist(enemy.x, enemy.y, player.x, player.y);
      if (distFromPlayer > 340) {
        continue;
      }

      const danger = 260 - distToBall + distToOwnGoal * 0.12;
      if (danger > bestScore) {
        bestScore = danger;
        best = enemy;
      }
    }

    return best;
  }

  function adjustTargetForCovers(state, player, target, lateralSign) {
    const adjusted = pushTargetOutOfCovers(target, state.covers, 34, lateralSign);
    const blocking = lineBlockedByCover(
      player.x,
      player.y,
      adjusted.x,
      adjusted.y,
      state.covers,
      player.radius + 10
    );

    if (!blocking) {
      return adjusted;
    }

    const direction = M.normalize(adjusted.x - player.x, adjusted.y - player.y, 1, 0);
    const perpendicular = { x: -direction.y, y: direction.x };
    const clearance = blocking.size * 0.95 + 42;
    return {
      x: blocking.x + perpendicular.x * clearance * lateralSign - direction.x * 18,
      y: blocking.y + perpendicular.y * clearance * lateralSign - direction.y * 18,
    };
  }

  function pushTargetOutOfCovers(target, covers, padding, lateralSign) {
    let adjusted = { x: target.x, y: target.y };

    for (const cover of covers) {
      if (!cover.active) {
        continue;
      }

      const half = cover.size * 0.5 + padding;
      const insideX = Math.abs(adjusted.x - cover.x) < half;
      const insideY = Math.abs(adjusted.y - cover.y) < half;
      if (!insideX || !insideY) {
        continue;
      }

      const pushX = half - Math.abs(adjusted.x - cover.x);
      const pushY = half - Math.abs(adjusted.y - cover.y);
      if (pushX < pushY) {
        adjusted.x = cover.x + (adjusted.x >= cover.x ? 1 : -1) * (half + 8);
      } else {
        const sign = adjusted.y === cover.y ? lateralSign : (adjusted.y >= cover.y ? 1 : -1);
        adjusted.y = cover.y + sign * (half + 8);
      }
    }

    return adjusted;
  }

  function lineBlockedByCover(ax, ay, bx, by, covers, padding) {
    const distance = M.dist(ax, ay, bx, by);
    const steps = Math.max(5, Math.ceil(distance / 40));

    for (const cover of covers) {
      if (!cover.active) {
        continue;
      }

      const half = cover.size * 0.5 + padding;
      for (let step = 1; step < steps; step += 1) {
        const t = step / steps;
        const px = ax + (bx - ax) * t;
        const py = ay + (by - ay) * t;
        if (Math.abs(px - cover.x) <= half && Math.abs(py - cover.y) <= half) {
          return cover;
        }
      }
    }

    return null;
  }

  function pushOutOfCorners(target) {
    const S = C.CORNER_INV_SQRT2;
    const planes = [
      { d: (target.x + target.y - C.CORNER_CUT) * S, nx: S, ny: S },
      { d: ((C.FIELD_WIDTH - target.x) + target.y - C.CORNER_CUT) * S, nx: -S, ny: S },
      { d: ((C.FIELD_WIDTH - target.x) + (C.FIELD_HEIGHT - target.y) - C.CORNER_CUT) * S, nx: -S, ny: -S },
      { d: (target.x + (C.FIELD_HEIGHT - target.y) - C.CORNER_CUT) * S, nx: S, ny: -S },
    ];
    for (const p of planes) {
      if (p.d < 24) {
        const push = 24 - p.d;
        target = { x: target.x + p.nx * push, y: target.y + p.ny * push };
      }
    }
    return target;
  }

  function idleCommand(player) {
    return {
      moveX: 0,
      moveY: 0,
      aimX: player.aimX,
      aimY: player.aimY,
      fire: false,
    };
  }

  PP.botAI = { getBotCommands, buildBotCommandForMode, MODES };
})();
