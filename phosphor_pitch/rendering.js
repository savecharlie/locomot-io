(() => {
  const PP = window.PhosphorPitch || (window.PhosphorPitch = {});
  const C = PP.constants;
  const M = PP.math;

  function rainbow(t, alpha) {
    const r = Math.sin(t) * 127 + 128;
    const g = Math.sin(t + 2.094) * 127 + 128;
    const b = Math.sin(t + 4.189) * 127 + 128;
    return alpha !== undefined
      ? `rgba(${r|0},${g|0},${b|0},${alpha})`
      : `rgb(${r|0},${g|0},${b|0})`;
  }

  function createRenderer(canvas) {
    const ctx = canvas.getContext("2d");

    function draw(state) {
      ctx.save();
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const shake = state.cameraTrauma * state.cameraTrauma * C.CAMERA_SHAKE_MAX;
      const offsetX = (Math.random() - 0.5) * shake;
      const offsetY = (Math.random() - 0.5) * shake;
      ctx.translate(offsetX, offsetY);

      drawBackground(ctx, state);
      drawCornerRamps(ctx);
      drawGoals(ctx);
      drawFieldMarks(ctx);
      drawHeatMap(ctx, state);
      drawCovers(ctx, state.covers, state.time);
      drawRings(ctx, state);
      drawParticles(ctx, state);
      drawBallTrail(ctx, state.ball);
      drawBullets(ctx, state);
      drawPlayers(ctx, state);
      drawBall(ctx, state);
      if (state.ball.grabbed) drawPuntArrow(ctx, state);

      ctx.restore();
      drawHud(ctx, state);

      if (state.screenFlash > 0) {
        ctx.fillStyle = `rgba(255, 255, 255, ${state.screenFlash * 0.18})`;
        ctx.fillRect(0, 0, canvas.width, canvas.height);
      }
    }

    return { draw };
  }

  // ── Octagonal arena path ─────────────────────────────────────────
  function traceOctagon(ctx) {
    const W = C.FIELD_WIDTH;
    const H = C.FIELD_HEIGHT;
    const cut = C.CORNER_CUT;
    ctx.beginPath();
    ctx.moveTo(cut, 0);
    ctx.lineTo(W - cut, 0);
    ctx.lineTo(W, cut);
    ctx.lineTo(W, H - cut);
    ctx.lineTo(W - cut, H);
    ctx.lineTo(cut, H);
    ctx.lineTo(0, H - cut);
    ctx.lineTo(0, cut);
    ctx.closePath();
  }

  function drawBackground(ctx, state) {
    const gradient = ctx.createLinearGradient(0, 0, 0, C.FIELD_HEIGHT);
    gradient.addColorStop(0, "#050911");
    gradient.addColorStop(1, "#03060a");
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, C.FIELD_WIDTH, C.FIELD_HEIGHT);

    const leftGlow = ctx.createRadialGradient(200, C.CENTER_Y, 0, 200, C.CENTER_Y, 420);
    leftGlow.addColorStop(0, "rgba(59, 217, 255, 0.12)");
    leftGlow.addColorStop(1, "rgba(59, 217, 255, 0)");
    ctx.fillStyle = leftGlow;
    ctx.fillRect(0, 0, C.FIELD_WIDTH, C.FIELD_HEIGHT);

    const rightGlow = ctx.createRadialGradient(C.FIELD_WIDTH - 200, C.CENTER_Y, 0, C.FIELD_WIDTH - 200, C.CENTER_Y, 420);
    rightGlow.addColorStop(0, "rgba(255, 77, 151, 0.12)");
    rightGlow.addColorStop(1, "rgba(255, 77, 151, 0)");
    ctx.fillStyle = rightGlow;
    ctx.fillRect(0, 0, C.FIELD_WIDTH, C.FIELD_HEIGHT);

    // Grid lines clipped to octagon
    ctx.save();
    traceOctagon(ctx);
    ctx.clip();

    ctx.strokeStyle = C.GRID_COLOR;
    ctx.lineWidth = 1;
    for (let x = C.GRID_SPACING; x < C.FIELD_WIDTH; x += C.GRID_SPACING) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, C.FIELD_HEIGHT);
      ctx.stroke();
    }
    for (let y = C.GRID_SPACING; y < C.FIELD_HEIGHT; y += C.GRID_SPACING) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(C.FIELD_WIDTH, y);
      ctx.stroke();
    }

    ctx.strokeStyle = "rgba(255, 255, 255, 0.04)";
    ctx.setLineDash([4, 16]);
    for (let i = -C.FIELD_HEIGHT; i < C.FIELD_WIDTH; i += 120) {
      ctx.beginPath();
      ctx.moveTo(i, 0);
      ctx.lineTo(i + C.FIELD_HEIGHT, C.FIELD_HEIGHT);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.restore();
  }

  function drawCornerRamps(ctx) {
    const W = C.FIELD_WIDTH;
    const H = C.FIELD_HEIGHT;
    const cut = C.CORNER_CUT;

    const ramps = [
      [[0, 0], [cut, 0], [0, cut]],         // top-left
      [[W, 0], [W - cut, 0], [W, cut]],     // top-right
      [[W, H], [W - cut, H], [W, H - cut]], // bottom-right
      [[0, H], [cut, H], [0, H - cut]],     // bottom-left
    ];

    for (const tri of ramps) {
      // Dark fill — out of bounds
      ctx.fillStyle = "#020408";
      ctx.beginPath();
      ctx.moveTo(tri[0][0], tri[0][1]);
      ctx.lineTo(tri[1][0], tri[1][1]);
      ctx.lineTo(tri[2][0], tri[2][1]);
      ctx.closePath();
      ctx.fill();

      // Ramp surface gradient along the diagonal edge
      const midX = (tri[1][0] + tri[2][0]) * 0.5;
      const midY = (tri[1][1] + tri[2][1]) * 0.5;
      const rampGrad = ctx.createLinearGradient(tri[0][0], tri[0][1], midX, midY);
      rampGrad.addColorStop(0, "rgba(8, 14, 24, 0.95)");
      rampGrad.addColorStop(0.7, "rgba(20, 36, 56, 0.4)");
      rampGrad.addColorStop(1, "rgba(40, 70, 110, 0.1)");
      ctx.fillStyle = rampGrad;
      ctx.beginPath();
      ctx.moveTo(tri[0][0], tri[0][1]);
      ctx.lineTo(tri[1][0], tri[1][1]);
      ctx.lineTo(tri[2][0], tri[2][1]);
      ctx.closePath();
      ctx.fill();

      // Diagonal edge line (the ramp lip)
      ctx.strokeStyle = "rgba(130, 185, 240, 0.22)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(tri[1][0], tri[1][1]);
      ctx.lineTo(tri[2][0], tri[2][1]);
      ctx.stroke();
    }

    // Octagonal border
    ctx.strokeStyle = "rgba(140, 195, 255, 0.12)";
    ctx.lineWidth = 1.5;
    traceOctagon(ctx);
    ctx.stroke();
  }

  function drawGoals(ctx) {
    for (let team = 0; team < C.TEAMS; team += 1) {
      const goalTop = C.CENTER_Y - C.GOAL_WIDTH * 0.5;
      const color = C.TEAM_COLORS[team];
      const goalX = team === 0 ? 0 : C.FIELD_WIDTH - C.GOAL_DEPTH;

      // Goal — solid colored box
      ctx.fillStyle = color.primary;
      ctx.globalAlpha = 0.35;
      ctx.fillRect(goalX, goalTop, C.GOAL_DEPTH, C.GOAL_WIDTH);
      ctx.globalAlpha = 1;

      ctx.strokeStyle = color.primary;
      ctx.lineWidth = 3;
      ctx.shadowBlur = 16;
      ctx.shadowColor = color.primary;
      ctx.strokeRect(goalX, goalTop, C.GOAL_DEPTH, C.GOAL_WIDTH);
      ctx.shadowBlur = 0;

      // Crease — line box around the goal box
      const creaseX = team === 0 ? 0 : C.FIELD_WIDTH - C.GOAL_CREASE_DEPTH;
      const creaseTop = goalTop - C.GOAL_CREASE_PAD;
      const creaseH = C.GOAL_WIDTH + C.GOAL_CREASE_PAD * 2;
      ctx.strokeStyle = withAlpha(color.primary, 0.4);
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 8]);
      ctx.strokeRect(creaseX, creaseTop, C.GOAL_CREASE_DEPTH, creaseH);
      ctx.setLineDash([]);
    }
  }

  function drawFieldMarks(ctx) {
    ctx.strokeStyle = C.CENTERLINE_COLOR;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(C.CENTER_X, 0);
    ctx.lineTo(C.CENTER_X, C.FIELD_HEIGHT);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(C.CENTER_X, C.CENTER_Y, 120, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = "rgba(255,255,255,0.11)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(C.CENTER_X, C.CENTER_Y, 30, 0, Math.PI * 2);
    ctx.stroke();
  }


  // ── Heat map glow ───────────────────────────────────────────────
  function drawHeatMap(ctx, state) {
    const cellSize = C.HEAT_CELL_SIZE;
    const cols = PP.physics.HEAT_COLS;
    const rows = PP.physics.HEAT_ROWS;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const heat = state.heat[r * cols + c];
        if (heat < 2) continue;

        const intensity = M.clamp(heat / 30, 0, 1);
        const alpha = intensity * 0.14;
        const cx = (c + 0.5) * cellSize;
        const cy = (r + 0.5) * cellSize;

        if (PP.physics.isInCornerTriangle(cx, cy)) continue;

        const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, cellSize * 0.9);
        grad.addColorStop(0, `rgba(255, 180, 80, ${alpha})`);
        grad.addColorStop(0.6, `rgba(255, 140, 60, ${alpha * 0.4})`);
        grad.addColorStop(1, "rgba(255, 120, 40, 0)");
        ctx.fillStyle = grad;
        ctx.fillRect(cx - cellSize, cy - cellSize, cellSize * 2, cellSize * 2);
      }
    }
  }

  // ── Cover rendering ─────────────────────────────────────────────
  function drawCovers(ctx, covers, time) {
    for (const cover of covers) {
      if (cover.active) {
        drawCoverPad(ctx, cover, time);
      }
    }

    for (const cover of covers) {
      if (cover.active) {
        drawActiveCover(ctx, cover);
      }
    }
  }

  function drawCoverPad(ctx, cover, time) {
    const outerSize = cover.size + 12;
    const half = outerSize * 0.5;

    ctx.save();
    ctx.fillStyle = "rgba(15, 22, 36, 0.34)";
    roundRect(ctx, cover.x - half, cover.y - half, outerSize, outerSize, 12);
    ctx.fill();

    ctx.strokeStyle = "rgba(145, 182, 224, 0.12)";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.strokeStyle = "rgba(255,255,255,0.05)";
    ctx.beginPath();
    ctx.moveTo(cover.x - half + 8, cover.y);
    ctx.lineTo(cover.x + half - 8, cover.y);
    ctx.moveTo(cover.x, cover.y - half + 8);
    ctx.lineTo(cover.x, cover.y + half - 8);
    ctx.stroke();
    ctx.restore();
  }

  function drawActiveCover(ctx, cover) {
    const half = cover.size * 0.5;
    const wear = M.clamp(cover.totalDamage / 520, 0, 1);
    const damage = 1 - cover.hp / cover.maxHp;
    const flash = Math.max(cover.hitFlash, cover.spawnFlash);

    ctx.save();

    ctx.fillStyle = `rgba(0, 0, 0, ${0.16 + damage * 0.1})`;
    roundRect(
      ctx,
      cover.x - half + 8,
      cover.y - half + cover.height + 6,
      cover.size,
      cover.size * 0.8,
      10
    );
    ctx.fill();

    ctx.fillStyle = "rgba(12, 22, 34, 0.96)";
    ctx.beginPath();
    ctx.moveTo(cover.x - half, cover.y + half);
    ctx.lineTo(cover.x + half, cover.y + half);
    ctx.lineTo(cover.x + half + 8, cover.y + half + cover.height);
    ctx.lineTo(cover.x - half + 8, cover.y + half + cover.height);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "rgba(18, 30, 46, 0.94)";
    ctx.beginPath();
    ctx.moveTo(cover.x + half, cover.y - half);
    ctx.lineTo(cover.x + half, cover.y + half);
    ctx.lineTo(cover.x + half + 8, cover.y + half + cover.height);
    ctx.lineTo(cover.x + half + 8, cover.y - half + cover.height);
    ctx.closePath();
    ctx.fill();

    const top = ctx.createLinearGradient(
      cover.x - half,
      cover.y - half,
      cover.x + half,
      cover.y + half
    );
    top.addColorStop(0, `rgba(38, 58, 86, ${0.96 - wear * 0.18})`);
    top.addColorStop(1, `rgba(18, 30, 46, ${0.98})`);
    ctx.fillStyle = top;
    roundRect(ctx, cover.x - half, cover.y - half, cover.size, cover.size, 10);
    ctx.fill();

    ctx.strokeStyle = `rgba(166, 232, 255, ${0.18 + flash * 0.5})`;
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.strokeStyle = `rgba(255,255,255,${0.08 + damage * 0.16})`;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cover.x - half + 10, cover.y - half + 14);
    ctx.lineTo(cover.x + half - 10, cover.y - half + 14);
    ctx.moveTo(cover.x - half + 12, cover.y);
    ctx.lineTo(cover.x + half - 12, cover.y);
    ctx.stroke();

    if (damage > 0.02) {
      ctx.strokeStyle = `rgba(255, 191, 150, ${0.18 + damage * 0.34})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cover.x - half + 12, cover.y - half + 18);
      ctx.lineTo(cover.x - half + 24 + damage * 18, cover.y + 4);
      ctx.lineTo(cover.x - half + 18, cover.y + half - 14);
      ctx.stroke();
    }

    if (damage > 0.06) {
      ctx.fillStyle = "rgba(8, 14, 24, 0.72)";
      ctx.fillRect(cover.x - half, cover.y - half - 8, cover.size, 4);
      ctx.fillStyle = `rgba(118, 230, 255, ${0.62})`;
      ctx.fillRect(cover.x - half, cover.y - half - 8, cover.size * (cover.hp / cover.maxHp), 4);
    }

    ctx.restore();
  }

  // ── Everything else (unchanged) ─────────────────────────────────

  function drawParticles(ctx, state) {
    for (const particle of state.particles) {
      const alpha = particle.life / particle.maxLife;
      ctx.fillStyle = withAlpha(particle.color, alpha);
      ctx.beginPath();
      ctx.arc(particle.x, particle.y, particle.radius * alpha, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawRings(ctx, state) {
    for (const ring of state.rings) {
      const alpha = ring.life / ring.maxLife;
      ctx.strokeStyle = withAlpha(ring.color, alpha);
      ctx.lineWidth = 2 + alpha * 4;
      ctx.beginPath();
      ctx.arc(ring.x, ring.y, ring.radius, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  function drawBallTrail(ctx, ball) {
    for (const sample of ball.trail) {
      const alpha = sample.life / 0.3;
      ctx.fillStyle = `rgba(231, 248, 255, ${alpha * 0.09})`;
      ctx.beginPath();
      ctx.arc(sample.x, sample.y, C.BALL_RADIUS * (0.55 + alpha * 0.25), 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawBullets(ctx, state) {
    const rbw = state.time * 6;
    for (const bullet of state.bullets) {
      const owner = state.players[bullet.ownerId];
      const boosted = owner && owner.fireRateBoost > 0;
      const baseColor = boosted ? rainbow(rbw + bullet.age * 10) : C.TEAM_COLORS[bullet.team].primary;
      const trailColor = boosted ? rainbow(rbw + bullet.age * 10, 0.35) : withAlpha(C.TEAM_COLORS[bullet.team].primary, 0.22);

      ctx.strokeStyle = trailColor;
      ctx.lineWidth = boosted ? 3 : 2;
      ctx.beginPath();
      ctx.moveTo(bullet.prevX, bullet.prevY);
      ctx.lineTo(bullet.x, bullet.y);
      ctx.stroke();

      ctx.fillStyle = baseColor;
      ctx.shadowBlur = boosted ? 20 : 14;
      ctx.shadowColor = baseColor;
      ctx.beginPath();
      ctx.arc(bullet.x, bullet.y, boosted ? bullet.radius * 1.3 : bullet.radius, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
    }
  }

  // ── Human player identity system ─────────────────────────────────
  const humanTrail = [];
  const TRAIL_MAX = 18;
  const echoRings = [];

  function drawPlayers(ctx, state) {
    // Update human trail
    const human = state.players.find(p => p.isHuman);
    if (human && human.alive) {
      const speed = Math.hypot(human.vx || 0, human.vy || 0);
      if (speed > 20) {
        humanTrail.push({ x: human.x, y: human.y, life: 1.0 });
        if (humanTrail.length > TRAIL_MAX) humanTrail.shift();
      }
      // Spawn echo ring on fire
      if (human.shotFlash > 0.9) {
        echoRings.push({ x: human.x, y: human.y, radius: 8, life: 1.0 });
      }
    }

    // Decay trail
    for (let i = humanTrail.length - 1; i >= 0; i--) {
      humanTrail[i].life -= 0.045;
      if (humanTrail[i].life <= 0) humanTrail.splice(i, 1);
    }

    // Decay echo rings
    for (let i = echoRings.length - 1; i >= 0; i--) {
      echoRings[i].life -= 0.06;
      echoRings[i].radius += 4;
      if (echoRings[i].life <= 0) echoRings.splice(i, 1);
    }

    // Draw trail (behind players)
    const teamColor0 = C.TEAM_COLORS[0];
    for (const dot of humanTrail) {
      const a = dot.life * 0.4;
      ctx.fillStyle = `rgba(59, 217, 255, ${a})`;
      ctx.beginPath();
      ctx.arc(dot.x, dot.y, 3 + dot.life * 3, 0, Math.PI * 2);
      ctx.fill();
    }

    // Draw echo rings
    for (const ring of echoRings) {
      ctx.strokeStyle = `rgba(255, 255, 255, ${ring.life * 0.5})`;
      ctx.lineWidth = 1.5 + ring.life;
      ctx.beginPath();
      // Octagonal ring
      for (let i = 0; i < 8; i++) {
        const a = (i / 8) * Math.PI * 2 - Math.PI / 8;
        const px = ring.x + Math.cos(a) * ring.radius;
        const py = ring.y + Math.sin(a) * ring.radius;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.stroke();
    }

    for (const player of state.players) {
      if (!player.alive) {
        drawRespawnMarker(ctx, player);
        continue;
      }

      const teamColor = C.TEAM_COLORS[player.team];
      const bodyColor = player.isHuman ? C.HUMAN_CORE : teamColor.primary;
      const outlineColor = player.isHuman ? teamColor.primary : teamColor.accent;
      const angle = Math.atan2(player.aimY, player.aimX);
      const invulnAlpha = player.invulnTimer > 0 ? 0.35 + 0.25 * Math.sin(state.time * 12) : 1;

      // ── Aim line (human only) ──────────────────────────────────
      if (player.isHuman && state.cursorPos) {
        const dx = state.cursorPos.x - player.x;
        const dy = state.cursorPos.y - player.y;
        const len = Math.hypot(dx, dy);
        if (len > 1) {
          const nx = dx / len, ny = dy / len;
          const lineLen = Math.min(180, len * 0.6);
          ctx.save();
          // Fade from bright near player to transparent at end
          const grad = ctx.createLinearGradient(
            player.x + nx * 22, player.y + ny * 22,
            player.x + nx * (22 + lineLen), player.y + ny * (22 + lineLen));
          grad.addColorStop(0, 'rgba(255, 255, 255, 0.4)');
          grad.addColorStop(1, 'rgba(255, 255, 255, 0.05)');
          ctx.strokeStyle = grad;
          ctx.lineWidth = 2;
          ctx.setLineDash([6, 4]);
          ctx.beginPath();
          ctx.moveTo(player.x + nx * 22, player.y + ny * 22);
          ctx.lineTo(player.x + nx * (22 + lineLen), player.y + ny * (22 + lineLen));
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.restore();
        }
      }

      const boosted = player.fireRateBoost > 0;
      const rbw = state.time * 6;

      ctx.save();
      ctx.translate(player.x, player.y);
      ctx.rotate(angle);
      ctx.globalAlpha = invulnAlpha;
      ctx.shadowBlur = boosted ? 28 : 18;
      ctx.shadowColor = boosted ? rainbow(rbw, 0.9) : (player.isHuman ? teamColor.primary : teamColor.glow);
      ctx.fillStyle = boosted ? rainbow(rbw) : bodyColor;
      ctx.strokeStyle = boosted ? rainbow(rbw + 1.5) : outlineColor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(18, 0);
      ctx.lineTo(-12, -12);
      ctx.lineTo(-4, 0);
      ctx.lineTo(-12, 12);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      if (player.shotFlash > 0) {
        ctx.strokeStyle = withAlpha(teamColor.accent, player.shotFlash);
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(4, 0);
        ctx.lineTo(26 + player.shotFlash * 10, 0);
        ctx.stroke();
      }

      ctx.fillStyle = player.isHuman ? teamColor.accent : "#f7fbff";
      ctx.beginPath();
      ctx.arc(24, 0, 2.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      // ── Broken ring reticle (human only) ─────────────────────
      if (player.isHuman && player.alive) {
        const reticleRadius = C.PLAYER_RADIUS + 14;
        const segCount = 4;
        const gap = 0.3; // radians gap between segments
        const segArc = (Math.PI * 2 / segCount) - gap;
        const spin = state.time * 0.4; // slow rotation

        ctx.save();
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
        ctx.lineWidth = 1.5;
        ctx.shadowBlur = 6;
        ctx.shadowColor = 'rgba(255, 255, 255, 0.3)';
        for (let i = 0; i < segCount; i++) {
          const startAngle = spin + (i / segCount) * Math.PI * 2;
          ctx.beginPath();
          ctx.arc(player.x, player.y, reticleRadius, startAngle, startAngle + segArc);
          ctx.stroke();
        }
        ctx.shadowBlur = 0;
        ctx.restore();
      }

      drawPlayerHealth(ctx, player, teamColor);
    }
  }

  function drawRespawnMarker(ctx, player) {
    const teamColor = C.TEAM_COLORS[player.team].primary;
    const pulse = 0.5 + 0.5 * Math.sin(player.respawnTimer * 10);
    ctx.strokeStyle = withAlpha(teamColor, 0.25 + pulse * 0.25);
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(player.x, player.y, 14 + pulse * 8, 0, Math.PI * 2);
    ctx.stroke();
  }

  function drawPlayerHealth(ctx, player, teamColor) {
    if (!player.isHuman) {
      return;
    }

    const healthRatio = M.clamp(player.hp / C.PLAYER_MAX_HP, 0, 1);
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(player.x, player.y, player.radius + 8, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = player.isHuman ? teamColor.primary : teamColor.accent;
    ctx.beginPath();
    ctx.arc(
      player.x,
      player.y,
      player.radius + 8,
      -Math.PI / 2,
      -Math.PI / 2 + Math.PI * 2 * healthRatio
    );
    ctx.stroke();

    if (player.hurtFlash > 0) {
      ctx.strokeStyle = `rgba(255, 255, 255, ${player.hurtFlash * 0.8})`;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(player.x, player.y, player.radius + 12, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  function drawBall(ctx, state) {
    const ball = state.ball;
    const speed = M.length(ball.vx, ball.vy);
    const normalizedSpeed = M.clamp(speed / 700, 0, 1);
    const charged = ball.charged;
    const chargePulse = charged ? 0.5 + 0.5 * Math.sin(state.time * 8) : 0;
    const pulse = 0.5 + 0.5 * Math.sin(state.time * (C.BALL_PULSE_BASE + normalizedSpeed * C.BALL_PULSE_SPEED_BONUS));
    const radius = ball.radius + pulse * (3 + normalizedSpeed * 8) + (charged ? chargePulse * 4 : 0);

    const rbw = state.time * 5;
    const glow = ctx.createRadialGradient(ball.x, ball.y, 0, ball.x, ball.y, radius * 2.4);
    if (charged) {
      glow.addColorStop(0, rainbow(rbw, 0.98));
      glow.addColorStop(0.25, rainbow(rbw + 0.5, 0.85));
      glow.addColorStop(0.65, rainbow(rbw + 1.0, 0.25 + chargePulse * 0.15));
      glow.addColorStop(1, rainbow(rbw + 1.5, 0));
    } else {
      glow.addColorStop(0, `rgba(251, 254, 255, ${0.95})`);
      glow.addColorStop(0.25, `rgba(210, 247, 255, ${0.85})`);
      glow.addColorStop(0.65, `rgba(130, 223, 255, ${0.16 + normalizedSpeed * 0.08})`);
      glow.addColorStop(1, "rgba(130, 223, 255, 0)");
    }
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(ball.x, ball.y, radius * 2.1, 0, Math.PI * 2);
    ctx.fill();

    ctx.shadowBlur = 32 + ball.hitFlash * 28 + (charged ? 20 : 0);
    ctx.shadowColor = charged ? rainbow(rbw, 0.95) : "rgba(218, 247, 255, 0.95)";
    ctx.fillStyle = charged ? rainbow(rbw) : "#f8fdff";
    ctx.beginPath();
    ctx.arc(ball.x, ball.y, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;

    ctx.strokeStyle = charged
      ? rainbow(rbw + 2, 0.6 + chargePulse * 0.3)
      : `rgba(255,255,255,${0.45 + ball.hitFlash * 0.35})`;
    ctx.lineWidth = charged ? 3 : 2.5;
    ctx.beginPath();
    ctx.arc(ball.x, ball.y, radius + 6 + normalizedSpeed * 6, 0, Math.PI * 2);
    ctx.stroke();
  }

  // ── Goalie punt arrow ────────────────────────────────────────────

  function drawPuntArrow(ctx, state) {
    const ball = state.ball;
    const goalie = state.players[ball.grabbedBy];
    if (!goalie) return;

    const baseAngle = goalie.team === 0 ? 0 : Math.PI;
    const angle = baseAngle + ball.puntAngle;
    const len = 80;
    const ready = ball.puntReady;
    const color = ready ? 'rgba(80, 255, 80, 0.9)' : 'rgba(255, 255, 255, 0.6)';

    ctx.save();
    ctx.translate(ball.x, ball.y);
    ctx.rotate(angle);

    // Arrow shaft
    ctx.strokeStyle = color;
    ctx.lineWidth = ready ? 4 : 3;
    ctx.shadowBlur = ready ? 12 : 6;
    ctx.shadowColor = ready ? 'rgba(80, 255, 80, 0.6)' : 'rgba(255, 255, 255, 0.3)';
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(len, 0);
    ctx.stroke();

    // Arrow head
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(len + 12, 0);
    ctx.lineTo(len - 4, -8);
    ctx.lineTo(len - 4, 8);
    ctx.closePath();
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.restore();
  }

  // ── HUD ─────────────────────────────────────────────────────────

  function drawHud(ctx, state) {
    drawTopBar(ctx, state);
    drawCenterAnnouncement(ctx, state);
    drawBottomBar(ctx, state);
    if (state.phase === "finished") {
      drawWinnerPlate(ctx, state);
    }
  }

  function drawTopBar(ctx, state) {
    ctx.save();
    ctx.fillStyle = "rgba(8, 14, 24, 0.74)";
    ctx.strokeStyle = "rgba(160, 195, 235, 0.15)";
    roundRect(ctx, 34, 24, C.FIELD_WIDTH - 68, 78, 20);
    ctx.fill();
    ctx.stroke();

    const timerText = state.phase === "finished"
      ? "FINAL"
      : state.postRegulation
        ? "SD"
        : formatTime(state.timeRemaining);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "700 30px Trebuchet MS";
    ctx.fillStyle = C.TEXT_PRIMARY;
    ctx.fillText(timerText, C.CENTER_X, 64);

    ctx.font = "700 18px Trebuchet MS";
    ctx.fillStyle = C.TEAM_COLORS[0].primary;
    ctx.fillText(state.score[0], C.CENTER_X - 160, 64);
    ctx.fillStyle = C.TEAM_COLORS[1].primary;
    ctx.fillText(state.score[1], C.CENTER_X + 160, 64);

    ctx.font = "700 14px Trebuchet MS";
    ctx.fillStyle = C.TEXT_MUTED;
    ctx.fillText("BLUE", C.CENTER_X - 220, 64);
    ctx.fillText("PINK", C.CENTER_X + 220, 64);

    if (state.postRegulation && state.phase !== "finished") {
      ctx.font = "700 12px Trebuchet MS";
      ctx.fillStyle = "rgba(255, 236, 151, 0.9)";
      ctx.fillText("NEXT GOAL WINS", C.CENTER_X, 88);
    }

    const human = state.players.find((player) => player.id === state.humanPlayerId);
    ctx.textAlign = "left";
    ctx.font = "700 12px Trebuchet MS";
    ctx.fillStyle = C.TEXT_MUTED;
    ctx.fillText("YOU", 64, 48);
    ctx.fillStyle = C.HUMAN_CORE;
    ctx.fillRect(64, 58, 180, 8);
    ctx.fillStyle = C.TEAM_COLORS[0].primary;
    ctx.fillRect(64, 58, 180 * (human ? human.hp / C.PLAYER_MAX_HP : 0), 8);
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.strokeRect(64, 58, 180, 8);
    ctx.restore();
  }

  function drawCenterAnnouncement(ctx, state) {
    if (state.announcement.timer <= 0) {
      return;
    }

    const alpha = Math.min(1, state.announcement.timer / C.HUD_MESSAGE_TIME);
    ctx.save();
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "800 36px Trebuchet MS";
    ctx.fillStyle = `rgba(245, 251, 255, ${alpha})`;
    ctx.shadowBlur = 20;
    ctx.shadowColor = "rgba(255,255,255,0.2)";
    ctx.fillText(state.announcement.text, C.CENTER_X, 144);
    ctx.restore();
  }

  function drawBottomBar(ctx, state) {
    ctx.save();
    ctx.font = "700 12px Trebuchet MS";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "rgba(220, 235, 255, 0.46)";
    ctx.fillText("HIT BALL TO HEAL", C.CENTER_X, C.FIELD_HEIGHT - 34);
    ctx.restore();
  }

  function drawWinnerPlate(ctx, state) {
    ctx.save();
    ctx.fillStyle = "rgba(4, 8, 14, 0.76)";
    roundRect(ctx, C.CENTER_X - 240, C.CENTER_Y - 86, 480, 172, 26);
    ctx.fill();
    ctx.strokeStyle = state.winner === null ? "rgba(255,255,255,0.15)" : C.TEAM_COLORS[state.winner].primary;
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "800 40px Trebuchet MS";
    ctx.fillStyle = state.winner === null ? C.TEXT_PRIMARY : C.TEAM_COLORS[state.winner].accent;
    ctx.fillText(state.announcement.text, C.CENTER_X, C.CENTER_Y - 18);

    ctx.font = "700 16px Trebuchet MS";
    ctx.fillStyle = C.TEXT_MUTED;
    ctx.fillText("PRESS R TO RESET THE MATCH", C.CENTER_X, C.CENTER_Y + 34);
    ctx.restore();
  }

  // ── Helpers ─────────────────────────────────────────────────────

  function roundRect(ctx, x, y, width, height, radius) {
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + width, y, x + width, y + height, radius);
    ctx.arcTo(x + width, y + height, x, y + height, radius);
    ctx.arcTo(x, y + height, x, y, radius);
    ctx.arcTo(x, y, x + width, y, radius);
    ctx.closePath();
  }

  function formatTime(seconds) {
    const whole = Math.ceil(seconds);
    const mins = Math.floor(whole / 60);
    const secs = whole % 60;
    return `${mins}:${String(secs).padStart(2, "0")}`;
  }

  function withAlpha(color, alpha) {
    if (color.startsWith("rgba")) {
      return color.replace(/rgba\(([^)]+),[^,]+\)$/, (_, prefix) => `rgba(${prefix}, ${alpha})`);
    }
    if (color.startsWith("rgb(")) {
      const body = color.slice(4, -1);
      return `rgba(${body}, ${alpha})`;
    }
    return color;
  }

  PP.rendering = { createRenderer };
})();
