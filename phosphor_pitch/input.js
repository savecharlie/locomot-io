(() => {
  const PP = window.PhosphorPitch || (window.PhosphorPitch = {});
  const C = PP.constants;

  function createInputSystem(canvas) {
    const state = {
      keys: Object.create(null),
      mouse: {
        x: C.CENTER_X,
        y: C.CENTER_Y,
        down: false,
        inside: false,
        activeTimer: 0,
      },
      gamepadAim: { x: 1, y: 0, active: false },
      gamepadAimMagnitude: 0,
      gamepadMove: { x: 0, y: 0 },
      gamepadFire: false,
      gamepadActiveTimer: 0,
      gamepadConnected: false,
      lastAim: { x: 1, y: 0 },
      resetPressed: false,
      rect: null,
    };

    function refreshRect() {
      state.rect = canvas.getBoundingClientRect();
    }

    function clampAxis(value) {
      if (Math.abs(value) < 0.14) {
        return 0;
      }

      return Math.max(-1, Math.min(1, value));
    }

    function normalize(x, y, fallbackX = 0, fallbackY = 0) {
      const length = Math.hypot(x, y);
      if (length < 0.0001) {
        return { x: fallbackX, y: fallbackY };
      }

      return { x: x / length, y: y / length };
    }

    function updateMousePosition(event) {
      if (!state.rect) {
        refreshRect();
      }

      const rect = state.rect;
      const scaleX = C.FIELD_WIDTH / rect.width;
      const scaleY = C.FIELD_HEIGHT / rect.height;
      state.mouse.x = (event.clientX - rect.left) * scaleX;
      state.mouse.y = (event.clientY - rect.top) * scaleY;
      state.mouse.inside = true;
      state.mouse.activeTimer = 4;
    }

    window.addEventListener("resize", refreshRect);
    window.addEventListener("keydown", (event) => {
      state.keys[event.code] = true;
      if (event.code === "KeyR") {
        state.resetPressed = true;
      }
    });
    window.addEventListener("keyup", (event) => {
      state.keys[event.code] = false;
    });

    canvas.addEventListener("mousemove", updateMousePosition);
    canvas.addEventListener("mousedown", (event) => {
      updateMousePosition(event);
      state.mouse.down = event.button === 0;
    });
    canvas.addEventListener("mouseup", (event) => {
      if (event.button === 0) {
        state.mouse.down = false;
      }
    });
    canvas.addEventListener("mouseleave", () => {
      state.mouse.inside = false;
    });

    refreshRect();

    return {
      update(dt) {
        state.mouse.activeTimer = Math.max(0, state.mouse.activeTimer - dt);
        state.gamepadActiveTimer = Math.max(0, state.gamepadActiveTimer - dt);
        state.gamepadAim.active = false;
        state.gamepadAimMagnitude = 0;
        state.gamepadFire = false;
        state.gamepadMove.x = 0;
        state.gamepadMove.y = 0;
        state.gamepadConnected = false;

        const gamepads = navigator.getGamepads ? navigator.getGamepads() : [];
        const pad = gamepads && gamepads[0];

        if (pad) {
          state.gamepadConnected = true;

          const stickMoveX = clampAxis(pad.axes[0] || 0);
          const stickMoveY = clampAxis(pad.axes[1] || 0);
          const dpadX =
            (pad.buttons[15] && pad.buttons[15].pressed ? 1 : 0) -
            (pad.buttons[14] && pad.buttons[14].pressed ? 1 : 0);
          const dpadY =
            (pad.buttons[13] && pad.buttons[13].pressed ? 1 : 0) -
            (pad.buttons[12] && pad.buttons[12].pressed ? 1 : 0);

          state.gamepadMove.x = stickMoveX || dpadX;
          state.gamepadMove.y = stickMoveY || dpadY;

          const aimX = clampAxis(pad.axes[2] || 0);
          const aimY = clampAxis(pad.axes[3] || 0);
          state.gamepadAimMagnitude = Math.hypot(aimX, aimY);
          if (state.gamepadAimMagnitude > 0.25) {
            const aim = normalize(aimX, aimY, state.lastAim.x, state.lastAim.y);
            state.gamepadAim.x = aim.x;
            state.gamepadAim.y = aim.y;
            state.gamepadAim.active = true;
          }

          state.gamepadFire = Boolean(
            (pad.buttons[7] && pad.buttons[7].pressed) ||
            (pad.buttons[5] && pad.buttons[5].pressed) ||
            (pad.buttons[0] && pad.buttons[0].pressed) ||
            (pad.buttons[1] && pad.buttons[1].pressed)
          );

          if (
            state.gamepadAim.active ||
            Math.hypot(state.gamepadMove.x, state.gamepadMove.y) > 0.1 ||
            state.gamepadFire
          ) {
            state.gamepadActiveTimer = 1.2;
          }

          if ((pad.buttons[9] && pad.buttons[9].pressed) || (pad.buttons[3] && pad.buttons[3].pressed)) {
            state.resetPressed = true;
          }
        }
      },

      getCommand(player) {
        let moveX = 0;
        let moveY = 0;

        if (state.keys.KeyW || state.keys.ArrowUp) {
          moveY -= 1;
        }
        if (state.keys.KeyS || state.keys.ArrowDown) {
          moveY += 1;
        }
        if (state.keys.KeyA || state.keys.ArrowLeft) {
          moveX -= 1;
        }
        if (state.keys.KeyD || state.keys.ArrowRight) {
          moveX += 1;
        }

        if (Math.hypot(state.gamepadMove.x, state.gamepadMove.y) > Math.hypot(moveX, moveY)) {
          moveX = state.gamepadMove.x;
          moveY = state.gamepadMove.y;
        }

        const move = normalize(moveX, moveY, 0, 0);

        const usingGamepad = state.gamepadActiveTimer > 0;
        const autoFireFromAim = state.gamepadAimMagnitude > 0.38;

        let aim;
        if (state.gamepadAim.active) {
          aim = { x: state.gamepadAim.x, y: state.gamepadAim.y };
        } else if (usingGamepad && state.gamepadConnected) {
          aim = { x: state.lastAim.x, y: state.lastAim.y };
        } else if (state.mouse.activeTimer > 0 || state.mouse.inside || state.mouse.down) {
          aim = normalize(
            state.mouse.x - player.x,
            state.mouse.y - player.y,
            state.lastAim.x,
            state.lastAim.y
          );
        } else {
          aim = { x: state.lastAim.x, y: state.lastAim.y };
        }

        if (Math.hypot(aim.x, aim.y) > 0.1) {
          state.lastAim.x = aim.x;
          state.lastAim.y = aim.y;
        }

        return {
          moveX: move.x,
          moveY: move.y,
          aimX: state.lastAim.x,
          aimY: state.lastAim.y,
          fire: Boolean(
            state.mouse.down ||
            state.keys.Space ||
            (usingGamepad && (state.gamepadFire || autoFireFromAim))
          ),
        };
      },

      consumeReset() {
        const pressed = state.resetPressed;
        state.resetPressed = false;
        return pressed;
      },

      getCursorPos() {
        return { x: state.mouse.x, y: state.mouse.y };
      },
    };
  }

  PP.input = { createInputSystem };
})();
