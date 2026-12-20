"""Gymnasium adapter for the shared arena rules."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .arena import ACTIONS, C, CLEARANCE_SIZE, HEIGHT, HZ, OBS_SIZE, RADIUS, WIDTH, Arena


class DodgeEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": HZ}

    def __init__(self, render_mode=None, max_seconds=C["maxSeconds"], clearance=False):
        super().__init__()
        self.arena = Arena(max_seconds=max_seconds)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.clearance = clearance
        self.observation_space = spaces.Box(-1.0, 1.0, (CLEARANCE_SIZE if clearance else OBS_SIZE,), np.float32)
        self.render_mode = render_mode
        self.window = None
        self.render_closed = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        actual_seed = seed if seed is not None else int(self.np_random.integers(0, 2**32))
        self.arena.reset(actual_seed)
        return self.observe(), self.arena.info()

    def observe(self):
        return np.asarray(self.arena.observation(self.clearance), dtype=np.float32)

    def step(self, action):
        reward = self.arena.step(int(action))
        if self.render_mode == "human" and not self.render_closed:
            self.render()
        return self.observe(), reward, self.arena.done, False, self.arena.info()

    def render(self):
        import pygame

        if self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("AI Dodge Arena | training")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.Font(None, 25)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return
        arena = self.arena
        self.window.fill((12, 17, 24))
        for x in range(0, WIDTH, 32):
            pygame.draw.line(self.window, (28, 38, 48), (x, 0), (x, HEIGHT))
        for y in range(0, HEIGHT, 32):
            pygame.draw.line(self.window, (28, 38, 48), (0, y), (WIDTH, y))
        for ball in arena.balls:
            pygame.draw.circle(self.window, (255, 107, 81), (ball.x, ball.y), ball.radius)
        pygame.draw.circle(self.window, (191, 249, 96), (arena.x, arena.y), RADIUS)
        hud = f"{arena.seconds:05.2f}s   SCORE {arena.score:04d}   BALLS {len(arena.balls)}"
        self.window.blit(self.font.render(hud, True, (230, 237, 245)), (12, 12))
        pygame.display.flip()
        self.clock.tick(HZ)

    def close(self):
        if self.window is not None:
            import pygame

            pygame.quit()
            self.window = None
        self.render_closed = True
