import numpy as np
import gymnasium as gym
from gymnasium import spaces


class UGVEnv(gym.Env):
    """
    Simple 2D ground vehicle navigation environment.

    - State is 9D:
        [x_n, y_n, vx_n, vy_n, dx_n, dy_n, dist_n, heading_x, heading_y]
    - Action is 2D:
        [steering, throttle], both in [-1, 1].
    """

    metadata = {"render_modes": []}

    def __init__(self, dt: float = 0.1, max_steps: int = 250, world_size: float = 10.0):
        super().__init__()

        self.dt = dt
        self.max_steps = max_steps
        self.world_size = world_size

        # Observation: 9 floats in [-1, 1] (approx)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(9,),
            dtype=np.float32,
        )

        # Actions: steering, throttle in [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )

        self.state = None  # [x, y, vx, vy, gx, gy]
        self.step_count = 0

    # ---------- Helpers ----------

    def _get_obs(self) -> np.ndarray:
        x, y, vx, vy, gx, gy = self.state

        dx = gx - x
        dy = gy - y
        dist = np.sqrt(dx**2 + dy**2) + 1e-6

        # Normalize position and velocity
        x_n = np.clip(x / self.world_size, -1.0, 1.0)
        y_n = np.clip(y / self.world_size, -1.0, 1.0)
        vx_n = np.clip(vx, -1.0, 1.0)
        vy_n = np.clip(vy, -1.0, 1.0)
        dx_n = np.clip(dx / self.world_size, -1.0, 1.0)
        dy_n = np.clip(dy / self.world_size, -1.0, 1.0)
        dist_n = np.clip(dist / (np.sqrt(2) * self.world_size), 0.0, 1.0)

        # Heading of velocity
        heading = np.arctan2(vy, vx + 1e-6)
        hx = np.cos(heading)
        hy = np.sin(heading)

        obs = np.array(
            [x_n, y_n, vx_n, vy_n, dx_n, dy_n, dist_n, hx, hy],
            dtype=np.float32,
        )
        return obs

    # ---------- Gymnasium API ----------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = np.random.default_rng(seed)

        # Start near origin
        x, y = rng.uniform(-2.0, 2.0, size=2)
        # Random goal in the world
        gx, gy = rng.uniform(-self.world_size / 2, self.world_size / 2, size=2)
        vx, vy = 0.0, 0.0

        self.state = np.array([x, y, vx, vy, gx, gy], dtype=np.float32)
        self.step_count = 0

        obs = self._get_obs()
        info = {}
        return obs, info

    def step(self, action):
        # Clip to action space
        action = np.clip(action, self.action_space.low, self.action_space.high)
        steering, throttle = float(action[0]), float(action[1])

        x, y, vx, vy, gx, gy = self.state

        # Simple kinematics:
        speed = np.sqrt(vx**2 + vy**2)
        heading = np.arctan2(vy, vx + 1e-6)

        heading += steering * 0.3  # steering changes heading
        speed += throttle * 0.1    # throttle changes speed
        speed = np.clip(speed, 0.0, 3.0)

        vx = speed * np.cos(heading)
        vy = speed * np.sin(heading)

        x += vx * self.dt
        y += vy * self.dt

        # Keep inside bounds
        x = np.clip(x, -self.world_size, self.world_size)
        y = np.clip(y, -self.world_size, self.world_size)

        self.state = np.array([x, y, vx, vy, gx, gy], dtype=np.float32)
        self.step_count += 1

        obs = self._get_obs()

        dx = gx - x
        dy = gy - y
        dist = np.sqrt(dx**2 + dy**2)

        # Reward: negative distance + small action penalty
        reward = -dist - 0.01 * float(np.sum(np.square(action)))

        terminated = dist < 0.3  # reached goal
        truncated = self.step_count >= self.max_steps
        info = {}

        return obs, reward, terminated, truncated, info

    def render(self):
        # No visualization for now
        pass

    def close(self):
        pass
