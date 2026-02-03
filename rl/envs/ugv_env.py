import gym
from gym import spaces
import numpy as np


class UGVEnv(gym.Env):
    """
    Simple 2D navigation environment for a ground robot (UGV).

    State (obs vector, shape (9,)):
        [x, y, goal_x, goal_y, dx, dy, vx, vy, dist]

        where:
            dx = goal_x - x
            dy = goal_y - y
            dist = sqrt(dx^2 + dy^2)

    Action (shape (2,)):
        [ax, ay] in [-1, 1]  (normalized accelerations)

    The agent is rewarded for moving closer to the goal and penalized
    for being far, taking too long, or moving with large velocities.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        world_size: float = 5.0,
        max_episode_steps: int = 250,
        goal_radius: float = 0.2,
        dt: float = 0.1,
        max_speed: float = 2.0,
        max_accel: float = 1.0,
        seed: int | None = None,
    ):
        super().__init__()

        self.world_size = float(world_size)
        self.max_episode_steps = int(max_episode_steps)
        self.goal_radius = float(goal_radius)
        self.dt = float(dt)
        self.max_speed = float(max_speed)
        self.max_accel = float(max_accel)

        # Agent state
        self.x = 0.0
        self.y = 0.0
        self.vx = 0.0
        self.vy = 0.0

        # Goal state
        self.goal_x = 0.0
        self.goal_y = 0.0

        # Bookkeeping
        self.step_count = 0
        self.prev_dist = 0.0

        # Observation: [x, y, goal_x, goal_y, dx, dy, vx, vy, dist]
        # We can be conservative and allow fairly large ranges.
        high = np.array(
            [
                self.world_size,  # x
                self.world_size,  # y
                self.world_size,  # goal_x
                self.world_size,  # goal_y
                2 * self.world_size,  # dx
                2 * self.world_size,  # dy
                self.max_speed,  # vx
                self.max_speed,  # vy
                2 * self.world_size,  # dist
            ],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        # Actions: normalized accelerations in x and y
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # Optional seeding
        self.np_random, _ = gym.utils.seeding.np_random(seed)

    # -----------------------------------------------------
    # Helper methods
    # -----------------------------------------------------
    def _sample_goal(self):
        """
        Sample a random goal within the world bounds,
        avoiding being too close to the origin.
        """
        min_goal_dist = self.world_size * 0.3

        while True:
            gx = self.np_random.uniform(-self.world_size, self.world_size)
            gy = self.np_random.uniform(-self.world_size, self.world_size)
            if np.sqrt(gx**2 + gy**2) > min_goal_dist:
                break

        self.goal_x = gx
        self.goal_y = gy

    def _get_obs(self) -> np.ndarray:
        dx = self.goal_x - self.x
        dy = self.goal_y - self.y
        dist = np.sqrt(dx**2 + dy**2)

        obs = np.array(
            [self.x, self.y, self.goal_x, self.goal_y, dx, dy, self.vx, self.vy, dist],
            dtype=np.float32,
        )
        return obs

    # -----------------------------------------------------
    # Gym API: reset & step
    # -----------------------------------------------------
    def reset(self):
        """Reset the environment and return initial observation."""
        self.step_count = 0

        # Start near the origin
        self.x = float(self.np_random.uniform(-0.5, 0.5))
        self.y = float(self.np_random.uniform(-0.5, 0.5))

        # Zero initial velocity
        self.vx = 0.0
        self.vy = 0.0

        # Sample a random goal
        self._sample_goal()

        # Initialize previous distance
        dx = self.goal_x - self.x
        dy = self.goal_y - self.y
        self.prev_dist = float(np.sqrt(dx**2 + dy**2))

        return self._get_obs()

    def step(self, action):
        """
        Apply action and advance the simulation by one step.

        Returns:
            obs, reward, done, info
        """
        self.step_count += 1

        # Clip action to valid range
        action = np.clip(action, self.action_space.low, self.action_space.high)
        ax = float(action[0]) * self.max_accel
        ay = float(action[1]) * self.max_accel

        # Update velocity
        self.vx += ax * self.dt
        self.vy += ay * self.dt

        # Clip velocity
        speed = np.sqrt(self.vx**2 + self.vy**2)
        if speed > self.max_speed:
            scale = self.max_speed / (speed + 1e-8)
            self.vx *= scale
            self.vy *= scale

        # Update position
        self.x += self.vx * self.dt
        self.y += self.vy * self.dt

        # Clip position to world bounds
        self.x = float(np.clip(self.x, -self.world_size, self.world_size))
        self.y = float(np.clip(self.y, -self.world_size, self.world_size))

        # Compute new distances
        dx = self.goal_x - self.x
        dy = self.goal_y - self.y
        dist = float(np.sqrt(dx**2 + dy**2))

        # -------------------------
        # Reward shaping
        # -------------------------
        progress = self.prev_dist - dist  # >0 if we got closer

        reward = 0.0
        reward += 1.0 * progress          # reward for moving closer
        reward -= 0.01 * dist             # penalty for being far away
        reward -= 0.001 * (self.vx**2 + self.vy**2)  # penalize large velocities
        reward -= 0.001                   # small step penalty

        done = False
        info = {}

        # Success condition
        if dist < self.goal_radius:
            reward += 50.0
            done = True
            info["is_success"] = True

        # Episode timeout
        if self.step_count >= self.max_episode_steps:
            done = True
            info["time_limit_reached"] = True

        self.prev_dist = dist

        return self._get_obs(), float(reward), bool(done), info

    def render(self, mode="human"):
        # Simple text render; can be extended later (e.g. matplotlib)
        print(
            f"UGV | pos=({self.x:.2f}, {self.y:.2f})  "
            f"vel=({self.vx:.2f}, {self.vy:.2f})  "
            f"goal=({self.goal_x:.2f}, {self.goal_y:.2f})"
        )

    def close(self):
        pass
