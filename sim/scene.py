"""Random 2.5D scenes: axis-aligned boxes with known height in front of the vehicle."""
from dataclasses import asdict, dataclass, field

import numpy as np

KINDS = ("curb", "pole", "pedestrian", "car")

# (min, max) per dimension; length is along x (driving direction), width along y.
SIZES = {
    "curb": {"length": (0.15, 0.30), "width": (1.5, 4.0), "height": (0.10, 0.20)},
    "pole": {"length": (0.06, 0.15), "width": (0.06, 0.15), "height": (1.0, 3.0)},
    "pedestrian": {"length": (0.30, 0.50), "width": (0.40, 0.60), "height": (1.40, 1.95)},
    "car": {"length": (3.8, 4.8), "width": (1.70, 1.95), "height": (1.35, 1.70)},
}


@dataclass
class Obstacle:
    obj_id: int
    kind: str
    x: float
    y: float
    length: float
    width: float
    height: float

    @property
    def lo2(self):
        return np.array([self.x - self.length / 2, self.y - self.width / 2])

    @property
    def hi2(self):
        return np.array([self.x + self.length / 2, self.y + self.width / 2])

    @property
    def lo3(self):
        return np.array([*self.lo2, 0.0])

    @property
    def hi3(self):
        return np.array([*self.hi2, self.height])

    def overlaps(self, other, margin=0.8):
        a_lo, a_hi, b_lo, b_hi = self.lo2, self.hi2, other.lo2, other.hi2
        return bool(np.all(a_lo - margin < b_hi) and np.all(b_lo - margin < a_hi))

    def to_dict(self):
        return asdict(self)


@dataclass
class Scene:
    scene_id: int
    temperature_c: float
    obstacles: list = field(default_factory=list)

    def to_dict(self):
        return {"scene_id": self.scene_id, "temperature_c": self.temperature_c,
                "obstacles": [o.to_dict() for o in self.obstacles]}


def generate_scene(scene_id, rng, n_min=2, n_max=5, x_range=(2.4, 14.0), y_range=(-5.0, 5.0),
                   temp_range=(-10.0, 35.0), max_tries=200):
    n = int(rng.integers(n_min, n_max + 1))
    obs, tries = [], 0
    while len(obs) < n and tries < max_tries:
        tries += 1
        kind = KINDS[int(rng.integers(len(KINDS)))]
        sz = SIZES[kind]
        l, w, h = (float(rng.uniform(*sz[k])) for k in ("length", "width", "height"))
        x = float(rng.uniform(x_range[0] + l / 2, x_range[1] - l / 2))
        y = float(rng.uniform(y_range[0] + w / 2, y_range[1] - w / 2))
        cand = Obstacle(len(obs), kind, x, y, l, w, h)
        if any(cand.overlaps(o) for o in obs):
            continue
        obs.append(cand)
    return Scene(int(scene_id), float(rng.uniform(*temp_range)), obs)
