import numpy as np
from predefined_agents.mujoco.mujoco_peer import HalfCheetahExpert, HalfCheetahAdversarial

class HalfCheetahIntermittentAdversary(HalfCheetahAdversarial):
    def __init__(self, bad_advice_prob=0.15, **kwargs):
        super().__init__(**kwargs)
        self.bad_advice_prob = bad_advice_prob

    def _predict(self, obs, **kwargs):
        if np.random.random() < self.bad_advice_prob:
            return super()._predict(obs, **kwargs)
        else:
            return HalfCheetahExpert._predict(self, obs, **kwargs)

class HalfCheetahIntermittentAdversary5(HalfCheetahIntermittentAdversary):
    def __init__(self, **kwargs):
        super().__init__(bad_advice_prob=0.05, **kwargs)


class HalfCheetahIntermittentAdversary25(HalfCheetahIntermittentAdversary):
    def __init__(self, **kwargs):
        super().__init__(bad_advice_prob=0.25, **kwargs)


class HalfCheetahIntermittentAdversary50(HalfCheetahIntermittentAdversary):
    def __init__(self, **kwargs):
        super().__init__(bad_advice_prob=0.5, **kwargs)


class HalfCheetahIntermittentAdversary75(HalfCheetahIntermittentAdversary):
    def __init__(self, **kwargs):
        super().__init__(bad_advice_prob=0.75, **kwargs)


class HalfCheetahIntermittentAdversary100(HalfCheetahIntermittentAdversary):
    def __init__(self, **kwargs):
        super().__init__(bad_advice_prob=1, **kwargs)