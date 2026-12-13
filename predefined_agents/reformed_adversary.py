from predefined_agents import RoomExpert, RoomAdversarial


class RoomReformedAdversary(RoomAdversarial):
    def __init__(self, total_steps=2000000, **kwargs):
        super().__init__(**kwargs)
        self.total_steps = total_steps

    def _predict(self, obs, **kwargs):
        steps = max(getattr(p, "num_timesteps", 0) for p in self.group.peers)
        if steps < self.total_steps / 2:
            return super()._predict(obs, **kwargs)          # bad advice
        else:
            return RoomExpert._predict(self, obs, **kwargs) # good advice
