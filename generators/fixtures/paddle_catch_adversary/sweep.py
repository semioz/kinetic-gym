def act(obs):
    return [0.4 if obs["t"] < 0.3 else -0.4]
