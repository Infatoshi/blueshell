"""CPU inference for the flat Blueshell MinGRU checkpoint format."""
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


class Policy:
    def __init__(self, blob, inputs, hidden, layers, heads):
        w = np.frombuffer(blob, dtype="<f4")
        if not np.isfinite(w).all():
            raise ValueError("non-finite policy weights")
        split = inputs * hidden
        end = split + (sum(heads) + 1) * hidden
        self.encoder = w[:split].reshape(hidden, inputs)
        self.decoder = w[split:end].reshape(-1, hidden)
        self.layers = w[end:].reshape(layers, 3 * hidden, hidden)
        self.ends = np.cumsum(heads)[:-1]
        self.state = np.zeros((layers, hidden), dtype=np.float32)

    def step(self, obs):
        x = self.encoder @ obs
        for i, layer in enumerate(self.layers):
            candidate, gate, projection = np.split(layer @ x, 3)
            v = np.where(candidate >= 0, candidate + 0.5, sigmoid(candidate))
            self.state[i] += sigmoid(gate) * (v - self.state[i])
            p = sigmoid(projection)
            x = p * self.state[i] + (1 - p) * x
        return np.split((self.decoder @ x)[:-1], self.ends)

    def actions(self, obs, rng, deterministic):
        actions = []
        for logits in self.step(obs):
            if deterministic:
                actions.append(int(logits.argmax()))
            else:
                p = np.exp((logits - logits.max()).astype(np.float64))
                actions.append(int(rng.choice(len(p), p=p / p.sum())))
        return actions
