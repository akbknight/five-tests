"""A neural net with one hidden layer, written out in numpy."""
import numpy as np


class Net:
    def __init__(self, inputs, hidden, outputs, seed=0):
        r = np.random.default_rng(seed)
        self.p = {"W1": r.normal(0, (2 / hidden) ** 0.5, (inputs, hidden)).astype(np.float32), "b1": np.zeros(hidden, np.float32),
                  "W2": r.normal(0, (1 / hidden) ** 0.5, (hidden, outputs)).astype(np.float32), "b2": np.zeros(outputs, np.float32)}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, X):
        hidden = np.maximum(X @ self.p["W1"] + self.p["b1"], 0)       # negative numbers become zero
        scores = hidden @ self.p["W2"] + self.p["b2"]
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        return hidden, scores / scores.sum(axis=1, keepdims=True)     # shares that add up to 1

    def loss(self, X, y):
        return -np.log(self.forward(X)[1][np.arange(len(y)), y]).mean()

    def slopes(self, X, y):
        """Backpropagation: how much each weight adds to the error."""
        hidden, share = self.forward(X)
        share[np.arange(len(y)), y] -= 1
        share /= len(y)
        back = (share @ self.p["W2"].T) * (hidden > 0)
        return {"W1": X.T @ back, "b1": back.sum(0), "W2": hidden.T @ share, "b2": share.sum(0)}

    def step(self, X, y, rate, shrink=1e-4):
        """One small move against the slopes (Adam)."""
        self.t += 1
        for k, g in self.slopes(X, y).items():
            g = np.asarray(g, dtype=np.float32)
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            self.p[k] -= rate * ((self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8) + (shrink * self.p[k] if k[0] == "W" else 0))

    def fit(self, X, y, rounds=12, batch=64, rate=0.003, seed=0):
        r = np.random.default_rng(seed)
        for _ in range(rounds):
            order = r.permutation(len(y))
            for i in range(0, len(y), batch):
                at = order[i:i + batch]
                self.step(X[at], y[at], rate)
        return self

    def predict(self, X):
        return self.forward(X)[1].argmax(axis=1)
