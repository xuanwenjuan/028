import numpy as np


class RLSEqualizer:
    def __init__(self, filter_length: int = 11, forgetting_factor: float = 0.99, delta: float = 1.0):
        self.filter_length = filter_length
        self.forgetting_factor = forgetting_factor
        self.delta = delta

    def equalize(self, received: np.ndarray, training_symbols: np.ndarray | None = None) -> dict:
        n_samples = len(received)
        weights = np.zeros(self.filter_length, dtype=np.float64)
        P = (1.0 / self.delta) * np.eye(self.filter_length, dtype=np.float64)
        output = np.zeros(n_samples, dtype=np.float64)
        error_history = np.zeros(n_samples, dtype=np.float64)
        convergence_idx = n_samples

        for n in range(self.filter_length - 1, n_samples):
            x = received[n - self.filter_length + 1 : n + 1][::-1].copy()
            y = np.dot(weights, x)
            output[n] = y

            if training_symbols is not None and n < len(training_symbols):
                desired = training_symbols[n]
            else:
                desired = np.sign(y) if abs(y) > 1e-12 else 0.0

            e = desired - y
            error_history[n] = e

            Pi_x = P @ x
            denom = self.forgetting_factor + np.dot(x, Pi_x)
            if abs(denom) < 1e-15:
                denom = 1e-15
            k = Pi_x / denom
            weights = weights + k * e
            P = (1.0 / self.forgetting_factor) * (P - np.outer(k, Pi_x))

        mse = error_history**2
        window = max(self.filter_length * 2, 50)
        for i in range(window, n_samples):
            local_mse = np.mean(mse[i - window : i])
            if local_mse < 0.1 and i < convergence_idx:
                convergence_idx = i
                break

        convergence_time = float(convergence_idx) / n_samples

        return {
            "output": output,
            "error_history": error_history,
            "mse_history": mse,
            "convergence_time": convergence_time,
            "final_weights": weights.copy(),
        }
