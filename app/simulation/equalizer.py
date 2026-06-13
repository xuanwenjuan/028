import numpy as np


class RLSEqualizer:
    def __init__(
        self,
        filter_length: int = 11,
        forgetting_factor: float = 0.998,
        delta: float = 1.0,
        adaptive_lambda: bool = True,
        lambda_min: float = 0.95,
        lambda_max: float = 0.9995,
        anomaly_ratio: float = 2.5,
        decrease_step: float = 0.02,
        increase_step: float = 0.002,
        alpha_short: float = 0.08,
        alpha_long: float = 0.005,
    ):
        self.filter_length = filter_length
        self.forgetting_factor = forgetting_factor
        self.delta = delta
        self.adaptive_lambda = adaptive_lambda
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.anomaly_ratio = anomaly_ratio
        self.decrease_step = decrease_step
        self.increase_step = increase_step
        self.alpha_short = alpha_short
        self.alpha_long = alpha_long

    def _compute_adaptive_lambda(
        self, current_lambda: float, error: float,
        short_term_power: float, long_term_power: float,
    ) -> tuple[float, float, float]:
        e_sq = error**2
        short_term_power = (1.0 - self.alpha_short) * short_term_power + self.alpha_short * e_sq
        long_term_power = (1.0 - self.alpha_long) * long_term_power + self.alpha_long * e_sq
        if long_term_power < 1e-12:
            long_term_power = 1e-12

        ratio = short_term_power / long_term_power

        if ratio > self.anomaly_ratio:
            new_lambda = current_lambda - self.decrease_step
        elif ratio < self.anomaly_ratio * 0.5:
            new_lambda = current_lambda + self.increase_step
        else:
            new_lambda = current_lambda

        new_lambda = max(self.lambda_min, min(self.lambda_max, new_lambda))
        return new_lambda, short_term_power, long_term_power

    def equalize(self, received: np.ndarray, training_symbols: np.ndarray | None = None) -> dict:
        n_samples = len(received)
        weights = np.zeros(self.filter_length, dtype=np.float64)
        P = (1.0 / self.delta) * np.eye(self.filter_length, dtype=np.float64)
        output = np.zeros(n_samples, dtype=np.float64)
        error_history = np.zeros(n_samples, dtype=np.float64)
        convergence_idx = n_samples

        use_adaptive = self.adaptive_lambda
        lam = self.forgetting_factor
        short_term_power = 1.0
        long_term_power = 1.0
        lambda_history = np.zeros(n_samples, dtype=np.float64)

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

            if use_adaptive:
                lam, short_term_power, long_term_power = self._compute_adaptive_lambda(
                    lam, e, short_term_power, long_term_power
                )
            lambda_history[n] = lam

            Pi_x = P @ x
            denom = lam + np.dot(x, Pi_x)
            if abs(denom) < 1e-15:
                denom = 1e-15
            k = Pi_x / denom
            weights = weights + k * e
            P = (1.0 / lam) * (P - np.outer(k, Pi_x))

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
            "final_lambda": float(lam),
            "lambda_history": lambda_history,
        }
