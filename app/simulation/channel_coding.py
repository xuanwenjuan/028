import numpy as np


class ConvolutionalCoder:
    def __init__(self, constraint_length: int = 7, polynomials: tuple | None = None):
        self.constraint_length = constraint_length
        self.memory = constraint_length - 1
        if polynomials is None:
            self.polynomials = (0o171, 0o133)
        else:
            self.polynomials = polynomials
        self.n_outputs = len(self.polynomials)
        self.n_states = 1 << self.memory
        self._build_trellis()

    def _build_trellis(self):
        self.next_states = np.zeros((self.n_states, 2), dtype=np.int64)
        self.outputs = np.zeros((self.n_states, 2, self.n_outputs), dtype=np.int8)

        poly_bits = []
        for p in self.polynomials:
            bits = [(p >> i) & 1 for i in range(self.constraint_length)]
            poly_bits.append(np.array(bits, dtype=np.int8))
        self.poly_bits = np.array(poly_bits)

        for state in range(self.n_states):
            for input_bit in (0, 1):
                s_bits = [(state >> i) & 1 for i in range(self.memory)]
                window = [input_bit] + s_bits
                window_arr = np.array(window, dtype=np.int8)
                out_bits = []
                for pb in self.poly_bits:
                    xor_sum = 0
                    for i in range(self.constraint_length):
                        xor_sum ^= (window_arr[i] & pb[i])
                    out_bits.append(int(xor_sum))
                self.outputs[state, input_bit] = np.array(out_bits, dtype=np.int8)
                new_state = (state >> 1) | ((input_bit & 1) << (self.memory - 1))
                self.next_states[state, input_bit] = new_state

    def encode(self, bits: np.ndarray) -> np.ndarray:
        n_bits = len(bits)
        tail_bits = np.append(bits, np.zeros(self.memory, dtype=np.int8))
        total = len(tail_bits)
        encoded = np.zeros(total * self.n_outputs, dtype=np.int8)
        state = 0
        for i in range(total):
            b = int(tail_bits[i])
            outs = self.outputs[state, b]
            encoded[i * self.n_outputs:(i + 1) * self.n_outputs] = outs
            state = int(self.next_states[state, b])
        return encoded

    def decode(self, received_symbols: np.ndarray) -> tuple:
        total = len(received_symbols) // self.n_outputs
        usable = max(0, total - self.memory)

        path_metrics = np.full(self.n_states, np.inf, dtype=np.float64)
        path_metrics[0] = 0.0
        backpointers_state = np.zeros((total, self.n_states), dtype=np.int64)
        backpointers_input = np.zeros((total, self.n_states), dtype=np.int8)

        received = received_symbols[:total * self.n_outputs].reshape(total, self.n_outputs).astype(np.float64)

        for step in range(total):
            new_metrics = np.full(self.n_states, np.inf, dtype=np.float64)
            for state in range(self.n_states):
                for input_bit in (0, 1):
                    prev_state = int(self.next_states[state, input_bit])
                    expected = self.outputs[state, input_bit].astype(np.float64)
                    branch_metric = np.sum((received[step] - expected) ** 2)
                    candidate = path_metrics[state] + branch_metric
                    if candidate < new_metrics[prev_state]:
                        new_metrics[prev_state] = candidate
                        backpointers_state[step, prev_state] = state
                        backpointers_input[step, prev_state] = input_bit
            path_metrics = new_metrics

        state = int(np.argmin(path_metrics))
        decoded_rev = np.zeros(total, dtype=np.int8)
        for step in range(total - 1, -1, -1):
            decoded_rev[step] = backpointers_input[step, state]
            state = int(backpointers_state[step, state])

        decoded = decoded_rev[:usable]
        return decoded, usable
