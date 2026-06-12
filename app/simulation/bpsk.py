import numpy as np


class BPSKModulator:
    def __init__(self, samples_per_symbol: int = 8):
        self.samples_per_symbol = samples_per_symbol

    def text_to_bits(self, text: str) -> np.ndarray:
        byte_array = text.encode("utf-8")
        bits = []
        for byte in byte_array:
            for i in range(7, -1, -1):
                bits.append((byte >> i) & 1)
        return np.array(bits, dtype=np.int8)

    def bits_to_symbols(self, bits: np.ndarray) -> np.ndarray:
        return np.where(bits == 0, -1.0, 1.0)

    def modulate(self, symbols: np.ndarray) -> np.ndarray:
        return np.repeat(symbols, self.samples_per_symbol)

    def demodulate(self, signal: np.ndarray) -> np.ndarray:
        n_symbols = len(signal) // self.samples_per_symbol
        trimmed = signal[: n_symbols * self.samples_per_symbol]
        reshaped = trimmed.reshape(n_symbols, self.samples_per_symbol)
        integrated = np.sum(reshaped, axis=1)
        return np.where(integrated >= 0, 1.0, -1.0)

    def symbols_to_bits(self, symbols: np.ndarray) -> np.ndarray:
        return np.where(symbols >= 0, 1, 0).astype(np.int8)

    def bits_to_text(self, bits: np.ndarray) -> str:
        n_bytes = len(bits) // 8
        if n_bytes == 0:
            return ""
        trimmed = bits[: n_bytes * 8]
        byte_array = bytearray()
        for i in range(0, len(trimmed), 8):
            byte_val = 0
            for j in range(8):
                byte_val = (byte_val << 1) | int(trimmed[i + j])
            byte_array.append(byte_val)
        return byte_array.decode("utf-8", errors="replace")

    def modulate_text(self, text: str) -> tuple:
        bits = self.text_to_bits(text)
        symbols = self.bits_to_symbols(bits)
        signal = self.modulate(symbols)
        return signal, symbols, bits

    def demodulate_signal(self, signal: np.ndarray) -> tuple:
        symbols = self.demodulate(signal)
        bits = self.symbols_to_bits(symbols)
        text = self.bits_to_text(bits)
        return symbols, bits, text
