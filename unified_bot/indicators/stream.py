"""O(1) incremental streaming indicators with open_and_fill / update / peek / copy
(inspired by talib.stream).
"""

from __future__ import annotations

import copy as _copy
from abc import ABC, abstractmethod
from collections import deque
from typing import Generic, TypeVar

import numpy as np

from unified_bot.indicators import batch as _batch

TVal = TypeVar("TVal")


class StreamIndicator(ABC, Generic[TVal]):
    """Stateful O(1) indicator supporting historical warmup + live bar updates."""

    @property
    @abstractmethod
    def value(self) -> TVal | None:
        """Current committed indicator value, or None if still warming up."""

    @property
    def ready(self) -> bool:
        return self.value is not None

    @abstractmethod
    def update(self, *args: float) -> TVal | None:
        """Commit one completed bar/tick and return the updated value."""

    @abstractmethod
    def peek(self, *args: float) -> TVal | None:
        """Evaluate a forming bar without mutating internal state."""

    def copy(self) -> StreamIndicator[TVal]:
        return _copy.deepcopy(self)


class SMAStream(StreamIndicator[float]):
    """O(1) Simple Moving Average stream."""

    def __init__(self, timeperiod: int = 14) -> None:
        self.timeperiod = timeperiod
        self._buf: deque[float] = deque(maxlen=timeperiod)
        self._sum = 0.0
        self._value: float | None = None

    @classmethod
    def open_and_fill(cls, history: np.ndarray | list[float], timeperiod: int = 14) -> tuple[SMAStream, np.ndarray]:
        stream = cls(timeperiod=timeperiod)
        arr = np.asarray(history, dtype=np.float64)
        out = _batch.sma(arr, timeperiod=timeperiod)
        for v in arr[-timeperiod:]:
            stream.update(float(v))
        return stream, out

    @property
    def value(self) -> float | None:
        return self._value

    def update(self, close: float) -> float | None:
        if not np.isfinite(close):
            return self._value
        if len(self._buf) == self.timeperiod:
            self._sum -= self._buf[0]
        self._buf.append(close)
        self._sum += close
        if len(self._buf) == self.timeperiod:
            self._value = self._sum / self.timeperiod
        return self._value

    def peek(self, close: float) -> float | None:
        if not np.isfinite(close):
            return self._value
        if len(self._buf) < self.timeperiod - 1:
            return None
        if len(self._buf) == self.timeperiod - 1:
            return (self._sum + close) / self.timeperiod
        return (self._sum - self._buf[0] + close) / self.timeperiod


class EMAStream(StreamIndicator[float]):
    """O(1) Exponential Moving Average stream matching TA-Lib SMA-seeded convention."""

    def __init__(self, timeperiod: int = 14) -> None:
        self.timeperiod = timeperiod
        self._k = 2.0 / (timeperiod + 1.0)
        self._seed: list[float] = []
        self._value: float | None = None

    @classmethod
    def open_and_fill(cls, history: np.ndarray | list[float], timeperiod: int = 14) -> tuple[EMAStream, np.ndarray]:
        stream = cls(timeperiod=timeperiod)
        arr = np.asarray(history, dtype=np.float64)
        out = _batch.ema(arr, timeperiod=timeperiod)
        for v in arr:
            stream.update(float(v))
        return stream, out

    @property
    def value(self) -> float | None:
        return self._value

    def update(self, close: float) -> float | None:
        if not np.isfinite(close):
            return self._value
        if self._value is None:
            self._seed.append(close)
            if len(self._seed) == self.timeperiod:
                self._value = float(np.mean(self._seed))
                self._seed.clear()
        else:
            self._value = close * self._k + self._value * (1.0 - self._k)
        return self._value

    def peek(self, close: float) -> float | None:
        if not np.isfinite(close):
            return self._value
        if self._value is None:
            if len(self._seed) + 1 == self.timeperiod:
                return float((sum(self._seed) + close) / self.timeperiod)
            return None
        return close * self._k + self._value * (1.0 - self._k)


class RSIStream(StreamIndicator[float]):
    """O(1) Wilder RSI stream."""

    def __init__(self, timeperiod: int = 14) -> None:
        self.timeperiod = timeperiod
        self._prev_close: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._value: float | None = None

    @classmethod
    def open_and_fill(cls, history: np.ndarray | list[float], timeperiod: int = 14) -> tuple[RSIStream, np.ndarray]:
        stream = cls(timeperiod=timeperiod)
        arr = np.asarray(history, dtype=np.float64)
        out = _batch.rsi(arr, timeperiod=timeperiod)
        for v in arr:
            stream.update(float(v))
        return stream, out

    @property
    def value(self) -> float | None:
        return self._value

    @staticmethod
    def _calc(avg_gain: float, avg_loss: float) -> float:
        if avg_loss == 0.0:
            return 100.0 if avg_gain > 0.0 else 50.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    def update(self, close: float) -> float | None:
        if not np.isfinite(close):
            return self._value
        if self._prev_close is None:
            self._prev_close = close
            return None
        delta = close - self._prev_close
        self._prev_close = close
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if self._avg_gain is None or self._avg_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) == self.timeperiod:
                self._avg_gain = float(np.mean(self._gains))
                self._avg_loss = float(np.mean(self._losses))
                self._gains.clear()
                self._losses.clear()
                self._value = self._calc(self._avg_gain, self._avg_loss)
        else:
            self._avg_gain = (self._avg_gain * (self.timeperiod - 1) + gain) / self.timeperiod
            self._avg_loss = (self._avg_loss * (self.timeperiod - 1) + loss) / self.timeperiod
            self._value = self._calc(self._avg_gain, self._avg_loss)
        return self._value

    def peek(self, close: float) -> float | None:
        if not np.isfinite(close) or self._prev_close is None:
            return self._value
        delta = close - self._prev_close
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if self._avg_gain is None or self._avg_loss is None:
            if len(self._gains) + 1 == self.timeperiod:
                ag = (sum(self._gains) + gain) / self.timeperiod
                al = (sum(self._losses) + loss) / self.timeperiod
                return self._calc(ag, al)
            return None
        ag = (self._avg_gain * (self.timeperiod - 1) + gain) / self.timeperiod
        al = (self._avg_loss * (self.timeperiod - 1) + loss) / self.timeperiod
        return self._calc(ag, al)


class ATRStream(StreamIndicator[float]):
    """O(1) Wilder ATR stream."""

    def __init__(self, timeperiod: int = 14) -> None:
        self.timeperiod = timeperiod
        self._prev_close: float | None = None
        self._trs: list[float] = []
        self._value: float | None = None

    @classmethod
    def open_and_fill(
        cls,
        high: np.ndarray | list[float],
        low: np.ndarray | list[float],
        close: np.ndarray | list[float],
        timeperiod: int = 14,
    ) -> tuple[ATRStream, np.ndarray]:
        stream = cls(timeperiod=timeperiod)
        h = np.asarray(high, dtype=np.float64)
        l = np.asarray(low, dtype=np.float64)
        c = np.asarray(close, dtype=np.float64)
        out = _batch.atr(h, l, c, timeperiod=timeperiod)
        for hi, lo, cl in zip(h, l, c):
            stream.update(float(hi), float(lo), float(cl))
        return stream, out

    @property
    def value(self) -> float | None:
        return self._value

    def _true_range(self, high: float, low: float) -> float | None:
        if self._prev_close is None:
            return None
        return max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))

    def update(self, high: float, low: float, close: float) -> float | None:
        if not (np.isfinite(high) and np.isfinite(low) and np.isfinite(close)):
            return self._value
        if self._prev_close is None:
            self._prev_close = close
            return None
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self._value is None:
            self._trs.append(tr)
            if len(self._trs) == self.timeperiod:
                self._value = float(np.mean(self._trs))
                self._trs.clear()
        else:
            self._value = (self._value * (self.timeperiod - 1) + tr) / self.timeperiod
        return self._value

    def peek(self, high: float, low: float, close: float) -> float | None:
        tr = self._true_range(high, low)
        if tr is None:
            return self._value
        if self._value is None:
            if len(self._trs) + 1 == self.timeperiod:
                return float((sum(self._trs) + tr) / self.timeperiod)
            return None
        return (self._value * (self.timeperiod - 1) + tr) / self.timeperiod


class MACDStream(StreamIndicator[tuple[float, float, float]]):
    """O(1) MACD stream returning (macd, signal, hist)."""

    def __init__(self, fastperiod: int = 12, slowperiod: int = 26, signalperiod: int = 9) -> None:
        self._fast = EMAStream(fastperiod)
        self._slow = EMAStream(slowperiod)
        self._signal = EMAStream(signalperiod)
        self._value: tuple[float, float, float] | None = None

    @property
    def value(self) -> tuple[float, float, float] | None:
        return self._value

    def update(self, close: float) -> tuple[float, float, float] | None:
        f = self._fast.update(close)
        s = self._slow.update(close)
        if f is None or s is None:
            return None
        m = f - s
        sig = self._signal.update(m)
        if sig is None:
            return None
        self._value = (m, sig, m - sig)
        return self._value

    def peek(self, close: float) -> tuple[float, float, float] | None:
        f = self._fast.peek(close)
        s = self._slow.peek(close)
        if f is None or s is None:
            return None
        m = f - s
        sig = self._signal.peek(m)
        if sig is None:
            return None
        return (m, sig, m - sig)


class BBandsStream(StreamIndicator[tuple[float, float, float]]):
    """O(1) Bollinger Bands stream returning (upper, middle, lower)."""

    def __init__(self, timeperiod: int = 20, nbdevup: float = 2.0, nbdevdn: float = 2.0) -> None:
        self.timeperiod = timeperiod
        self.nbdevup = nbdevup
        self.nbdevdn = nbdevdn
        self._buf: deque[float] = deque(maxlen=timeperiod)
        self._sum = 0.0
        self._sum_sq = 0.0
        self._value: tuple[float, float, float] | None = None

    @classmethod
    def open_and_fill(
        cls,
        history: np.ndarray | list[float],
        timeperiod: int = 20,
        nbdevup: float = 2.0,
        nbdevdn: float = 2.0,
    ) -> tuple[BBandsStream, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        stream = cls(timeperiod=timeperiod, nbdevup=nbdevup, nbdevdn=nbdevdn)
        arr = np.asarray(history, dtype=np.float64)
        out = _batch.bbands(arr, timeperiod=timeperiod, nbdevup=nbdevup, nbdevdn=nbdevdn)
        for v in arr[-timeperiod:]:
            stream.update(float(v))
        return stream, out

    @property
    def value(self) -> tuple[float, float, float] | None:
        return self._value

    @staticmethod
    def _from_moments(s: float, s2: float, n: int, up: float, dn: float) -> tuple[float, float, float]:
        mean = s / n
        var = max(0.0, (s2 / n) - (mean * mean))
        std = float(np.sqrt(var))
        return (mean + up * std, mean, mean - dn * std)

    def update(self, close: float) -> tuple[float, float, float] | None:
        if not np.isfinite(close):
            return self._value
        if len(self._buf) == self.timeperiod:
            old = self._buf[0]
            self._sum -= old
            self._sum_sq -= old * old
        self._buf.append(close)
        self._sum += close
        self._sum_sq += close * close
        if len(self._buf) == self.timeperiod:
            self._value = self._from_moments(self._sum, self._sum_sq, self.timeperiod, self.nbdevup, self.nbdevdn)
        return self._value

    def peek(self, close: float) -> tuple[float, float, float] | None:
        if not np.isfinite(close):
            return self._value
        if len(self._buf) < self.timeperiod - 1:
            return None
        if len(self._buf) == self.timeperiod - 1:
            return self._from_moments(
                self._sum + close, self._sum_sq + close * close, self.timeperiod, self.nbdevup, self.nbdevdn
            )
        old = self._buf[0]
        return self._from_moments(
            self._sum - old + close,
            self._sum_sq - old * old + close * close,
            self.timeperiod,
            self.nbdevup,
            self.nbdevdn,
        )


class ROCStream(StreamIndicator[float]):
    """O(1) Rate of Change (%) stream."""

    def __init__(self, timeperiod: int = 10) -> None:
        self.timeperiod = timeperiod
        self._buf: deque[float] = deque(maxlen=timeperiod + 1)
        self._value: float | None = None

    @classmethod
    def open_and_fill(cls, history: np.ndarray | list[float], timeperiod: int = 10) -> tuple[ROCStream, np.ndarray]:
        stream = cls(timeperiod=timeperiod)
        arr = np.asarray(history, dtype=np.float64)
        out = _batch.roc(arr, timeperiod=timeperiod)
        for v in arr[-(timeperiod + 1) :]:
            stream.update(float(v))
        return stream, out

    @property
    def value(self) -> float | None:
        return self._value

    def update(self, close: float) -> float | None:
        if not np.isfinite(close):
            return self._value
        self._buf.append(close)
        if len(self._buf) == self.timeperiod + 1 and self._buf[0] != 0.0:
            self._value = ((close - self._buf[0]) / self._buf[0]) * 100.0
        return self._value

    def peek(self, close: float) -> float | None:
        if not np.isfinite(close) or len(self._buf) < self.timeperiod:
            return self._value
        ref = self._buf[0] if len(self._buf) == self.timeperiod else self._buf[1]
        if ref == 0.0:
            return None
        return ((close - ref) / ref) * 100.0


class OBVStream(StreamIndicator[float]):
    """O(1) On-Balance Volume stream."""

    def __init__(self) -> None:
        self._prev_close: float | None = None
        self._value: float | None = None

    @classmethod
    def open_and_fill(
        cls, close: np.ndarray | list[float], volume: np.ndarray | list[float]
    ) -> tuple[OBVStream, np.ndarray]:
        stream = cls()
        c = np.asarray(close, dtype=np.float64)
        v = np.asarray(volume, dtype=np.float64)
        out = _batch.obv(c, v)
        for ci, vi in zip(c, v):
            stream.update(float(ci), float(vi))
        return stream, out

    @property
    def value(self) -> float | None:
        return self._value

    def update(self, close: float, volume: float) -> float | None:
        if not (np.isfinite(close) and np.isfinite(volume)):
            return self._value
        if self._prev_close is None or self._value is None:
            self._prev_close = close
            self._value = volume
            return self._value
        if close > self._prev_close:
            self._value += volume
        elif close < self._prev_close:
            self._value -= volume
        self._prev_close = close
        return self._value

    def peek(self, close: float, volume: float) -> float | None:
        if not (np.isfinite(close) and np.isfinite(volume)):
            return self._value
        if self._prev_close is None or self._value is None:
            return volume
        if close > self._prev_close:
            return self._value + volume
        if close < self._prev_close:
            return self._value - volume
        return self._value


class ADXStream(StreamIndicator[float]):
    """O(1) Average Directional Index stream matching Wilder smoothing."""

    def __init__(self, timeperiod: int = 14) -> None:
        self.timeperiod = timeperiod
        self._prev_h: float | None = None
        self._prev_l: float | None = None
        self._prev_c: float | None = None
        self._trs: list[float] = []
        self._pdms: list[float] = []
        self._mdms: list[float] = []
        self._atr_s: float | None = None
        self._pdm_s: float | None = None
        self._mdm_s: float | None = None
        self._dxs: list[float] = []
        self._value: float | None = None

    @classmethod
    def open_and_fill(
        cls,
        high: np.ndarray | list[float],
        low: np.ndarray | list[float],
        close: np.ndarray | list[float],
        timeperiod: int = 14,
    ) -> tuple[ADXStream, np.ndarray]:
        stream = cls(timeperiod=timeperiod)
        h = np.asarray(high, dtype=np.float64)
        l = np.asarray(low, dtype=np.float64)
        c = np.asarray(close, dtype=np.float64)
        out = _batch.adx(h, l, c, timeperiod=timeperiod)
        for hi, lo, cl in zip(h, l, c):
            stream.update(float(hi), float(lo), float(cl))
        return stream, out

    @property
    def value(self) -> float | None:
        return self._value

    def _step_dm(self, high: float, low: float, close: float) -> tuple[float, float, float]:
        assert self._prev_h is not None and self._prev_l is not None and self._prev_c is not None
        up_move = high - self._prev_h
        down_move = self._prev_l - low
        pdm = up_move if (up_move > down_move and up_move > 0.0) else 0.0
        mdm = down_move if (down_move > up_move and down_move > 0.0) else 0.0
        tr = max(high - low, abs(high - self._prev_c), abs(low - self._prev_c))
        return tr, pdm, mdm

    def update(self, high: float, low: float, close: float) -> float | None:
        if not (np.isfinite(high) and np.isfinite(low) and np.isfinite(close)):
            return self._value
        if self._prev_c is None:
            self._prev_h, self._prev_l, self._prev_c = high, low, close
            return None
        tr, pdm, mdm = self._step_dm(high, low, close)
        self._prev_h, self._prev_l, self._prev_c = high, low, close

        if self._atr_s is None:
            self._trs.append(tr)
            self._pdms.append(pdm)
            self._mdms.append(mdm)
            if len(self._trs) < self.timeperiod:
                return None
            self._atr_s = sum(self._trs)
            self._pdm_s = sum(self._pdms)
            self._mdm_s = sum(self._mdms)
            self._trs.clear()
            self._pdms.clear()
            self._mdms.clear()
        else:
            assert self._pdm_s is not None and self._mdm_s is not None
            self._atr_s = self._atr_s - (self._atr_s / self.timeperiod) + tr
            self._pdm_s = self._pdm_s - (self._pdm_s / self.timeperiod) + pdm
            self._mdm_s = self._mdm_s - (self._mdm_s / self.timeperiod) + mdm

        pdi = 100.0 * self._pdm_s / self._atr_s if self._atr_s > 0 else 0.0
        mdi = 100.0 * self._mdm_s / self._atr_s if self._atr_s > 0 else 0.0
        denom = pdi + mdi
        dx = 100.0 * abs(pdi - mdi) / denom if denom > 0 else 0.0

        if self._value is None:
            self._dxs.append(dx)
            if len(self._dxs) == self.timeperiod:
                self._value = float(np.mean(self._dxs))
                self._dxs.clear()
        else:
            self._value = (self._value * (self.timeperiod - 1) + dx) / self.timeperiod
        return self._value

    def peek(self, high: float, low: float, close: float) -> float | None:
        if not (np.isfinite(high) and np.isfinite(low) and np.isfinite(close)) or self._prev_c is None:
            return self._value
        if self._value is None or self._atr_s is None or self._pdm_s is None or self._mdm_s is None:
            return self._value
        tr, pdm, mdm = self._step_dm(high, low, close)
        atr_s = self._atr_s - (self._atr_s / self.timeperiod) + tr
        pdm_s = self._pdm_s - (self._pdm_s / self.timeperiod) + pdm
        mdm_s = self._mdm_s - (self._mdm_s / self.timeperiod) + mdm
        pdi = 100.0 * pdm_s / atr_s if atr_s > 0 else 0.0
        mdi = 100.0 * mdm_s / atr_s if atr_s > 0 else 0.0
        denom = pdi + mdi
        dx = 100.0 * abs(pdi - mdi) / denom if denom > 0 else 0.0
        return (self._value * (self.timeperiod - 1) + dx) / self.timeperiod


class StochStream(StreamIndicator[tuple[float, float]]):
    """O(1) Stochastic Oscillator stream returning (slowk, slowd)."""

    def __init__(self, fastk_period: int = 14, slowk_period: int = 3, slowd_period: int = 3) -> None:
        self.fastk_period = fastk_period
        self.slowk_period = slowk_period
        self.slowd_period = slowd_period
        self._highs: deque[float] = deque(maxlen=fastk_period)
        self._lows: deque[float] = deque(maxlen=fastk_period)
        self._fastk_buf: deque[float] = deque(maxlen=slowk_period)
        self._slowk_buf: deque[float] = deque(maxlen=slowd_period)
        self._value: tuple[float, float] | None = None

    @classmethod
    def open_and_fill(
        cls,
        high: np.ndarray | list[float],
        low: np.ndarray | list[float],
        close: np.ndarray | list[float],
        fastk_period: int = 14,
        slowk_period: int = 3,
        slowd_period: int = 3,
    ) -> tuple[StochStream, tuple[np.ndarray, np.ndarray]]:
        stream = cls(fastk_period=fastk_period, slowk_period=slowk_period, slowd_period=slowd_period)
        h = np.asarray(high, dtype=np.float64)
        l = np.asarray(low, dtype=np.float64)
        c = np.asarray(close, dtype=np.float64)
        out = _batch.stoch(h, l, c, fastk_period=fastk_period, slowk_period=slowk_period, slowd_period=slowd_period)
        for hi, lo, cl in zip(h, l, c):
            stream.update(float(hi), float(lo), float(cl))
        return stream, out

    @property
    def value(self) -> tuple[float, float] | None:
        return self._value

    def update(self, high: float, low: float, close: float) -> tuple[float, float] | None:
        if not (np.isfinite(high) and np.isfinite(low) and np.isfinite(close)):
            return self._value
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self.fastk_period:
            return None
        hh = max(self._highs)
        ll = min(self._lows)
        fk = 100.0 * (close - ll) / (hh - ll) if hh != ll else 50.0
        self._fastk_buf.append(fk)
        if len(self._fastk_buf) < self.slowk_period:
            return None
        sk = sum(self._fastk_buf) / self.slowk_period
        self._slowk_buf.append(sk)
        if len(self._slowk_buf) < self.slowd_period:
            return None
        sd = sum(self._slowk_buf) / self.slowd_period
        self._value = (sk, sd)
        return self._value

    def peek(self, high: float, low: float, close: float) -> tuple[float, float] | None:
        if not (np.isfinite(high) and np.isfinite(low) and np.isfinite(close)):
            return self._value
        if self._value is None:
            return None
        hs = list(self._highs)[1:] + [high]
        ls = list(self._lows)[1:] + [low]
        hh = max(hs)
        ll = min(ls)
        fk = 100.0 * (close - ll) / (hh - ll) if hh != ll else 50.0
        fks = list(self._fastk_buf)[1:] + [fk]
        sk = sum(fks) / self.slowk_period
        sks = list(self._slowk_buf)[1:] + [sk]
        sd = sum(sks) / self.slowd_period
        return (sk, sd)
