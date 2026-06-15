import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional


EPOCH = 1704067200000

TIMESTAMP_BITS = 41
WORKER_ID_BITS = 10
SEQUENCE_BITS = 12

MAX_WORKER_ID = (1 << WORKER_ID_BITS) - 1
MAX_SEQUENCE = (1 << SEQUENCE_BITS) - 1

WORKER_ID_SHIFT = SEQUENCE_BITS
TIMESTAMP_SHIFT = SEQUENCE_BITS + WORKER_ID_BITS

SHORT_DRIFT_MS = 500
LONG_DRIFT_MS = 2 * 3600 * 1000

MAX_SPIN_WAIT_SEC = 0.5
SPIN_INTERVAL_SEC = 0.0001


class DriftStrategy(Enum):
    SPIN_WAIT = "spin-wait"
    REJECT = "reject"
    REJECT_WITH_PREJUDICE = "reject-with-prejudice"


@dataclass
class ClockDriftEvent:
    drift_ms: int
    strategy: DriftStrategy
    message: str


class ClockBackwardsError(Exception):
    pass


class LongClockBackwardsError(ClockBackwardsError):
    pass


DriftHandler = Callable[[ClockDriftEvent], None]


class SnowflakeGenerator:
    def __init__(
        self,
        worker_id: int,
        epoch: int = EPOCH,
        on_drift: Optional[DriftHandler] = None,
    ):
        if worker_id < 0 or worker_id > MAX_WORKER_ID:
            raise ValueError(f"worker_id must be between 0 and {MAX_WORKER_ID}")
        self._worker_id = worker_id
        self._epoch = epoch
        self._last_ts = -1
        self._sequence = 0
        self._lock = threading.Lock()
        self._on_drift = on_drift

    def next_id(self) -> int:
        with self._lock:
            now = self._current_millis()
            ts, seq = self._handle_timestamp(now)
            self._last_ts = ts
            self._sequence = seq
            return self._compose(ts, seq)

    def _handle_timestamp(self, now: int) -> tuple[int, int]:
        if now < self._last_ts:
            drift = self._last_ts - now
            if drift <= SHORT_DRIFT_MS:
                return self._handle_short_drift(now, drift)
            elif drift <= LONG_DRIFT_MS:
                return self._handle_medium_drift(now, drift)
            else:
                return self._handle_long_drift(now, drift)

        if now == self._last_ts:
            seq = self._sequence + 1
            if seq > MAX_SEQUENCE:
                now = self._wait_next_millis(now)
                seq = 0
            return now, seq

        return now, 0

    def _handle_short_drift(self, now: int, drift: int) -> tuple[int, int]:
        self._notify_drift(ClockDriftEvent(
            drift_ms=drift,
            strategy=DriftStrategy.SPIN_WAIT,
            message=(
                f"short drift detected ({drift}ms <= {SHORT_DRIFT_MS}ms), "
                f"spinning until clock catches up"
            ),
        ))

        deadline = time.monotonic() + MAX_SPIN_WAIT_SEC
        while now < self._last_ts:
            if time.monotonic() > deadline:
                raise ClockBackwardsError(
                    f"spin-wait exceeded {MAX_SPIN_WAIT_SEC}s for drift {drift}ms"
                )
            time.sleep(SPIN_INTERVAL_SEC)
            now = self._current_millis()

        if now == self._last_ts:
            seq = self._sequence + 1
            if seq > MAX_SEQUENCE:
                now = self._wait_next_millis(now)
                seq = 0
            return now, seq
        return now, 0

    def _handle_medium_drift(self, now: int, drift: int) -> tuple[int, int]:
        self._notify_drift(ClockDriftEvent(
            drift_ms=drift,
            strategy=DriftStrategy.REJECT,
            message=(
                f"medium drift detected ({drift}ms > {SHORT_DRIFT_MS}ms "
                f"but <= {LONG_DRIFT_MS}ms), rejecting to avoid collision risk"
            ),
        ))
        raise ClockBackwardsError(
            f"drift {drift}ms exceeds short drift threshold {SHORT_DRIFT_MS}ms, "
            f"refusing to generate"
        )

    def _handle_long_drift(self, now: int, drift: int) -> tuple[int, int]:
        self._notify_drift(ClockDriftEvent(
            drift_ms=drift,
            strategy=DriftStrategy.REJECT_WITH_PREJUDICE,
            message=(
                f"CRITICAL: extreme drift detected ({drift}ms > {LONG_DRIFT_MS}ms). "
                f"This likely indicates NTP correction or VM snapshot restore. "
                f"Generating IDs would risk massive collisions. "
                f"Service must be restarted with state reconciliation."
            ),
        ))
        raise LongClockBackwardsError(
            f"drift {drift}ms exceeds long drift threshold {LONG_DRIFT_MS}ms. "
            f"Refusing service — possible NTP step or VM migration."
        )

    def _notify_drift(self, event: ClockDriftEvent) -> None:
        if self._on_drift is not None:
            self._on_drift(event)

    def _compose(self, ts: int, seq: int) -> int:
        return ((ts - self._epoch) << TIMESTAMP_SHIFT) | (self._worker_id << WORKER_ID_SHIFT) | seq

    @staticmethod
    def _current_millis() -> int:
        return int(time.time() * 1000)

    def _wait_next_millis(self, last: int) -> int:
        now = self._current_millis()
        while now <= last:
            time.sleep(SPIN_INTERVAL_SEC)
            now = self._current_millis()
        return now


def decompose(id_: int, epoch: int = EPOCH) -> tuple[float, int, int]:
    seq = id_ & ((1 << SEQUENCE_BITS) - 1)
    worker_id = (id_ >> SEQUENCE_BITS) & ((1 << WORKER_ID_BITS) - 1)
    ts_delta = id_ >> (SEQUENCE_BITS + WORKER_ID_BITS)
    timestamp = (ts_delta + epoch) / 1000.0
    return timestamp, worker_id, seq
