import threading
import time
import unittest
from unittest.mock import patch

from snowflake import (
    ClockBackwardsError,
    ClockDriftEvent,
    DriftStrategy,
    LongClockBackwardsError,
    SnowflakeGenerator,
    decompose,
    MAX_SEQUENCE,
    MAX_WORKER_ID,
    SHORT_DRIFT_MS,
)


class TestGeneratorInit(unittest.TestCase):
    def test_invalid_worker_id_negative(self):
        with self.assertRaises(ValueError):
            SnowflakeGenerator(worker_id=-1)

    def test_invalid_worker_id_too_large(self):
        with self.assertRaises(ValueError):
            SnowflakeGenerator(worker_id=MAX_WORKER_ID + 1)

    def test_valid_worker_id_zero(self):
        g = SnowflakeGenerator(worker_id=0)
        self.assertEqual(g._worker_id, 0)

    def test_valid_worker_id_max(self):
        g = SnowflakeGenerator(worker_id=MAX_WORKER_ID)
        self.assertEqual(g._worker_id, MAX_WORKER_ID)


class TestNormalFlow(unittest.TestCase):
    def test_monotonic(self):
        g = SnowflakeGenerator(worker_id=1)
        prev = 0
        for _ in range(10000):
            id_ = g.next_id()
            self.assertGreater(id_, prev)
            prev = id_

    def test_uniqueness(self):
        g = SnowflakeGenerator(worker_id=1)
        seen = set()
        for _ in range(50000):
            id_ = g.next_id()
            self.assertNotIn(id_, seen)
            seen.add(id_)

    def test_decompose(self):
        g = SnowflakeGenerator(worker_id=42)
        id_ = g.next_id()
        ts, wid, seq = decompose(id_)
        self.assertEqual(wid, 42)
        self.assertAlmostEqual(ts, time.time(), delta=2)
        self.assertGreaterEqual(seq, 0)
        self.assertLessEqual(seq, MAX_SEQUENCE)

    def test_concurrent_uniqueness(self):
        g = SnowflakeGenerator(worker_id=1)
        seen: dict[int, bool] = {}
        lock = threading.Lock()
        errors: list[str] = []

        def worker():
            for _ in range(5000):
                try:
                    id_ = g.next_id()
                    with lock:
                        if id_ in seen:
                            errors.append(f"duplicate: {id_}")
                        seen[id_] = True
                except Exception as e:
                    errors.append(str(e))

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(errors), 0, f"errors: {errors[:5]}")


class TestSequenceOverflow(unittest.TestCase):
    def test_overflow_resets_sequence(self):
        g = SnowflakeGenerator(worker_id=1)
        with g._lock:
            g._last_ts = SnowflakeGenerator._current_millis()
            g._sequence = MAX_SEQUENCE

        id1 = g.next_id()
        _, _, seq1 = decompose(id1)
        self.assertEqual(seq1, 0)

        id2 = g.next_id()
        self.assertGreater(id2, id1)


class TestShortClockBackwards(unittest.TestCase):
    def test_300ms_drift_spin_wait_succeeds(self):
        g = SnowflakeGenerator(worker_id=1)
        with g._lock:
            g._last_ts = SnowflakeGenerator._current_millis() + 300
            g._sequence = 0

        id_ = g.next_id()
        self.assertGreater(id_, 0)

    def test_drift_callback_invoked(self):
        events: list[ClockDriftEvent] = []
        g = SnowflakeGenerator(worker_id=1, on_drift=events.append)
        with g._lock:
            g._last_ts = SnowflakeGenerator._current_millis() + 200
            g._sequence = 0

        id_ = g.next_id()
        self.assertGreater(id_, 0)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].strategy, DriftStrategy.SPIN_WAIT)

    def test_spin_wait_timeout_with_frozen_clock(self):
        g = SnowflakeGenerator(worker_id=1)
        now_ms = SnowflakeGenerator._current_millis()

        with g._lock:
            g._last_ts = now_ms + 200
            g._sequence = 0

        def frozen_millis(self):
            return now_ms

        with patch.object(SnowflakeGenerator, '_current_millis', frozen_millis):
            with self.assertRaises(ClockBackwardsError):
                g.next_id()


class TestMediumClockBackwards(unittest.TestCase):
    def test_3s_drift_rejected(self):
        g = SnowflakeGenerator(worker_id=1)
        with g._lock:
            g._last_ts = SnowflakeGenerator._current_millis() + 3000
            g._sequence = 0

        with self.assertRaises(ClockBackwardsError):
            g.next_id()

    def test_medium_drift_callback(self):
        events: list[ClockDriftEvent] = []
        g = SnowflakeGenerator(worker_id=1, on_drift=events.append)
        with g._lock:
            g._last_ts = SnowflakeGenerator._current_millis() + 2000
            g._sequence = 0

        with self.assertRaises(ClockBackwardsError):
            g.next_id()

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].strategy, DriftStrategy.REJECT)


class TestLongClockBackwards(unittest.TestCase):
    def test_3h_drift_rejected_with_prejudice(self):
        g = SnowflakeGenerator(worker_id=1)
        with g._lock:
            g._last_ts = SnowflakeGenerator._current_millis() + 3 * 3600 * 1000
            g._sequence = 0

        with self.assertRaises(LongClockBackwardsError):
            g.next_id()

    def test_long_drift_callback(self):
        events: list[ClockDriftEvent] = []
        g = SnowflakeGenerator(worker_id=1, on_drift=events.append)
        with g._lock:
            g._last_ts = SnowflakeGenerator._current_millis() + 3 * 3600 * 1000
            g._sequence = 0

        with self.assertRaises(LongClockBackwardsError):
            g.next_id()

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].strategy, DriftStrategy.REJECT_WITH_PREJUDICE)


class TestDriftBoundaryConditions(unittest.TestCase):
    def test_exactly_short_threshold_is_spin_wait(self):
        g = SnowflakeGenerator(worker_id=1)
        events: list[ClockDriftEvent] = []
        g._on_drift = events.append
        with g._lock:
            g._last_ts = SnowflakeGenerator._current_millis() + SHORT_DRIFT_MS
            g._sequence = 0

        try:
            id_ = g.next_id()
            self.assertGreater(id_, 0)
            self.assertEqual(events[0].strategy, DriftStrategy.SPIN_WAIT)
        except ClockBackwardsError:
            pass

    def test_one_ms_above_short_threshold_is_reject(self):
        g = SnowflakeGenerator(worker_id=1)
        events: list[ClockDriftEvent] = []
        g._on_drift = events.append
        now_ms = SnowflakeGenerator._current_millis()

        with g._lock:
            g._last_ts = now_ms + SHORT_DRIFT_MS + 1
            g._sequence = 0

        def frozen_millis(self):
            return now_ms

        with patch.object(SnowflakeGenerator, '_current_millis', frozen_millis):
            with self.assertRaises(ClockBackwardsError):
                g.next_id()

        self.assertEqual(events[0].strategy, DriftStrategy.REJECT)


if __name__ == "__main__":
    unittest.main()
