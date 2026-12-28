"""Exercise the CLI producer and session interface without loading weights."""

import io
import sys
import unittest
import weakref
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import run_online_inference as online


def parse(*flags):
    with patch.object(sys, "argv", ["replay", "--drain-seconds", "0.01", *flags]):
        return online.parse_args()


def frames(args, stop):
    for i in range(8):
        yield online.VideoFrame(Image.new("RGB", (2, 2)), i / 2, i)


class Session:
    active = True
    pending_frames = 0

    def __init__(self):
        self.events = []

    def create(self, processor, **kwargs):
        self.options = kwargs
        self.events.append(kwargs["initial_prompt"])
        return self

    def start(self):
        pass

    def push_frame(self, image, timestamp, **kwargs):
        self.events.append(timestamp)
        return False

    def push_prompt(self, text):
        self.events.append(text)

    def poll_output(self, timeout):
        return None

    def close(self, timeout):
        self.active = False


def replay(session, *flags, source=frames, frame_limit=8, scripted=True):
    args = parse(*flags)
    args.prompt = "start"
    if scripted:
        args.dataset_timestamps = list(range(frame_limit))
        args.dataset_event_script, _ = online.build_qz_realtime_script({
            "messages": [
                {"role": "user", "content": args.prompt},
                {"role": "assistant", "content": "<|video|>" * 3},
                {"role": "user", "content": "next"},
                {"role": "assistant", "content": "<|video|>" * 5},
            ]
        }, frame_limit)
    model = SimpleNamespace(create_realtime_session=session.create)
    with patch.object(online, "load_model", return_value=(model, None)), patch.object(
        online, "build_source", source
    ), redirect_stderr(io.StringIO()) as log:
        online.run_online_inference(args)
    return log.getvalue()


class DatasetReplayTest(unittest.TestCase):
    def test_consumed_frames_are_released_across_prompt_boundaries(self):
        consumed = Event()
        images, live = [], []

        def source(args, stop):
            for frame in frames(args, stop):
                images.append(weakref.ref(frame.image))
                live.append(sum(ref() is not None for ref in images))
                yield frame
                if not consumed.wait(2):
                    raise TimeoutError("consumer stopped")
                consumed.clear()

        class Consumer(Session):
            def push_frame(self, image, timestamp):
                consumed.set()
                return super().push_frame(image, timestamp)

        session = Consumer()
        replay(session, source=source, frame_limit=6)
        self.assertEqual(session.events, ["start", 0.0, 0.5, 1.0, "next", 1.5, 2.0, 2.5])
        self.assertLessEqual(max(live), 2)

    def test_stalled_consumer_bounds_read_ahead_and_can_exit(self):
        third = Event()
        produced = []
        stopped = Event()

        def source(args, stop):
            try:
                for frame in frames(args, stop):
                    produced.append(frame.index)
                    if frame.index == 2:
                        third.set()
                    yield frame
            finally:
                stopped.set()

        class Consumer(Session):
            def push_frame(self, image, timestamp):
                if not third.wait(2):
                    raise TimeoutError("producer stopped")
                raise RuntimeError("model stopped")

        session = Consumer()
        with self.assertRaisesRegex(RuntimeError, "model stopped"):
            replay(session, "--input-queue-size", "1", "--frame-queue-size", "7", source=source)
        # One frame in push_frame, one queued and one waiting to be submitted.
        self.assertEqual(produced, [0, 1, 2])
        self.assertEqual(session.options["frame_queue_size"], 7)
        self.assertTrue(stopped.is_set())
        self.assertFalse(session.active)

    def test_reports_session_evictions_and_pending_separately(self):
        class Consumer(Session):
            pending_frames = 1

            def push_frame(self, image, timestamp):
                return timestamp in (1.0, 2.0)

        log = replay(Consumer(), "--input-queue-size", "1")
        self.assertIn("input_queue_size=1 frame_queue_size=256", log)
        self.assertIn("frames_sent=8 frames_dropped=2 pending_frames=1", log)
        self.assertIn("input_queue_peak=1 script_prompts=1", log)

    def test_invalid_queue_sizes(self):
        self.assertEqual(parse().input_queue_size, 4)
        for flag in ("--input-queue-size", "--frame-queue-size"):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(flag, "0")

    def test_model_error_survives_close_error(self):
        class Consumer(Session):
            def poll_output(self, timeout):
                raise RuntimeError("generation failed")

            def close(self, timeout):
                raise TimeoutError("close timeout")

        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            replay(Consumer())

    def test_close_error_propagates(self):
        class Consumer(Session):
            def close(self, timeout):
                raise TimeoutError("close timeout")

        with self.assertRaisesRegex(TimeoutError, "close timeout"):
            replay(Consumer())

    def test_source_error_propagates(self):
        def fail(args, stop):
            raise ValueError("bad video")

        with self.assertRaisesRegex(RuntimeError, "Frame source failed") as caught:
            replay(Session(), source=fail)
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_unscripted_first_frame_and_late_output(self):
        class Consumer(Session):
            def push_prompt_frame(self, text, image, timestamp, *, drop_oldest):
                self.events.append((text, timestamp, drop_oldest))
                return False

            def poll_output(self, timeout):
                if not self.active and not hasattr(self, "flushed"):
                    self.flushed = True
                    return "[ERROR] literal generated text"

        session = Consumer()
        with redirect_stdout(io.StringIO()) as output:
            log = replay(session, "--prompt-frame-first", scripted=False)
        self.assertIn("input_queue_size=0", log)
        self.assertEqual(session.events[:3], ["", ("start", 0.0, False), 0.5])
        self.assertEqual(output.getvalue(), "[ERROR] literal generated text")

    def test_unexpected_session_exit_is_an_error(self):
        session = Session()
        session.active = False
        with self.assertRaisesRegex(RuntimeError, "stopped before shutdown"):
            replay(session, "--input-queue-size", "1")

    def test_noncontiguous_script_fails_instead_of_misaligning_frames(self):
        script = [{"type": "frames", "start": 2, "count": 1}]
        with patch.object(online, "build_qz_realtime_script", return_value=(script, 1)):
            with self.assertRaisesRegex(RuntimeError, "Frame source failed") as caught:
                replay(Session())
        self.assertIn("contiguous", str(caught.exception.__cause__))

    def test_slow_session_gets_all_queued_events_before_close(self):
        ready = Event()

        def source(args, stop):
            for frame in frames(args, stop):
                if frame.index == 7:
                    ready.set()
                yield frame

        class Consumer(Session):
            def push_frame(self, image, timestamp):
                if not ready.wait(2):
                    raise TimeoutError("producer stopped")
                return super().push_frame(image, timestamp)

        session = Consumer()
        replay(session, "--input-queue-size", "12", source=source)
        self.assertEqual(session.events[-2:], [3.0, 3.5])
        self.assertEqual(len(session.events), 10)
