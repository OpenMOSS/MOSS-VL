"""Exercise the actual CLI producer and its handoff, without loading a model."""

import sys
import unittest
import weakref
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import run_online_inference as online


def replay(source, consume, frame_limit=8):
    with patch.object(sys, "argv", ["replay", "--frame-queue-size", "2", "--drain-seconds", "0.01"]):
        args = online.parse_args()
    args.prompt = "start"
    args.dataset_timestamps = list(range(frame_limit))
    args.dataset_event_script, _ = online.build_qz_realtime_script({
        "messages": [
            {"role": "user", "content": args.prompt},
            {"role": "assistant", "content": "<|video|>" * 3},
            {"role": "user", "content": "next"},
            {"role": "assistant", "content": "<|video|>" * 5},
        ]
    }, frame_limit)
    model = SimpleNamespace(online_generate=lambda processor, inputs, outputs, **kw: consume(inputs))
    with patch.object(online, "load_model", return_value=(model, None)), patch.object(
        online, "build_source", source
    ):
        online.run_online_inference(args)


class DatasetReplayTest(unittest.TestCase):
    def test_consumed_frames_are_released_across_prompt_boundaries(self):
        consumed = Event()
        events, live = [], []
        images = []

        def source(args, stop):
            for i in range(6):
                frame = online.VideoFrame(Image.new("RGB", (2, 2)), i / 2, i)
                images.append(weakref.ref(frame.image))
                live.append(sum(ref() is not None for ref in images))
                yield frame
                if not consumed.wait(2):
                    raise TimeoutError("consumer stopped")
                consumed.clear()

        def consume(inputs):
            events.append(inputs.get(timeout=2)["initial_prompt"])
            while True:
                item = inputs.get(timeout=2)
                if "stop_online_generate" in item:
                    break
                if "frame" in item:
                    events.append(item["timestamp"])
                    del item
                    consumed.set()
                else:
                    events.append(item["prompt"])

        replay(source, consume, frame_limit=6)
        self.assertEqual(events, ["start", 0.0, 0.5, 1.0, "next", 1.5, 2.0, 2.5])
        self.assertLessEqual(max(live), 2)

    def test_stalled_consumer_bounds_read_ahead_and_can_exit(self):
        third = Event()
        produced = []

        def source(args, stop):
            for i in range(8):
                produced.append(i)
                if i == 2:
                    third.set()
                yield online.VideoFrame(Image.new("RGB", (2, 2)), float(i), i)

        def consume(inputs):
            inputs.get(timeout=2)
            if not third.wait(2):
                raise TimeoutError("producer stopped")
            raise RuntimeError("model stopped")

        with self.assertRaisesRegex(RuntimeError, "Model online_generate failed"):
            replay(source, consume)
        # Two queued frames plus the one being submitted.
        self.assertEqual(produced, [0, 1, 2])
