"""Small timing and attribution checks. Run with Python and NumPy on a CPU."""
from pathlib import Path
import json
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import activity
import allocation_rows
import entry_rows
import launch_rows
import metrics
import post_rows
import progress
import tables


class DeviceTime(unittest.TestCase):
    @staticmethod
    def records(sms, start, end):
        # Wrap clock64's low word, even on the first observation.
        c0 = (1 << 32)-20
        out = np.zeros((1, 264, 4), dtype=np.uint64)
        out[0, :, 0] = start
        out[0, :, 2] = end
        out[0, :, 1] = (sms << 32) + c0
        out[0, :, 3] = (sms << 32) + ((c0+end-start) & 0xffffffff)
        return out

    def test_slow_triple(self):
        sms = np.repeat(np.arange(132, dtype=np.int64), 2)
        sms[-1] = 0
        end = np.full(264, 1100)
        end[-1] = 1400
        z = metrics.blocks(self.records(sms, 100, end), [1600])
        self.assertEqual(z["sms"][0], 132)
        self.assertEqual(z["all_overlap"][0], 1)
        self.assertEqual(z["busy_last"][0], 3)
        self.assertEqual(z["extra"][0], 300)
        self.assertEqual(z["last_ticks"][0], 1300)
        self.assertEqual(z["khz"][0], 1_000_000)

    def test_late_wave(self):
        sms = np.repeat(np.arange(132, dtype=np.int64), 2)
        sms[-2:] = [0, 1]
        start = np.full(264, 100)
        start[-2:] = 1100
        r = self.records(sms, start, start+1000)
        z = metrics.blocks(r, [2300])
        self.assertEqual(z["sms"][0], 131)
        self.assertEqual(z["all_overlap"][0], 0)
        self.assertEqual(z["delayed_last_two"][0], 2)
        with self.assertRaises(AssertionError):
            metrics.blocks(r, [1900])
        r[0, 2, 3] += 1 << 32
        with self.assertRaises(AssertionError):
            metrics.blocks(r, [2300])

    def test_trace_intersection_and_gaps(self):
        times = np.zeros((2, 6), dtype=activity.DTYPE)
        times["start"] = np.arange(12).reshape(2, 6)*10
        times["end"] = times["start"]+8
        self.assertEqual(activity.split(times)["gaps"].tolist(), [10, 10])
        times["end"][1, 3] += 4
        with self.assertRaises(AssertionError):
            activity.split(times)
        rows = np.zeros(5, dtype=activity.DTYPE)
        rows["start"] = [5, 11, 17, 26, 30]
        rows["end"] = [32, 13, 30, 30, 40]
        rows["name"] = [1, 2, 3, 2, 4]
        rows["kind"][2] = 1
        fields, _ = activity.concurrent(rows, np.array([False]*4+[True]), {
            1: "_Z11gate_kernelv", 2: "worker", 3: "D2D", 4: "rsp_chain"
        }, np.array([10, 30]), np.array([20, 40]))
        self.assertEqual(fields["gate_overlap"].tolist(), [10, 2])
        self.assertEqual(fields["kernel_overlap"].tolist(), [2, 0])
        self.assertEqual(fields["copy_overlap"].tolist(), [3, 0])


class HostTime(unittest.TestCase):
    def test_submit_bounds_include_same_gate_fused_op(self):
        x = np.zeros((4, 12), dtype=np.int64)
        x[:, 1] = [1, 1, 2, 2]
        x[:, 2] = 26802
        x[:, 4] = [1000, 1100, 1200, 1300]
        x[:, 10] = x[:, 4]+10
        self.assertEqual(progress.submit_interval(x, 26802, 500, 1400), (0, 3, 510, 100))
        self.assertEqual(progress.submit_interval(x, 26802, 1050, 1150), (0, 3, 0, 0))
        self.assertEqual(progress.submit_interval(x, 26802, 1350, 1500), (0, 3, 0, 150))
        with self.assertRaises(AssertionError):
            progress.submit_interval(x, 26802, 40, 100)

    def test_park_records(self):
        native = np.zeros((3, 12), dtype=np.int64)
        native[:, 2] = [26802, 804, -1]
        native[:, 6] = 140
        native[1, 11] = -1
        # A first arm that sees no park, followed by a real park.
        events = np.array([[0, 6, 54, 2], [0, 22, 0, 35], [0, 6, 54, 43],
                           [0, 22, 26803, 130], [2, 6, 59, 90], [2, 22, 65536, 105]])
        self.assertEqual(list(progress.projection_waits(events, native)), [(0, 54, 26802, 43, 130)])

    def test_progress_diagnostic(self):
        scale = tables.US
        # A step with projection and attention markers, a late submission
        # and a listener that did not have to wait for the GPU to finish.
        n = 2*(256+64)
        rows = np.zeros((n, 12), dtype=np.int64)
        rows[:, 0] = 1
        rows[:, 1] = np.repeat([1]*256+[3]*64, 2)
        rows[:, 2] = np.repeat(802+np.arange(n//2)*1000, 2)
        rows[:, 3] = np.arange(n) % 2
        rows[:, 4] = scale*(100+np.arange(n)*10)
        rows[:, 5] = np.arange(n)*scale
        rows[:, 10] = rows[:, 4]+scale
        rows[:, 11] = rows[:, 10]+scale
        anchors = np.array([[1, 0, 1, 7000, 7001, 7000]])*scale
        anchors[:, 0] = 1
        native = np.zeros((1, 12), dtype=np.int64)
        native[0, 2] = 26802
        native[0, 3:8] = np.array([45, 50, 55, 650, 2000])*scale
        events = np.array([[0, 6, 1, 60*scale], [0, 22, 26803, 640*scale]])
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            np.savez(path/"progress.npz", anchors=anchors, rows=rows)
            np.savez(path/"clocks.npz", listener=events)
            p = progress.timing(path, native, [0])
            self.assertEqual(p["observations"], [[0, 1, 26802, 580*scale, 561*scale, 10*scale]])
            self.assertIn("0", p["excerpts"])
            self.assertEqual(p["anchor_offsets"], [0])

    def test_background_excludes_listener_margin(self):
        scale = tables.MS
        native = np.zeros((1, 12), dtype=np.int64)
        native[0, 3:8] = np.arange(10, 15)*scale
        board = np.zeros((33, 7), dtype=np.int64)
        board[:, 0] = np.arange(33)*scale
        board[:, 1] = board[:, 0]+20
        # 5 to 19 ms is covered by the listener and margin.
        board[:, 2] = 1100
        board[5:20, 2] = 700
        board[26:31, 2] = 850
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            np.save(path/"step_clock.npy", np.array([[1, 21, 22], [23, 31, 32]])*scale)
            np.save(path/"board.npy", board)
            values = metrics.background(path, native, 2)
            self.assertEqual(values["accepted"], [5, 8])
            self.assertEqual(values["median_mhz"], [1100, 850])
            self.assertEqual(values["below_900"], [0, 5])
            before, _ = metrics.board(path, np.array([5*scale]))
            self.assertEqual(before["prior_mhz"][0], 1100)

    def test_exact_origin_and_poll_overlap(self):
        t = np.zeros((1, 12), dtype=np.int64)
        t[0, 3:9] = [1900, 1910, 1910, 1930, 4550, 4710]
        events = [dict(type="nonce", cid=0, t_ns=100), dict(type="reply", cid=0, t_ns=3700)]
        a, b = np.zeros((2, 1, 9), dtype=np.int64)
        a[0, 3:5] = [900, 0]
        b[0, 3:5] = [1500, 15]
        b[0, 6] = 1
        ep = dict(request_min_ns=[750], reply_min_ns=[100], width_ns=100)
        bounds = metrics.pickup_overlap(t, ep, (a, b))
        self.assertEqual(bounds["poll_min"][0], 350)
        self.assertEqual(bounds["poll_max"][0], 450)
        # Receipt precedes completion of send. The return starts at t4.
        child = dict(origin=1000, rows=[[0, [1000, 0, 0, 0, 0, 0, 0, 1010],
                                          [4710, 100, 25, 1, 1, 0, 0, 4730]]])
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            (path/"witness_clock.json").write_text(json.dumps(child))
            z = metrics.witness(path, t, events, ep, (a, b))
            self.assertEqual(z["pickup"][0], 800)
            self.assertEqual(z["ret"][0], 150)
            self.assertEqual(z["poll_overlap"][0], 400)
            self.assertEqual(z["poll_off"][0], 585)
            self.assertEqual(z["poll_switches"][0], 1)
            ep["width_ns"] = 20
            with self.assertRaises(AssertionError):
                metrics.witness(path, t, events, ep, (a, b))

    def test_endpoint_sum(self):
        x = dict(cid=[0, 1], pickup_min=[10, 12], return_min=[15, 11], witness=[100, 100],
                 gpu=[50, 40], ready=[9, 15], host=[6, 12])
        x = {k: np.asarray(v) for k, v in x.items()}
        tables.verify(x, 10)
        self.assertEqual(tables.components(x).sum(axis=1).tolist(), [100, 100])
        self.assertEqual(tables.components(x)[:, -1].tolist(), [35, 33])
        x["host"][0] += 1
        with self.assertRaises(AssertionError):
            tables.verify(x, 10)

    def test_crossed_order(self):
        rng = random.Random(12)
        plan = []
        for cid in (21, 184):
            for i in range(2):
                arms = ["copy", "gemm", "recover", "idle"]
                rng.shuffle(arms)
                plan.extend((cid, i, arm) for arm in arms)
        x = dict(zip(("cid", "block", "arm"), map(np.asarray, zip(*plan))))
        x.update(gpu=np.ones(16), wall=np.full(16, 2))
        r = dict(seed=12, run="pl2", repetitions=2, sampled=False, matched_roots_and_checkpoints=16)
        tables.verify_trials("r2u", r, x)
        x["arm"][1] = x["arm"][0]
        with self.assertRaises(AssertionError):
            tables.verify_trials("r2u", r, x)


class LaunchTest(unittest.TestCase):
    def test_separate_two_intervals(self):
        x = dict(ready=np.array([50165029, 123, 2413]), park_seen=np.array([581485, -1, 2006]))
        self.assertEqual(launch_rows.before_or_after(x).tolist(), [49583544, -1, 407])
        x["ready"][2] = 100
        with self.assertRaises(AssertionError):
            launch_rows.before_or_after(x)

    def test_launch_pairs(self):
        a = np.zeros((6, 10), dtype=np.int64)
        a[:, :3] = [[0, 4, 5], [0, 5, 5], [0, 4, 6], [0, 5, 6], [1, 4, 7], [1, 5, 7]]
        a[:, 3:5] = [[1, 1], [6, 2], [12, 4], [22, 6], [33, 10], [50, 20]]
        d = launch_rows.event_deltas(a, 2)
        self.assertEqual(d["launch_time"].tolist(), [15, 17])
        self.assertEqual(d["launch_cpu"].tolist(), [3, 10])
        a[1, 2] += 1
        with self.assertRaises(AssertionError):
            launch_rows.event_deltas(a, 2)

    def test_vocabulary_retry(self):
        a = np.zeros((14, 10), dtype=np.int64)
        a[:, 0] = 1
        a[:, 1:3] = [[1, 0], [1, 1], [2, 0]]+[[3, 0], [3, 1], [4, 0], [4, 1]]*2+[[2, 1], [5, 0], [5, 1]]
        a[:2, 3] = 8192
        a[[2, -3], 3] = 3
        a[:, 4] = np.arange(14)**2
        d, start, end = launch_rows.site_rows(a, 1)
        self.assertEqual(len(start), 13)
        self.assertEqual(sum(r[3] for r in d["intervals"]), end[-1]-start[0])
        self.assertEqual([r[2] for r in d["intervals"]].count(4), 2)
        a[5, 1] = 3
        with self.assertRaises(AssertionError):
            launch_rows.site_rows(a, 1)


class AllocationTest(unittest.TestCase):
    def test_intersection_and_allocator_counters(self):
        samples = np.zeros((2, 29), dtype=np.int64)
        samples[:, :3] = [[1, 3, 0], [1, 3, 1]]
        samples[:, 3] = [120, 400]
        samples[:, 9] = [360, 435]
        samples[0, 22:] = [1, 0, 0, 1, 0, 1 << 21, 911872]
        native = np.zeros((2, 12), dtype=np.int64)
        native[:, 3] = [150, 349]
        listener = np.array([[0, 4, 1, 160], [0, 5, 1, 270], [1, 4, 2, 355], [1, 5, 2, 398]])
        sites = np.array([[1, 2, 0, 3, 100], [1, 3, 0, 0, 440]])
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            np.savez(path/"launch.npz", sites=sites, listener=listener)
            def measure():
                np.savez(path/"allocation.npz", prime=np.zeros((2, 7)), observations=samples, rows=3, width=151936)
                return allocation_rows.measure(path, 1, False, native)
            r = measure()
            self.assertEqual([x["overlap_ns"] for x in r["overlaps"]], [110, 5])
            self.assertEqual(r["overlaps"][0]["begin_ns"], -30)
            self.assertEqual(r["records"][0][15], 1 << 21)
            samples[0, -1] = 128
            with self.assertRaises(AssertionError):
                measure()


class PostCommit(unittest.TestCase):
    def test_other_job_resolution_and_clock_slack(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            np.save(path/"step_clock.npy", [[100, 140, 180], [190, 210, 230]])
            start = 2*post_rows.SECOND
            span = dict(start_utc_ns=start, end_utc_ns=start+230-100+20)
            (path/"summary.json").write_text(json.dumps(span))
            off = post_rows.relative_start(path, 200, "local-19700101-000001-1")
            self.assertEqual(off["low_ns"], 100)
            self.assertEqual(off["high_ns"], post_rows.SECOND+120)
            with self.assertRaises(AssertionError):
                post_rows.relative_start(path, 240, "local-19700101-000001-1")

    def test_listener_straddles_hook_end(self):
        end = post_rows.SECOND+100
        clock = np.array([[1, 100, end], [end+1, end+40, end+50]])
        native = np.zeros((4, 10), dtype=np.int64)
        native[:, 3] = [99, 100, end-10, end]
        native[:, 7] = native[:, 3]+11
        post = post_rows.after_sync(clock, native, 2)
        self.assertEqual(post["long"][0]["ids"], [1, 2])
        self.assertEqual(post["long"][0]["done"], 1)
        x = dict(ready=np.full(4, 2), gpu=np.full(4, 8), host=np.full(4, 1))
        post_rows.validate(post, x, 2)
        post["long"][0]["done"] = 2
        with self.assertRaises(AssertionError):
            post_rows.validate(post, x, 2)

    def test_optional_allocator_observations(self):
        clock = np.array([[1, 100, 200], [240, 280, 400]])
        events = []
        for t, calls, a in [(1, list(range(7)), 103), (2, [0, 1, 2, 3, 6], 288)]:
            for j in calls:
                for after in range(2):
                    events.append([t, j, after, a+10*j+after*3, 20*t+j, 0, 0, 0, 0])
        rows = post_rows.site_rows(clock, np.asarray(events))
        self.assertEqual(rows["intervals"][3][:4], [1, 3, 33, 3])
        self.assertEqual(rows["intervals"][-1][:4], [2, 6, 68, 3])
        with self.assertRaises(AssertionError):
            post_rows.site_rows(clock, np.asarray(events[:-2]))
        events[-1][3] = 401
        with self.assertRaises(AssertionError):
            post_rows.site_rows(clock, np.asarray(events))


class EntryTest(unittest.TestCase):
    def setUp(self):
        self.n = np.zeros((2, 12), dtype=np.int64)
        self.n[:, [0, 1, 2, 3, 6, 7, 11]] = [
            [0, 1, 804, 215, 220, 290, -1], [1, 1, 804, 620, 670, 694, 49]]
        self.x = dict(gate=self.n[:, 2], t=np.array([0, 1]))
        self.events = [dict(type="sched", t=1, t_ns=25), dict(type="nonce", cid=0, t_ns=30),
                       dict(type="sched", t=2, t_ns=220), dict(type="nonce", cid=1, t_ns=409)]
        self.m = np.array([[1, 3, 0, 100, 175, 200, 0, 40, 260, 100, 300, 330, 1],
                           [2, 0, 8, 355, 410, 0, 0, 160, 650, 200, 660, 700, 0]])
        self.counts = [[3, 0], [0, 8]]

    def parse(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            np.save(path/"entry.npy", self.m)
            np.save(path/"step_clock.npy", [[70, 340, 350], [354, 730, 810]])
            return entry_rows.measurement(path, self.n, self.x, self.events, self.counts,
                                          setup=True, opened=True)

    def test_arrival_and_drain(self):
        e = self.parse()
        self.assertEqual(e["issues"], [[0, 5], [1, 189]])
        self.assertEqual(e["calls"], [[0, 45], [1, 30]])
        self.assertEqual(e["eligible"], [1, 0])
        self.assertEqual(e["during_prep"], [0])
        self.assertEqual(e["prep"], [60, 240])
        self.assertEqual(e["through_sync"], [80, 80])
        self.assertEqual(e["through_next_thread"], [60])
        self.n[0, 7] = 302
        with self.assertRaises(AssertionError):
            self.parse()

    def test_no_unjustified_open(self):
        self.m[1, 5] = 430
        with self.assertRaises(AssertionError):
            self.parse()
        self.m[1, 5] = 0
        self.n[1, 11] = -1
        with self.assertRaises(AssertionError):
            self.parse()

    def test_unrelated_gate_kept_in_interval(self):
        self.n[0, 2] = 1801
        self.n[0, 11] = 99
        e = self.parse()
        self.assertEqual(e["issues"], [[1, 189]])
        self.assertEqual(e["during_prep"], [0])
        self.assertEqual(e["calls"], [[0, 45], [1, 30]])


class Relay(unittest.TestCase):
    @staticmethod
    def observe():
        # Only the builder hook imports torch. Exercise the independent
        # clock reconstruction on a CPU without the serving environment.
        with patch.dict(sys.modules, {"repeat_gemm": object()}):
            import relay
            return relay.observe

    @staticmethod
    def capture():
        raw = np.zeros(1536, np.int32)
        # First 130 CTAs at -100 (relative to a low-word wrap), delayed
        # final pair, publication and issuer exit in the next epoch.
        raw[512:644] = -100
        raw[642:644] = 900
        raw[768:900] = 800
        raw[898:900] = 1200
        raw[1024:1156] = 2**31 - 1
        raw[1154:1156] = 2
        raw[1280:1282] = (950, 131)
        return raw

    def test_wrapped_pair(self):
        raw = self.capture()
        obs = self.observe()(raw, "last", 1600)
        self.assertEqual(obs["init"], [0]*130 + [1000]*2)
        self.assertEqual(obs["publish"], 1050)
        self.assertEqual(obs["stop"], [-1]*130 + [2]*2)
        raw[1280:1282] = (-50, 0)
        self.assertEqual(self.observe()(raw, "first", 1600)["publish"], 50)

    def test_invalid_pair(self):
        observe = self.observe()
        with self.assertRaises(AssertionError):
            observe(self.capture(), "first", 1600)
        for index, value in ((1280, 100), (1154, 4), (898, 500), (644, 1)):
            raw = self.capture()
            raw[index] = value
            with self.assertRaises(AssertionError):
                observe(raw, "last", 1600)


if __name__ == "__main__":
    unittest.main()
