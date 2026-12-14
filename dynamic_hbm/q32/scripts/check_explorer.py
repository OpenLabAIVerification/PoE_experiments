"""Exercise all selectors and slider boundaries in Chromium, with network disabled."""

import argparse
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
output = root.parent / "scratch/q32"
output.mkdir(parents=True, exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument("--partial", action="store_true")
parser.add_argument("--draft", action="store_true", help="Allow pending comparison panels")
a = parser.parse_args()
problems = []
with sync_playwright() as pw:
    with pw.chromium.launch(headless=True, args=["--disable-gpu"]) as browser:
        for name, w, h in (
            ("desktop", 1380, 960),
            ("medium", 1100, 870),
            ("tablet", 820, 940),
            ("phone", 390, 844),
            ("narrow", 320, 710),
        ):
            page = browser.new_page(
                viewport={"width": w, "height": h}, device_scale_factor=1, offline=True
            )
            page.on("pageerror", lambda e: problems.append(str(e)))
            page.on(
                "request",
                lambda r: problems.append(r.url) if not r.url.startswith("file:") else None,
            )
            page.goto((root / "explorer.html").as_uri())

            def check(page=page, w=w, name=name):
                assert not problems, problems
                assert page.evaluate("document.documentElement.scrollWidth") <= w, (
                    name,
                    page.evaluate("document.documentElement.scrollWidth"),
                )
                assert not re.search(r"NaN|undefined|Infinity", page.locator("body").inner_text())

            check()
            assert "70% target" in page.locator("#reading").inner_text()
            assert page.locator("#profile option").count() == (3 if a.partial else 4)
            assert page.locator("#area path").count() == 4
            assert "%" in page.locator("#serviceLoss").inner_text()
            assert "generated tokens" in page.locator("#matched").inner_text()
            assert "%" in page.locator("#chance").inner_text()
            assert "%" in page.locator("#coldLoss").inner_text()
            if not a.partial:
                assert page.locator("#profile").input_value() == "extended"
                assert page.evaluate("d.traces.extended.average[0]") >= 70
                assert page.evaluate("d.outputs.after_first_until_last") >= 0.7
                assert "74.96%" in page.locator("#idleStats").inner_text()
            if not (a.partial or a.draft):
                assert page.locator("#serviceProfile").input_value() == "high"
                assert page.evaluate(
                    """!!(d.kv && d.scope && d.high && d.ranks && d.footprints && d.routed
                       && d.ceiling && d.clocks.length===3 && d.sizes && d.layers && d.gated)"""
                )
                assert page.locator("#honestDelay").is_visible()
            if page.evaluate("!!d.ceiling"):
                assert "3.77%" in page.locator("#curveRate").inner_text()
                assert "35 of 929" in page.locator("#curveSummary").inner_text()
                assert "379 of 862" in page.locator("#curveHalf").inner_text()
                for study in page.evaluate("Object.keys(d.ceiling)"):
                    page.select_option("#ceilingStudy", study)
                    for clock_name in ("nonce", "timer"):
                        page.select_option("#ceilingClock", clock_name)
                        for key, budget in (("End", 100), ("Home", 0), ("ArrowRight", 1)):
                            page.locator("#falseBudget").press(key)
                            assert page.locator("#curve circle").count() == 1
                            assert int(page.locator("#falseBudget").input_value()) == budget
                            assert page.locator("#curveRate").inner_text() == page.evaluate(
                                """() => {
                                    const t=d.ceiling[$("ceilingStudy").value][$("ceilingClock").value];
                                    const n=+$("falseBudget").value===100?t.host:
                                        t.at_most_local_percent[$("falseBudget").value].max_host;
                                    return pct(n/t.host,2)
                                }"""
                            )
                            check()
                page.select_option("#ceilingStudy", "whole_image")
                page.select_option("#ceilingClock", "nonce")
                if name in ("desktop", "phone"):
                    page.locator("#ceiling").screenshot(path=output / f"q32-{name}-curve.png")
                    page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
            if page.evaluate("!!d.sizes"):
                assert page.locator("#manySizes").is_visible()
                for width in page.evaluate("Object.keys(d.sizes.windows)"):
                    page.select_option("#windowSize", width)
                    for event in ("0", "2", "1"):
                        page.select_option("#windowEvent", event)
                        assert page.locator("#manyTable tbody tr").count() == 6
                        assert page.locator("#manyTable .sel td:last-child").inner_text() == (
                            page.evaluate(
                                """pct(d.sizes.windows[$("windowSize").value]["500"]
                                     [+$("windowEvent").value],2)"""
                            )
                        )
                        check()
                page.select_option("#windowSize", "10")
            if page.evaluate("!!d.kv"):
                assert not page.locator("#inService").is_hidden()
                if not a.partial:
                    assert "926 of 929" in page.locator("#headline").inner_text()
                for clock in ("work", "total", "witness"):
                    page.select_option("#clock", clock)
                    assert page.locator("#serving tbody tr").count() == 3
                    check()
                page.select_option("#clock", "witness")
                for sec in (1, 5, 10, 20, 30):
                    page.select_option("#interval", str(sec))
                    assert "paired blocks" in page.locator("#overlap").inner_text()
                    if page.evaluate("!!d.ranks"):
                        assert page.locator("#rankWindows").is_hidden() == (sec == 1)
                    assert page.locator(
                        "#windowStats .pairValue"
                    ).all_inner_texts() == page.evaluate(
                        """() => {
                            const w = d.kv.windows.find(x => x.seconds === +$("interval").value);
                            return [pct(w.late.local,2), pct(w.late.host,2)]
                        }"""
                    )
                    check()
                page.select_option("#interval", "10")
            if page.evaluate("!!d.scope"):
                assert not page.locator("#scope").is_hidden()
                assert page.locator("#rate option").count() == 6
                assert "10,950" in page.locator("#scopeSource").inner_text()
                for recipe in ("bulk", "scatter", "chunk_c2", "mix"):
                    page.select_option("#recipe", recipe)
                    assert page.locator("#scopeTable tbody tr").count() == 6
                    assert page.locator("#scopeTable .sel span").all_inner_texts() == page.evaluate(
                        """() => ["joint","dynamic"].map(t =>
                            pct(d.scope.samples[t+"/500"][$("recipe").value],2))"""
                    )
                    assert "500 MiB" in page.locator("#scopeNote").inner_text()
                    check()
            if page.evaluate("!!d.footprints"):
                assert not page.locator("#reach").is_hidden()
                for lane in ("scatter", "chunk_c2"):
                    page.select_option("#laneRecipe", lane)
                    for command, pos in (("End", 20), ("Home", 1), ("ArrowRight", 2)):
                        page.locator("#draws").press(command)
                        assert int(page.locator("#draws").input_value()) == pos
                        assert page.locator(
                            "#cumulative .pairValue"
                        ).all_inner_texts() == page.evaluate(
                            """() => ["joint","dynamic"].map(t =>
                                pct(d.footprints[t+"/"+$("laneRecipe").value].curve[$("draws").value-1],2))"""
                        )
                        check()
                page.locator("#draws").press("End")
            if page.evaluate("!!d.routed"):
                assert not page.locator("#routed").is_hidden()
                for route in ("bulk", "scatter", "chunk_c2"):
                    page.select_option("#routeLabel", route)
                    if page.evaluate("!!d.routed.dynamic_minus_joint[$('routeLabel').value]"):
                        assert page.locator("#routeTable tbody tr").count() == 5
                        assert "50%" in page.locator("#routeEffect").inner_text()
                        assert "500 MiB" in page.locator("#routeSetup").inner_text()
                    check()
            if page.evaluate("!!d.layers"):
                assert page.locator("#pause").is_visible()
                for stat in ("p99", "high", "p95", "median"):
                    page.select_option("#pauseStat", stat)
                    assert page.locator("#pauseTimes tbody tr").count() == 4
                    assert page.locator(
                        "#pauseTimes tbody tr:first-child td:last-child"
                    ).inner_text() == page.evaluate(
                        """fmt(d.layers.evaluation[1].all.wait_ms[$("pauseStat").value],2)+" ms" """
                    )
                    check()
                for extra in ("0", "8", "4", "2", "1"):
                    page.select_option("#delaySteps", extra)
                    assert page.locator("#delayedKV .pairValue").all_inner_texts() == page.evaluate(
                        """d.layers.delayed.map(a=>fmt(a[$('delaySteps').value].mean/1048576,2)+" MiB")"""
                    )
                    check()
                if name in ("desktop", "phone"):
                    page.locator("#pause").screenshot(path=output / f"q32-{name}-pause.png")
                    page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
            for item in page.evaluate("Object.keys(d.intervals)"):
                page.select_option("#intervalRun", item)
                assert page.locator("#sensitivity tbody tr").count() == 3
                assert page.locator("#intervalSize .scopeValue").all_inner_texts() == page.evaluate(
                    """[fmt(d.intervals[$('intervalRun').value].packet/1e3,1)+' KB',
                     fmt(d.intervals[$('intervalRun').value].private/1e9,2)+' GB']"""
                )
                check()
            if name in ("desktop", "phone") and page.locator("#localCheck").is_visible():
                page.locator("#localCheck").screenshot(path=output / f"q32-{name}-local.png")
                page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
            check()
            assert "94.2%" in page.locator("#bars").inner_text()
            assert "16.47%" in page.locator("#deadlineNote").inner_text()
            assert "88.44%" in page.locator("#forecast").inner_text()
            assert "990.5 MB" in page.locator("#boundValue").inner_text()
            if name in ("desktop", "phone", "narrow"):
                page.screenshot(path=output / f"q32-{name}.png", full_page=True)
                page.screenshot(path=output / f"q32-{name}-top.png")
            for key in (
                "idleTime",
                "skip",
                "profile",
                "rate",
                "duration",
                "count",
                "age",
                "serviceProfile",
            ):
                for i in range(page.locator(f"#{key} option").count()):
                    page.select_option(f"#{key}", index=i)
                    check()
            page.select_option("#profile", "expanded")
            assert "95.85%" in page.locator("#reading").inner_text()
            assert not page.locator("#unbound").is_hidden()
            page.select_option("#idleTime", "10")
            assert "100.00%" in page.locator("#idleStats").inner_text()
            page.select_option("#age", "128")
            assert "70.06%" in page.locator("#liveAge").inner_text()
            for placement in ("host", "peer"):
                page.select_option("#placement", placement)
                for baseline in ("direct", "indexed"):
                    page.select_option("#baseline", baseline)
                    for size in (100, 250, 500, 1024, 2048):
                        page.select_option("#size", str(size))
                        check()
                        assert page.locator("#timings tbody tr").count() == 3
                        if placement == "host" and baseline == "indexed" and size == 500:
                            assert (
                                page.locator("#timings tbody td:last-child").all_inner_texts()
                                == ["0"] * 3
                            )
            page.locator("#time").press("End")
            assert "30:00" in page.locator("#details").inner_text()
            page.locator("#time").press("Home")
            assert "00:00" in page.locator("#details").inner_text()
            page.select_option("#cost", "gap")
            assert "956.9 MB" in page.locator("#boundValue").inner_text()
            page.locator("#context").check()
            assert "404.5 MB" in page.locator("#boundValue").inner_text()
            page.locator("#board").check()
            assert "937.8 MB" in page.locator("#boundValue").inner_text()
            page.locator("#link").press("End")
            assert page.locator("#boundValue").inner_text() == page.evaluate(
                "decimal(956913664-552402944+533331968+20e9*d.deadline)"
            )
            check()
            page.close()
            print(name, "OK", flush=True)
