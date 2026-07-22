"""Build the 3-4 min demo video: title cards + real dashboard captures + TTS narration.

    python scripts/make_demo_video.py            # -> outputs/demo/AirSentinel_demo.mp4

Pipeline: edge-tts narration (en-IN neural voice) -> playwright/chromium renders title
cards and screenshots the REAL running Streamlit dashboard -> ffmpeg assembles one MP4.
Narration text lives in docs/DEMO_VIDEO_SCRIPT.md (kept in sync by hand).
Needs: pip install playwright edge-tts && python -m playwright install chromium; ffmpeg on PATH.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = REPO / "outputs" / "demo" / "work"
OUT = REPO / "outputs" / "demo" / "AirSentinel_demo.mp4"
WORK.mkdir(parents=True, exist_ok=True)

VOICE = "en-IN-NeerjaNeural"
W, H, FPS = 1920, 1080, 30
DASH_URL = "http://localhost:8501"

# ---------------------------------------------------------------- segments
# (name, visual: "card:<key>" | "shot:<key>", narration)
SEGMENTS = [
    ("s1", "card:title",
     "Delhi's air is the deadliest urban air in the world. India lost one point seven "
     "million people to PM2.5 in 2022. And the city's response is reactive: enforcement "
     "acts only after the air has already turned severe. AirSentinel is built to act before."),
    ("s2", "card:bench",
     "The core is a spatiotemporal graph neural network over thirty-eight CPCB stations, "
     "forecasting PM2.5 up to seventy-two hours ahead. Against the hardest honest baseline, "
     "persistence, it cuts error by fourteen point six percent at seventy-two hours, and "
     "seventeen point seven percent in Delhi's winter season. On severe pollution hours it "
     "is the only model in our benchmark that beats persistence at every horizon. Every "
     "number is computed on our own data, on a strict temporal split, reproducible from the repo."),
    ("s3", "shot:map",
     "This is the command center, replaying the real November 2019 severe episode, stated "
     "plainly as a replay. Station forecasts are interpolated to a one kilometre grid, "
     "coloured by predicted A Q I. Every cell carries a calibrated probability of breaching "
     "Severe. Here, the whole city, seventy-two hours before it happens. Delhi's official "
     "system caught five of fourteen severe days last winter. This is exactly the gap "
     "AirSentinel targets."),
    ("s4", "shot:attr",
     "Each forecast spike is attributed to its likely source: meteorology, stubble burning "
     "from live satellite fire data, or traffic and industry, validated against published "
     "Delhi source apportionment, not asserted. The impact panel turns forecast into "
     "exposure: nineteen and a half million people in Severe air at the seventy-two hour "
     "horizon. Over nine hundred million person hours the city could act on, days in advance."),
    ("s5", "shot:agent",
     "The agent layer turns numbers into action. Zone ranking is deterministic code reading "
     "the model's output. The language model only phrases and translates, so it can never "
     "invent a number. The result: a ranked enforcement list with forecast, probability and "
     "dominant source per zone, and one grounded citizen advisory in five of Delhi's "
     "languages, every translation validated, every figure traceable."),
    ("s6", "card:arch",
     "Three honest layers. Public data, CPCB stations, ERA5 weather and satellite fire, "
     "feeds a forecaster benchmarked against four baselines on a shared mask. Layer two "
     "grids the forecast with attribution and calibrated uncertainty into one structured "
     "JSON. Layer three reads only that JSON. Layer boundaries are honesty boundaries. And "
     "the whole stack runs on one laptop GPU and free public APIs."),
    ("s7", "card:impact",
     "Air pollution costs India nine and a half percent of GDP. Delhi has already paid for "
     "its monitoring network. AirSentinel is the zero new hardware intelligence layer that "
     "converts it from reactive to anticipatory. The same pipeline deploys to any Indian "
     "city from one config file."),
    ("s8", "card:end",
     "AirSentinel. From reactive monitoring to anticipatory intervention. Code, benchmarks, "
     "and every number in this video are on GitHub."),
]

# ---------------------------------------------------------------- title cards
_BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@600;700&display=swap');
*{margin:0;padding:0;box-sizing:border-box;}
body{width:1920px;height:1080px;background:#020617;color:#f8fafc;
     font-family:'IBM Plex Sans',system-ui,sans-serif;display:flex;
     align-items:center;justify-content:center;overflow:hidden;}
.wrap{width:1560px;}
h1{font-family:'Space Grotesk',sans-serif;font-size:96px;font-weight:700;letter-spacing:-0.02em;}
.accent{color:#38bdf8;text-shadow:0 0 30px rgba(56,189,248,.4);}
.sub{color:#94a3b8;font-size:34px;margin-top:18px;}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:28px;margin-top:56px;}
.tile{border:1px solid #16202e;background:linear-gradient(180deg,#0b1422,#070d18);
      border-radius:22px;padding:44px 40px;}
.tile .v{font-family:'Space Grotesk',sans-serif;font-size:88px;font-weight:700;color:#22c55e;
         text-shadow:0 0 34px rgba(34,197,94,.32);line-height:1;}
.tile .k{color:#8aa0b6;font-size:26px;margin-top:18px;line-height:1.45;}
.note{color:#64748b;font-family:'JetBrains Mono',monospace;font-size:24px;margin-top:44px;}
.box{border:1px solid #16202e;background:linear-gradient(180deg,#0c1422,#060b14);
     border-radius:18px;padding:30px 36px;font-size:30px;line-height:1.5;}
.arrow{color:#38bdf8;text-align:center;font-size:40px;margin:10px 0;}
.mono{font-family:'JetBrains Mono',monospace;color:#cbd5e1;}
</style>"""

CARDS = {
    "title": _BASE_CSS + """
<div class="wrap" style="text-align:center;">
  <h1>Air<span class="accent">Sentinel</span></h1>
  <div class="sub">Anticipatory Air-Quality Intelligence · Delhi</div>
  <div class="sub" style="margin-top:44px;font-size:40px;color:#f8fafc;">
    From <b style="color:#ef4444;">reactive monitoring</b> to
    <b style="color:#22c55e;">anticipatory intervention</b></div>
  <div class="note">ET AI Hackathon 2.0 · Problem Statement #5 · 1,718,000 deaths in 2022
  attributable to PM2.5 (Lancet Countdown 2025)</div>
</div>""",
    "bench": _BASE_CSS + """
<div class="wrap">
  <h1 style="font-size:64px;">Forecast skill, <span class="accent">honestly measured</span></h1>
  <div class="sub">PM2.5 RMSE vs persistence · 38 CPCB stations, 2015-2020 · strict temporal
  split · shared support mask</div>
  <div class="kpis">
    <div class="tile"><div class="v">+14.6%</div><div class="k">72h, full test window<br>(also beats DLinear, ARIMA, seasonal-naive)</div></div>
    <div class="tile"><div class="v">+17.7%</div><div class="k">72h, winter focus season<br>Oct 2019 – Feb 2020</div></div>
    <div class="tile"><div class="v">only<br>model</div><div class="k">beating persistence on severe
    hours (&gt;250 µg/m³) at every horizon — DLinear loses there</div></div>
  </div>
  <div class="note">Baselines locked before any neural network. COVID out-of-distribution slice
  reported separately, not hidden. Reproduce: scripts/run_baselines.py → train.py → rescore.py</div>
</div>""",
    "arch": _BASE_CSS + """
<div class="wrap">
  <h1 style="font-size:60px;">Three layers, <span class="accent">honesty boundaries</span></h1>
  <div style="margin-top:48px;">
    <div class="box"><b>Layer 1 — Forecast.</b> <span class="mono">CPCB stations + ERA5 meteo +
    VIIRS fire (lagged)</span> → ST-GNN, 24/48/72h · benchmarked vs persistence · ARIMA ·
    seasonal-naive · DLinear</div>
    <div class="arrow">▼</div>
    <div class="box"><b>Layer 2 — Grid + attribution.</b> 1 km IDW grid · gradient×input source
    split + MC-dropout confidence · split-conformal P(Severe) + 90% interval →
    <span class="mono">one structured JSON</span></div>
    <div class="arrow">▼</div>
    <div class="box"><b>Layer 3 — Agent.</b> deterministic zone ranking (Python) · LLM phrases +
    translates <b>only</b> · 5-language validated advisories · every number traceable</div>
  </div>
  <div class="note">One laptop, one 4 GB GPU, free public APIs. 41 tests guard the honesty rules.</div>
</div>""",
    "impact": _BASE_CSS + """
<div class="wrap">
  <h1 style="font-size:64px;">The <span class="accent">business case</span></h1>
  <div class="kpis" style="margin-top:64px;">
    <div class="tile"><div class="v">9.5%</div><div class="k">of India's GDP lost to air pollution
    in 2022 — $339.4 bn (Lancet Countdown 2025)</div></div>
    <div class="tile"><div class="v">₹0</div><div class="k">new hardware — a software layer on
    Delhi's already-funded CAAQMS network (~₹1.5 cr/station/yr)</div></div>
    <div class="tile"><div class="v">1 file</div><div class="k">of config to deploy the same
    pipeline to any CPCB-equivalent city</div></div>
  </div>
  <div class="note">Status quo (CEEW, Oct 2025): 5 of 14 severe days predicted; GRAP triggered on
  observed — not forecast — AQI. That is the gap this closes.</div>
</div>""",
    "end": _BASE_CSS + """
<div class="wrap" style="text-align:center;">
  <h1>Air<span class="accent">Sentinel</span></h1>
  <div class="sub" style="font-size:40px;color:#f8fafc;margin-top:36px;">From reactive monitoring
  to anticipatory intervention.</div>
  <div class="note" style="font-size:28px;">Code · benchmarks · reproduction path — GitHub
  (link in submission) · MIT License</div>
</div>""",
}

# ---------------------------------------------------------------- steps
async def make_narration() -> None:
    import edge_tts
    for name, _, text in SEGMENTS:
        mp3 = WORK / f"{name}.mp3"
        if not mp3.exists():
            await edge_tts.Communicate(text, VOICE, rate="+4%").save(str(mp3))
            print(f"[tts] {mp3.name}")


def make_frames() -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--force-color-profile=srgb"])
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)

        for key, html in CARDS.items():
            png = WORK / f"card_{key}.png"
            page.set_content(html)
            page.wait_for_timeout(1200)  # let webfonts land
            page.screenshot(path=str(png))
            print(f"[card] {png.name}")

        # real dashboard captures (streamlit must already be running on :8501)
        page.goto(DASH_URL, wait_until="networkidle", timeout=60_000)
        page.wait_for_timeout(15_000)  # streamlit render + pydeck WebGL tiles
        shots = [  # (anchor text, shot key, px scrolled DOWN after anchoring to top)
            ("Forecast horizon", "map", 0),          # map canvas + P(Severe) note
            ("3 · Source attribution", "attr", -80),  # attribution % + impact tiles
            ("5 · Agent", "agent", -60),              # enforcement table + advisories
        ]
        for anchor, key, off in shots:
            loc = page.get_by_text(anchor).first
            loc.evaluate("el => el.scrollIntoView({block:'start'})")
            if off:
                page.mouse.wheel(0, off)
            page.wait_for_timeout(4000)  # settle + let map tiles land
            page.screenshot(path=str(WORK / f"shot_{key}.png"))
            print(f"[shot] shot_{key}.png")
        browser.close()


def _dur(mp3: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(mp3)],
        capture_output=True, text=True, check=True)
    return float(json.loads(out.stdout)["format"]["duration"])


def assemble() -> None:
    parts = []
    for name, visual, _ in SEGMENTS:
        kind, key = visual.split(":")
        png = WORK / (f"card_{key}.png" if kind == "card" else f"shot_{key}.png")
        mp3 = WORK / f"{name}.mp3"
        d = _dur(mp3) + 0.7  # breathing room after each narration
        seg = WORK / f"{name}.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-loop", "1", "-i", str(png), "-i", str(mp3),
            "-t", f"{d:.2f}", "-r", str(FPS),
            "-vf", f"scale={W}:{H},fade=t=in:st=0:d=0.4,fade=t=out:st={d-0.5:.2f}:d=0.5,format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "19",
            "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2", "-shortest",
            str(seg)], check=True, capture_output=True)
        parts.append(seg)
        print(f"[seg] {seg.name}  {d:.1f}s")

    lst = WORK / "concat.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(OUT)], check=True, capture_output=True)
    total = sum(_dur(p) for p in parts)
    print(f"\n[done] {OUT}  ({total/60:.0f}:{total%60:04.1f} min)")


def main() -> None:
    dash = None
    try:
        asyncio.run(make_narration())
        dash = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run",
             str(REPO / "src" / "airsentinel" / "dashboard" / "app.py"),
             "--server.headless", "true", "--server.port", "8501"],
            cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(10)
        make_frames()
    finally:
        if dash:
            dash.terminate()
    assemble()


if __name__ == "__main__":
    main()
