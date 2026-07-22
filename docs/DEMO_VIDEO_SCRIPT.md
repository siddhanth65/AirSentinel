# Demo Video — Shot List & Narration (3:10–3:25)

Generated video: `outputs/demo/AirSentinel_demo.mp4` (built by `scripts/make_demo_video.py`
— title cards + real dashboard captures + TTS narration; re-record with live screen capture
any time using this same script/narration). Follows CLAUDE.md §8 with one added beat: the
CEEW/DSS positioning line after the benchmark shot.

| # | Time | On screen | Narration |
|---|------|-----------|-----------|
| 1 | 0:00–0:12 | Title card: AirSentinel · tagline | "Delhi's air is the deadliest urban air in the world — India lost 1.7 million people to PM2.5 in 2022. And the city's response is reactive: enforcement acts only after the air has already turned severe. AirSentinel is built to act before." |
| 2 | 0:12–0:40 | Benchmark card: big numbers (+14.6% / +17.7% / only-model-on-severe) | "The core is a spatiotemporal graph neural network over 38 CPCB stations, forecasting PM2.5 up to 72 hours ahead. Against the hardest honest baseline — persistence — it cuts error by 14.6% at 72 hours, and 17.7% in Delhi's winter season. On severe-pollution hours it is the only model that beats persistence at every horizon. Every number is computed on our own data, on a strict temporal split, reproducible from the repo." |
| 3 | 0:40–1:10 | Dashboard: 1 km grid map @72h, P(Severe) note | "This is the command center — replaying the real November 2019 severe episode, stated plainly as a replay. Station forecasts are interpolated to a one-kilometre grid, coloured by predicted AQI. Every cell carries a calibrated probability of breaching Severe — here, the whole city, 72 hours before it happens. Delhi's official system caught 5 of 14 severe days last winter; this is exactly the gap AirSentinel targets." |
| 4 | 1:10–1:40 | Dashboard: attribution + anticipatory-impact panels | "Each forecast spike is attributed to its likely source — meteorology, stubble burning from live satellite fire data, or traffic and industry — validated against published Delhi source apportionment, not asserted. The impact panel turns forecast into exposure: 19.5 million people in Severe air at the 72-hour horizon — over 900 million person-hours the city could act on, days in advance." |
| 5 | 1:40–2:15 | Dashboard: enforcement ranking + 5-language advisory | "The agent layer turns numbers into action. Zone ranking is deterministic code reading the model's output — the language model only phrases and translates, so it can never invent a number. The result: a ranked enforcement list with forecast, probability and dominant source per zone — and one grounded citizen advisory in five of Delhi's languages, every translation validated, every figure traceable." |
| 6 | 2:15–2:45 | Architecture card (3-layer diagram) | "Three honest layers. Public data — CPCB stations, ERA5 weather, satellite fire — feeds a forecaster benchmarked against four baselines on a shared mask. Layer two grids the forecast with attribution and calibrated uncertainty into one structured JSON. Layer three reads only that JSON. Layer boundaries are honesty boundaries — and the whole stack runs on one laptop GPU and free public APIs." |
| 7 | 2:45–3:10 | Business-impact card (9.5% GDP · zero-hardware · config-driven) | "Air pollution costs India nine and a half percent of GDP. Delhi has already paid for its monitoring network — AirSentinel is the zero-new-hardware intelligence layer that converts it from reactive to anticipatory. The same pipeline deploys to any Indian city from one config file." |
| 8 | 3:10–3:22 | End card: logo + GitHub link | "AirSentinel. From reactive monitoring to anticipatory intervention. Code, benchmarks, and every number in this video are on GitHub." |

**Honesty notes baked in:** the replay disclosure is spoken *and* on screen (shot 3); the
severe-episode claim is scoped ("the only model **in our benchmark**"); no borrowed number
is presented as ours (CEEW/Lancet figures are attributed on screen).
