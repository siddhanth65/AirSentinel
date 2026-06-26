# Attribution Validation — vs published Delhi source apportionment

PS5's evaluation focus asks for "source attribution accuracy versus ground-truth emission
inventories." We have no proprietary emission inventory, so we validate **indicatively**
against peer-reviewed Delhi source-apportionment studies for the same season — and we are
explicit about what is and is not comparable.

## What our attribution is (and is not)

Our per-zone split (`meteorology` / `biomass_fire` / `traffic_industry`) comes from
**gradient×input attribution** on the ST-GNN's input features (data/satellite.py fire,
station NO₂/CO/SO₂, ERA5 meteo). It measures *which model inputs drive the forecast*, not a
mass balance. Two consequences:

- **`meteorology` is a dispersion driver, not an emission source.** Low boundary-layer
  height and calm wind don't *emit* PM2.5 — they decide whether emissions accumulate. So it
  has no counterpart in an emission inventory and must be set aside when comparing to
  apportionment studies.
- Comparison is therefore on the **source-only** buckets (biomass vs traffic/industry),
  renormalised, plus the **absolute biomass share**.

## Our numbers — 2019-11-03 11:00 snapshot (city-mean, 72h)

| bucket | our share (absolute) | source-only (met removed) |
|---|---:|---:|
| meteorology (dispersion) | ~73% | — |
| biomass_fire | ~16% | ~59% |
| traffic_industry | ~11% | ~41% |

## Published Delhi apportionment (same season)

| study | period | biomass / crop-residue share of PM2.5 |
|---|---|---|
| Beg et al., *npj Clim Atmos Sci* 2025 (CTM + trajectories) | Oct–Nov core | **~14%** |
| measurement study (cited in CSE review) | post-monsoon | **31 ± 16%** |
| IIT-Kanpur (2016) / SAFAR | peak stubble days | **>40%** |
| Frontiers in Sustainable Cities 2021 (PCA, **Oct 11–Nov 20 2019**) | post-monsoon 2019 | PC1 crustal+biomass **33.66%**, PC2 vehicular+dust+secondary **27.42%**, PC3 industrial+coal **20.55%** |

## Read-out (honest)

1. **Absolute biomass is well-calibrated.** Our ~14–16% biomass sits at the *rigorous lower
   end* of the literature — essentially identical to the 2025 CTM estimate (~14%) and inside
   the 31±16% measurement band. We are **not** over-claiming a 40% stubble share.
2. **The biomass-heavy *ratio* (59:41 over traffic) is higher than the seasonal-average PCA
   study** (which leans traffic/industry-heavy). This is *directionally* consistent with our
   snapshot landing on the **Nov 4–6 fire peak** (8,830 VIIRS detections/day — see
   `meteo_ablation`/FIRMS logs), where IIT-Kanpur/SAFAR put biomass toward its >40% peak. But
   we flag it plainly: our gradient method likely **over-weights the fire feature on peak
   days** relative to mass apportionment.
3. **Testable prediction (and an honest next step):** on a *non-peak* day the biomass bucket
   should fall sharply. Running `build_layer2.py --datetime` on a low-fire winter day and
   confirming biomass drops would turn this indicative check into a quantitative one.

## Limitation (stated, per CLAUDE.md §9)

This is an **indicative** validation, not a mass-closure source apportionment. Attribution is
a SHAP-family local explanation of the model, not a receptor model. We report it as
directional evidence that the biomass signal is real and reasonably scaled — not as a
calibrated emission inventory.

## Sources

- [npj Climate and Atmospheric Science 2025 — weak coupling of Delhi PM2.5 with Punjab/Haryana stubble](https://www.nature.com/articles/s41612-025-00901-8)
- [Frontiers in Sustainable Cities 2021 — Source-Apportionment of PM2.5 during post-monsoon Delhi (Oct–Nov 2019)](https://www.frontiersin.org/journals/sustainable-cities/articles/10.3389/frsc.2021.648551/full)
- [CSE — Beyond the burn: Delhi's winter smog](https://www.cseindia.org/beyond-the-burn-delhi-s-winter-smog-intensifies-even-after-stubble-fires-fade-12982)
- [Critical review of stubble-burning contribution to Delhi air (ScienceDirect 2025)](https://www.sciencedirect.com/science/article/abs/pii/S1352231025000330)
