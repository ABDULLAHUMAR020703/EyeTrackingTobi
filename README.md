# eyemap

Automatic, **fully local** mapping of wearable eye-tracking fixations (Tobii Pro Glasses + Pro Lab export)
onto UI screenshots: no manual clicking, no cloud. Built to run on an ordinary laptop (e.g. HP OmniBook 5).

For each fixation it:

1. looks at the scene-camera frame around the gaze point and finds the phone screen,
2. decides **which UI screenshot** is shown (designed for screens that look almost the same),
3. maps the gaze point onto that screenshot (perspective-correct homography),
4. gives it a **confidence score** (0–1) and sends anything uncertain to a **review queue** instead of guessing.

It then produces heatmaps, scanpaths, bee-swarm plots, screen visits (automatic times of interest),
AOI metrics (time to first fixation, dwell, fixation count) and custom TOI metrics.

## How it decides which screen it is

| Step | What it does |
|---|---|
| SIFT + homography (OpenCV) | Fast feature matching for every fixation. The phone may be tilted, moving, partly glary. |
| Screen-specific features | Features shared by many screens (header, nav bar) count only 25%. The decision rests on what is *different* between similar screens. |
| Twin check (pixel comparison) | For look-alike screens, the video frame is aligned to each candidate screenshot and compared pixel by pixel **only where the screenshots differ** (title, a card...). Brightness/glare-insensitive. This is what separates near-identical screens. |
| Temporal smoothing (Viterbi) | Screens stay on for seconds, so single-frame mix-ups get corrected using neighbouring fixations. Optional allowed-transitions list (app flow). |
| Screen-change check | Fixations during which the screen changed are detected and flagged. |
| SuperPoint + LightGlue (optional) | Deep-learning matcher re-checks only the hard fixations (blur, glare, close calls). CPU only. |
| Confidence + review queue | Confidence = (how many more screen-specific features matched than the runner-up) × (how many matches in total). Below `min_confidence` it goes to `review.csv` with a side-by-side image. |

Gaze markers burned into the video (Pro Lab's red circle) are masked out before matching.

## Install (Windows, on the laptop)

1. Install **Python 3.12** from python.org (tick "Add python.exe to PATH").
2. In a terminal, in this folder:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

3. Optional, experimental: the deep-learning re-check (about 1 GB of downloads, once). Off by default; enable with `lightglue: true` in the config. It is slow on CPU (seconds per hard fixation), so test it on one recording first:

```bat
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "lightglue @ git+https://github.com/cvg/LightGlue.git"
```

The first run downloads the SuperPoint/LightGlue weights (~50 MB) from GitHub. After that everything works
offline. **No recording data ever leaves the laptop**: only the software and model weights are downloaded.
If torch will not install (e.g. on some Snapdragon/ARM laptops), set `lightglue: false`. The SIFT pipeline works on its own.

## Easiest setup: one folder of videos + one export

```
my_study/
  config.yaml
  screens/                 Figma screenshots
  videos/                  all scene videos (any file names)
  all_recordings.tsv       ONE Pro Lab export with every recording
```

```yaml
references_dir: screens
output_dir: output
auto:
  videos_dir: videos
  gaze: all_recordings.tsv
```

Check the pairing before mapping:

```bat
eyemap match config.yaml
```

Each video is paired with its recording by **file name** (if it contains the participant or recording name) or else
by **video length** (the length of the video equals the time span of that recording's gaze data). Anything unclear is
listed as NOT MATCHED and skipped, never guessed. Fix those by renaming the video (e.g. `Tabish Tariq.mp4`) or
adding `pairs: {"video.mp4": "Tabish Tariq"}` under `auto`. Recordings in the export without a video are listed as
"no video yet" and skipped. Add the video later and run again.

## Updating to the latest code

Double-click `update.bat` in this folder, or run it from a terminal. It downloads the latest version from GitHub,
overwrites the code files, keeps your `.venv`, and reinstalls. No git needed.

## Prepare your data

```
my_study/
  config.yaml          (copy of config.example.yaml)
  screens/             one PNG per app screen, e.g. 01_home.png, 02_offers.png
  data/P01/scenevideo.mp4
  data/P01/P01_export.tsv
```

- **Screenshots:** export each screen from Figma at the phone's resolution. The file name becomes the screen name.
  For scrolling screens, export the full-length frame.
- **Gaze export from Pro Lab:** Data Export, with the gaze filter **Tobii I-VT (Attention)**. Include at least
  *Recording timestamp, Eye movement type, Eye movement type index, Fixation point X/Y* (or Gaze point X/Y),
  *Eye movement event duration*, *Recording name*. Columns are detected automatically. Decimal commas are handled.
- **Video:** the scene-camera video. The raw one (without the gaze overlay) is best. With the overlay, it still works (masking).
- **One export with all recordings** (Pro Lab exports all ticked recordings into one TSV): point every
  recording at the same file and add `participant_filter: "Participant name"` (or `recording_filter: "Recording 35"`).
  Matching ignores capitals and extra spaces. If the filter is missing or wrong, the error lists the names in the file.
- In Pro Lab's Data Export, tick **Recording gaze data** under Times of Interest (the whole recording).
- If the video and gaze timestamps don't start together, set `time_offset_ms`.

## Run

```bat
eyemap run config.yaml
```

Outputs in `output/`:

| File | Content |
|---|---|
| `mapped_fixations.csv` | one row per fixation: screen, x/y on the screenshot, status, confidence, review flag |
| `review.csv` + `review/*.jpg` | uncertain fixations, with video crop / chosen screen / runner-up side by side |
| `screen_visits.csv` | automatic times of interest: every continuous visit to a screen |
| `metrics_per_screen.csv` | fixations, dwell, first fixation per screen and participant |
| `metrics_aoi.csv`, `metrics_aoi_per_visit.csv` | AOI metrics (TTFF measured from the start of each screen visit) |
| `metrics_toi.csv` | metrics inside your custom TOIs |
| `summary.csv` | per recording: % mapped, off-screen, no screen, flagged, used in visuals |
| `report.html` | **open this**: every visual and table on one page (works offline) |
| `report.html` | everything below in one page: overview, data quality, combined maps, AOIs, per screen |
| `consolidated/attention_per_screen.png` | seconds of attention per screen, split by participant |
| `consolidated/timeline.png` | which screen each participant was on over time (grey ticks = unused fixations) |
| `consolidated/screen_flow.png`, `screen_transitions.csv` | how often people went from one screen to the next |
| `consolidated/gaze_plot/<screen>.png` | Tobii-style gaze plot: all visits, fixations numbered in order, colour = participant |
| `consolidated/aoi_ranked/<screen>.png` | areas of interest ranked by share of viewing time, % of people, time to first look |
| `metrics_aoi_all_recordings.csv` | the AOI numbers for every screen (auto-detected blocks, or your own `aois`) |
| `aois_suggested.yaml` | the auto-detected blocks - copy into `aois:` in the config to rename/adjust them |
| `consolidated/ALL_SCREENS_heatmap_duration.png` | **all recordings combined**: every screen's pooled heatmap on one sheet (also `_relative_duration`, `_count`, `opacity_map`) |
| `consolidated/<type>/<screen>.png` | the combined map for one screen, labelled with participants / visits / fixations |
| `metrics_all_recordings.csv` | per screen, all recordings pooled: participants, visits, fixations, dwell, share of time |
| `viz/<screen>/heatmap_duration.png` | heatmap weighted by fixation duration (all participants) |
| `viz/<screen>/heatmap_relative_duration.png` | each participant weighted equally |
| `viz/<screen>/heatmap_count.png` | heatmap by number of fixations |
| `viz/<screen>/opacity_map.png` | "fog" view: only what was looked at is visible |
| `viz/<screen>/beeswarm.png` / `beeswarm.mp4` | all participants' fixations, static and animated (t=0 when the screen appeared) |
| `viz/<screen>/scanpaths/` | one numbered scanpath per screen visit |
| `viz/<screen>/aoi_overview.png` | AOIs drawn on the screen with % of visits seen, dwell, median TTFF |
| `viz/<screen>/per_participant/` | heatmap per participant |

Fixations flagged for review are **left out of visuals and metrics until you review them**, so the visuals never contain
a guess. Set `viz: {include_unreviewed: true}` to include them anyway.

Status values: `mapped` (on the screen) · `offscreen` (phone visible, gaze next to the screen) ·
`no_screen` (phone not visible, e.g. looking away) · `no_geometry` (screen inferred from neighbours; always flagged).

## Why is a fixation missing? (`eyemap diagnose`)

```bat
eyemap diagnose config.yaml
```

Prints, per recording, how many fixations were used, recovered by tracking, flagged, off the phone, or
not recognised, plus per-screen numbers and hints (e.g. a screenshot that never matched the video).
Numbers only, no images - safe to share.

How fixations are recovered: feature matching (SIFT) handles sharp frames. Frames blurred by head
movement are then *tracked*: starting from the nearest confidently mapped fixation, the screenshot is
aligned to the blurred frame pixel-by-pixel. A result is only kept when the alignment is clearly better
for one screen than for every other candidate (and, for look-alike screens, the pixel check agrees).

## Straight from the glasses (Tobii Pro Glasses 3)

Copy the recording folders (the ones holding `scenevideo.mp4`, `gazedata.gz` and `meta/`) into one folder and use

```yaml
auto:
  recordings_dir: recordings     # one subfolder per recording, anywhere below this folder
```

No Pro Lab export is needed. The participant name comes from `meta/participant` (else the folder name).
Fixations are computed with an I-VT velocity filter that follows the Pro Lab "Attention" preset
(`gaze.glasses3` in the config), so counts will be close to, but not identical to, a Pro Lab export.
`eyemap match config.yaml` lists the folders found, with video and gaze length as a sanity check.

## Retry only the unmapped fixations (`eyemap remap`)

```
eyemap remap config.yaml --sample 300   # trial: how many more could be recovered? changes nothing
eyemap remap config.yaml                # do it, then rebuild the visuals
```
Fixations that are already mapped, and your review decisions, are kept. Progress is saved after each
recording. `output/still_unmapped/` shows frames that could not be mapped, so you can see why.

## Check accuracy (`eyemap check`)

```
eyemap check config.yaml        # then open output/check.html and click Right / Slightly off / Wrong
```

## Review the uncertain ones

Open `output/review.csv` (Excel works). Look at each `image`, and fill `correct_screen` with:
- a screen name (e.g. `03_reward_details`),
- `none` (no screen visible), or
- `ok` (the automatic choice is right).

Then run:

```bat
eyemap apply-review config.yaml
```

This updates the mapping (backup kept) and regenerates all visualisations and metrics.

## Check accuracy against your manual mapping (do this first)

Map one recording by hand in Pro Lab as you do now, export it as a CSV with columns
`start_ms, screen, x, y` (x/y on the screenshot, screen empty if none), then:

```bat
eyemap validate output\mapped_fixations.csv manual_P01.csv --recording P01
```

It reports % same screen, pixel error and the most common screen confusions. Tune `min_confidence`
(stricter means more review, fewer silent mistakes) until you're happy.

## Try it without real data

```bat
eyemap synth demo --seconds 60      # 2 participants
eyemap run demo\config.yaml
eyemap validate demo\output\mapped_fixations.csv demo\P01\ground_truth.csv --recording P01
```

This generates fake app screens (including near-identical pairs), a moving/tilted phone video with glare and a
red gaze marker, and a Pro Lab-style export with ground truth.

## Speed

SIFT stage: roughly 15–25 fixations/second on a modern laptop CPU, so a 15-minute recording takes a few minutes.
The LightGlue re-check costs about 1–3 s per hard fixation; it only runs on the flagged ones.

## Privacy

`.gitignore` excludes `data/`, `output/`, videos and TSV exports, so participant data is never committed.
