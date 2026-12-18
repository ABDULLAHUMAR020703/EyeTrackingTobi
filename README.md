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

## If a run is interrupted (resume)

`eyemap run` saves each recording's result in `output/checkpoints/` as soon as that recording is finished. If you close the
window, lose power, or press Ctrl+C, run the same command again: finished recordings are reused ("reused the result saved ...")
and only the rest is mapped. A saved result is reused **only** if nothing it depends on has changed: the config's matching /
review / temporal / tracking / gaze settings, every screenshot (by content), that recording's video and gaze files, its
filters and time offset, and the mapping code itself (so after `update.bat` everything is mapped again). Otherwise it says
why and maps that recording again. A damaged checkpoint is ignored the same way. `eyemap run config.yaml --fresh` ignores
all saved results. Only a recording that was mid-way when it stopped is lost. Checkpoints stay on this computer (inside
`output/`, which is never committed); delete the `checkpoints` folder any time to free the space.

## Why are so many fixations unmapped? (`eyemap why`)

`eyemap diagnose` says how many fixations found no screen, but not whether the phone was out of view or simply not recognised.
`eyemap why config.yaml` writes `output/why.html`: a sample of unmapped frames (spread evenly over the recordings; `-n 60` for
more, `--recording NAME` to look at one recording, e.g. one that mapped nothing). For each, tap what is happening:
*no phone in view*, *phone tiny / blurry / covered*, *phone clear but not one of my screens*, *phone clear and it IS one of my screens*,
or *can't tell* (keys 1-5 work too). Answers are saved in the browser while you work. **Copy summary** puts a counts-only table
(per recording and answer) on the clipboard, safe to share; **Download answers** saves them as CSV. It changes nothing in the results.
The pictures are written to `output/why/` and stay on this computer.

## One recording maps badly (`eyemap probe`)

`eyemap probe config.yaml --recording "NAME"` samples fixations from that recording and from the recording that maps best
(`--compare NAME` to choose another, `-n 60` for a bigger sample), measures the video frames (sharpness, brightness, image
features, whether the gaze lies inside the frame) and tries the matcher under a few settings: as configured, whole frame
instead of the crop around the gaze, and enlarged. It prints a table of numbers only and changes nothing. If the whole-frame or
enlarged variants map much more than the configured one, change `matching.roi_size` / `matching.frame_upscale` in the config.

## A participant's phone looks different from Figma (`eyemap grab` + `run --only`)

If one recording maps almost nothing although the phone is clear in the video (another phone, dark mode, text size, app
version), make reference screens from **that recording's own video**:

```bat
eyemap grab config.yaml --recording "NAME"
```
Open `output/grab.html` (offline; frames from the video, one every 2 s, `--every 1` for more). On a frame where the phone is clear,
click the 4 corners of the phone **screen** (top-left, top-right, bottom-right, bottom-left; drag to adjust), type a name
(e.g. `Home screen - NAME`), **Save this screen**. Repeat for each screen you need, then **Download grabs.json** and move it into the
output folder. Then:

```bat
eyemap grab config.yaml --recording "NAME" --apply
eyemap run config.yaml --only "NAME"
```
`--apply` straightens each marked screen into a rectangular PNG in the screens folder (the whole file is checked first; nothing is
written if anything is wrong; an existing screen is never replaced unless `--overwrite`). `run --only NAME [NAME ...]` maps just those
recordings against all screens and leaves every other recording's result exactly as it was (hand decisions are kept as always).
**Screens that came out sideways, upside down or mirrored** (clicking the corners in another order turns them; going anticlockwise
mirrors them; `grab` now refuses an anticlockwise order): fix them *before* mapping with

```bat
eyemap orient config.yaml --recording "NAME"
```
Open `output/orient.html`: each grabbed screen sits beside its Figma screen. Use *Turn left / Turn right / Mirror* until the left looks
exactly like the right, press *It is right: confirm*, download `orient_answers.json`, move it into `output`, then
`eyemap orient config.yaml --recording "NAME" --apply`. The files are changed in place (originals kept in `output/orient_backup`, a
repeat is refused), pairings made for those screens are removed, and you then run `eyemap run config.yaml --only "NAME"` again,
because positions found on a wrongly turned screen are meaningless.

At this point that participant's dots are on *their* screens. To get them onto the Figma screens (so heatmaps, scan paths, AOIs and
metrics are consistent and no extra screens appear), pair them up:

```bat
eyemap equate config.yaml --recording "NAME"
```
Open `output/equate.html`. For each screen made from the video, choose the **same screen in Figma** (thumbnail strip; the page suggests
the one the name starts with). Keep **Same layout (scale to fit)** if both are laid out alike. If the layouts differ, choose **Align with
points** and click the **same spot on both pictures, alternating left, right, left, right** (at least 4 pairs, spread over the screen).
**No Figma equivalent** keeps a screen as a screen of its own. Press **Confirm** on each card, **Download equate_answers.json**, move it
into the output folder, then:

```bat
eyemap equate config.yaml --recording "NAME" --apply
```
The whole file is checked first (nothing is stored if anything is wrong); `mapped_fixations.csv` is backed up
(`.before_equate`) and every fixation of that recording on a made-from-video screen is moved onto its Figma screen, with its position
converted (a column `screen_original` remembers where it came from; a dot that falls outside the Figma screen becomes *off-screen*).
The pairing is stored in `output/equivalents.json`, so `eyemap run` and `eyemap remap` convert automatically from then on, and
repeating `--apply` changes nothing. The stand-in screens are used **only** when mapping that participant's recording (so they can
never change anyone else's result) and are hidden from the visuals, `diagnose` and the `fix` page's screen picker.

## Check accuracy (`eyemap check`)

```
eyemap check config.yaml        # then open output/check.html and click Right / Slightly off / Wrong
```

## Fix screen and position by hand (`eyemap fix`)

Use this when the automatic mapping is wrong or unsure: look-alike screens (receipts that differ by one word), screens that
differ from the video (an ad banner, other amounts), or fixations that stayed unmapped. `eyemap check` only measures how
accurate the mapping is; `eyemap fix` lets you **correct** it - both the screen and the position of the dot.

```bat
eyemap fix config.yaml --which flagged
```

`--which` (combine with commas): `flagged` (waiting for review), `unmapped` (no screen / no geometry),
`screens=NAME,NAME` (every fixation currently on those screens, confident ones too), `random -n 60` (a reproducible sample,
`--seed`). `--limit N` caps the batch. `--recording NAME` (exact name) shows only that recording, e.g. one the pipeline could not map:
`eyemap fix config.yaml --which unmapped --recording "NAME" --limit 300`. Fixations you already fixed by hand are skipped unless `--include-fixed`.

This writes `output/fix.html` and `output/fix_assets/`. Open the file directly in a browser (double-click). It is a static page:
no server, no internet, nothing leaves the laptop.

- **Left:** the video frame (gaze in green), close-up or full frame. **Right:** the Figma screen with the red dot.
- Pick another screen from the thumbnails (search box on top; orange = the pipeline's choice / runner-up).
  Click the screen to place the dot, drag it to fine-tune, zoom with `+` / `-`.
- **Accept** (`A`) saves this screen + this dot position. **None** (`N`) = no screen visible or off-screen.
  **Skip** (`S`) leaves it unchanged. **Undo** (`Z`), arrows = previous / next. Shortcuts are off while you type in the search box.
- Every Accept / None / Skip is saved at once in the browser (local storage), and restored when you reopen the same page.
  If the browser blocks storage for local files, a red banner says so: then use *Export progress JSON* regularly, and the page
  warns before you close it with unexported work. *Export progress JSON* can include the undo history (checkbox); *Import progress JSON* only accepts a file made from the same selection (history is validated like the decisions); the
  whole file is checked first and a bad file changes nothing (the message names the row and the reason). A valid import is
  merged into what you already have.
- A fixation shows its state: *Not reviewed*, *Manually mapped*, *Marked none* or *Skipped*. Changing a saved decision asks first
  and replaces it (never a duplicate). Moving the dot and then leaving the fixation without Accept asks before discarding.
- *Download corrections.csv* writes `recording,fix_id,screen,ref_x,ref_y,start_ms` (only Accept and None; `none` is explicit; `start_ms` is required).
  Coordinates are pixels of the original screenshot, whatever the window size or zoom (the same convention as `ref_x` / `ref_y`
  in `mapped_fixations.csv`).

**Back up your output folder before applying corrections to a real study**, e.g. `robocopy D:\Pulse\output D:\Pulse\output_backup /E`.
Move `corrections.csv` into the `output` folder and run:

```bat
eyemap apply-fix config.yaml --corrections output\corrections.csv
```

The file is validated first (known recording and fixation, **`start_ms` still equal to the fixation's start time** - a stale file from before a re-run is rejected - known screen, coordinates inside the screenshot, no duplicates);
if anything is wrong **nothing** is applied and every problem is listed. Otherwise `mapped_fixations.csv` is backed up
(`mapped_fixations.before_fix.csv`; an earlier backup is never overwritten), replaced in one step (a crash cannot leave a
half-written file; close the CSV in Excel first), marked `mapping_source = manual`, and all heatmaps and metrics are rebuilt.
Applying the same file again changes nothing.

**What protects hand decisions**
- `eyemap remap` never touches them, and `eyemap diagnose` counts them as reviewed.
- `fix_id` is only the position of a fixation in the start-time-sorted list. It is the same for identical input, but shifts
  if the list changes (another gaze filter, an edited export). So a fixation is identified by its **recording, start time and
  gaze position** (tolerance 1 ms / 1 px; the pipeline writes these unrounded, so a rebuild gives identical values).
  `apply-fix` requires the `start_ms` of every correction and checks it against the mapping, so an old file can't land on shifted ids.
  A hand-made file without `start_ms` is refused unless you pass `--allow-legacy` (it then applies by id alone and prints a warning).
- `eyemap run` re-maps everything from scratch. Before it replaces `mapped_fixations.csv` it keeps a copy
  (`mapped_fixations.before_run.csv`) and puts every hand decision (fix and apply-review) back onto the same fixation, then prints:
  how many were restored (and which moved to another id), and which were **unmatched** (nothing like it exists any more),
  **ambiguous** (several look-alike fixations, or two decisions for one fixation) or **rejected** (the id exists but is a different
  fixation), each with its reason. `manual_restore_report.csv` has one row per decision. Nothing doubtful is ever restored.
  `eyemap run config.yaml --discard-manual` starts clean instead (the copy and the list are still made).
- Decisions that were not restored are kept in `manual_unrestored.csv`. After you change something (for example go back to the
  earlier gaze filter) run `eyemap recover config.yaml`: it reports which of them now have exactly the same fixation in the mapping,
  and writes `recovered_corrections.csv` for those (nothing else changes). `eyemap recover config.yaml --apply` applies them
  (same checks, backup and atomic write as `apply-fix`) and removes them from the list.
- If one recording cannot be processed in a re-run (video or export missing, no rows for it), `eyemap run` warns, skips it, finishes the
  others, and keeps that recording's previous mapping and hand decisions untouched. Recording names must be unique, also as file names
  (`Bob "B"` and `Bob 'B'` would write the same files, so the config is refused). Output file names never contain characters Windows forbids.
- The fix page reports fixations it cannot show (video missing, or the time is past the end of the video) and says why per recording.
- Don't run `fix` / `apply-fix` / `recover` while `remap` or `run` is still working on the same folder.

**Browsers.** The page is plain HTML and JavaScript with no libraries. It has been tested in Chrome, opened as a local file.
Other browsers (Edge, Firefox, Safari) have not been tested; if progress saving is blocked there, the banner appears and
the JSON export/import is the way to keep your work.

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
