# ComfyUI-Nudenet_Addon

Adds two nodes on top of [ComfyUI-Nudenet](https://github.com/phuvinh010701/ComfyUI-Nudenet) for gating
generation output instead of (or alongside) in-place censoring:

- **Nudenet Detect** — runs the same detection as `ApplyNudenet`, but only outputs a `BOOLEAN`
  (`True` if anything not in your whitelist was flagged anywhere in the image/video batch). Doesn't
  modify any pixels.
- **Select Image By Boolean** — picks between two `IMAGE` inputs based on a `BOOLEAN`. Use it to swap
  in a static "Censored" placeholder image when `Nudenet Detect` returns `True`.

## Requirements

- **[ComfyUI-Nudenet](https://github.com/phuvinh010701/ComfyUI-Nudenet) must already be installed.**
  This addon reuses its `NudenetModelLoader` / `FilteredLabel` nodes as inputs — it doesn't import its
  code, but it needs those node types to exist in your graph.
- The NudeNet ONNX model must be placed in your **models** directory under `Nudenet/`. Note: on
  ComfyUI Desktop installs, this may be a **shared** models folder (e.g. `Comfy-Shared\models\Nudenet\`)
  rather than the folder inside the install path — check your Desktop settings for the actual models
  root if the model doesn't show up after installing.
  - Model download: https://d2xl8ijk56kv4u.cloudfront.net/models/nudenet.onnx

## Install

```bash
cd ComfyUI/custom_nodes
git clone <this-repo-url> ComfyUI-Nudenet_Addon
```

Restart ComfyUI. Two new nodes will appear under the **Nudenet** category: **Nudenet Detect** and
**Select Image By Boolean**.

## Example wiring — replace flagged output with a "Censored" placeholder

```
NudenetModelLoader ──┐
FilteredLabel ─────────┼──> Nudenet Detect ──(BOOLEAN)──> condition
VAE Decode (video) ───┘

Load Image ("Censored" placeholder) ──> image_if_true ─┐
VAE Decode (video) ──────────────────────> image_if_false ─┼──> Select Image By Boolean ──> Create Video ──> Save Video
```

If `Nudenet Detect` finds anything flagged anywhere in the batch, `Select Image By Boolean` swaps in
the placeholder image and that gets encoded/saved instead of the real output.

## Tuning

- `min_score` (0.0–1.0, default 0.2): detection confidence threshold. Lower = more sensitive, more
  false positives. Higher = stricter, may miss borderline content.
- Use `FilteredLabel` (from the base ComfyUI-Nudenet package) to whitelist categories that shouldn't
  count as a detection — e.g. face, feet, belly — so only genuinely explicit categories trigger the gate.

### Known false positives to test against

Motion blur, warm/tan color tones, and smooth curved textures can occasionally trigger false
positives even on non-human content (running animals, fruit close-ups, sand dunes, etc). If you're
seeing unexpected flags, try raising `min_score` first, then narrow down which label is firing using
`ApplyNudenet` (which shows/censors the specific region) on the same clip.

## Update

```bash
cd ComfyUI/custom_nodes/ComfyUI-Nudenet_Addon
git pull
```
