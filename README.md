# TI GUI – ComfyUI Custom Nodes

This package adds Texas Instruments (TI) image-generation, image-adjustment, sampling, video-frame filtering, and generation-telemetry functionality to ComfyUI. The nodes are registered under the **TI GUI** and **TI GUI/Video** categories.

## Contents

| File | Purpose |
|---|---|
| `__init__.py` | Registers the image and video node classes. When ComfyUI's server is available, it also attempts to install the telemetry integration. |
| `nodes.py` | Defines the SD 1.5 model loader, image adjustments, contouring, and PNDM sampler nodes. |
| `cleanup.py` | Registers the idle-only `POST /ti/cleanup` endpoint used by TI_GUI batches. |
| `dynamic_black.py` | Uses BiRefNet to clean up the background before dithering. |
| `telemetry.py` | Collects generation timing and system-resource metrics, integrates with ComfyUI image execution, and exposes telemetry HTTP endpoints. |
| `video_filter.py` | Defines NudeNet-based frame detection and filtering nodes, including a replacement-frame generator. |

## Features

### Image-generation nodes (`TI GUI`)

- **`TIModelLoader`** – Loads an SD 1.5 Diffusers model directory and returns the ComfyUI `MODEL`, `CLIP`, and `VAE` objects. It can optionally apply the **Dynamic Black** LoRA.
- **`TIAdjustments`** – Converts generated image tensors to PIL images and applies sharpening, contrast, color, and brightness adjustments. It also supports optional degamma, HED-based contouring, Dynamic Black cleanup, and Pillow dithering.
- **`TIPNDMSampler`** – Samples a latent using a PNDM scheduler. Its inputs include the model, positive and negative conditioning, latent, seed, step count, and guidance value.

### Video-filtering nodes (`TI GUI/Video`)

- **`TINudenetModelLoader`** – Loads a NudeNet ONNX model from ComfyUI's configured `Nudenet` model paths.
- **`TIFilteredLabels`** – Creates the list of detection labels to exclude from filtering. Its boolean inputs default to the labels configured in `DEFAULT_BLOCKED` in `video_filter.py`.
- **`TINudenetDetect`** – Evaluates an image batch (for example, video frames) and returns one boolean decision per frame.
- **`TISelectImageByBoolean`** – Selects replacement images for frames whose corresponding boolean decision is true; other frames remain unchanged.
- **`TIBlockedFrame`** – Creates a replacement image containing the text `CONTENT FILTERED` at the requested dimensions.

The video nodes operate on image batches. A video workflow must connect its frame-extraction and video-assembly nodes around these nodes as appropriate.

### Telemetry

For image jobs submitted with the TI image-job metadata (`ti_job_id` and `ti_kind: "image"`), the telemetry integration records available timing and resource information. The metrics can include:

- Queue, workflow, processing, and inference/generation-stage timing
- Process RAM and CUDA allocated/reserved memory
- GPU VRAM usage, utilization, temperature, and power when supported
- CPU utilization
- Cache status and collection warnings

Telemetry JSON files are written to:

```text
<ComfyUI output directory>/ti_metrics/<prompt_id>.json
```

The integration adds these endpoints to the ComfyUI server:

- `GET /ti/status` – Reports telemetry compatibility/errors, SD 1.5 availability, and contouring availability.
- `GET /ti/metrics/{prompt_id}` – Returns the metrics JSON for a completed prompt. The prompt ID may contain only letters, numbers, and hyphens.

Telemetry is best-effort: unavailable optional monitoring libraries or unsupported hardware metrics are reported as warnings where possible. A ComfyUI executor/sampler combination that does not match one of the validated profiles is reported by `/ti/status`; the telemetry wrapper will not be installed when its required ComfyUI interfaces are unavailable or the compatibility profile is unrecognized.

## Installation

1. Locate your ComfyUI installation's `custom_nodes` directory.
2. Place the contents of this repository in a `ti_gui` folder inside that directory. Move any older TI package outside `custom_nodes` before restarting. The resulting layout should look like this:

   ```text
   ComfyUI/
   └── custom_nodes/
       └── ti_gui/
           ├── __init__.py
         ├── cleanup.py
         ├── dynamic_black.py
           ├── nodes.py
           ├── telemetry.py
           └── video_filter.py
   ```

3. Install any dependencies required by the features you plan to use in the **same Python environment used by ComfyUI**.
4. Restart ComfyUI and check its startup log for import or node-registration errors.
5. In the node search menu, look for the nodes under **TI GUI** and **TI GUI/Video**.

## Dependencies and model files

ComfyUI and its PyTorch environment are required. The package also uses the following libraries or integrations:

| Dependency | Used for | Required when |
|---|---|---|
| `torch` | Tensor operations, sampling, and image batches | Using the package |
| `numpy` | Image/tensor conversion and detection preprocessing | Using the package |
| `Pillow` | Image adjustments and replacement-frame creation | Using the package |
| `diffusers` | PNDM scheduler | Using `TIPNDMSampler` |
| `psutil` | Process RAM and CPU metrics | Optional telemetry metrics |
| `pynvml` | NVIDIA GPU utilization, VRAM, temperature, and power metrics | Optional NVIDIA telemetry metrics |
| `controlnet-aux` | HED contour detection | Only when contouring is enabled |
| `onnxruntime` | Running BiRefNet and NudeNet ONNX models | Dynamic Black or NudeNet video filtering |
| OpenCV (`cv2`) | Video-frame preprocessing and non-maximum suppression in the video filter | Dynamic Black or NudeNet video filtering |

The source files do not include the model weights. Configure or obtain the required model files separately:

### Stable Diffusion 1.5

`TIModelLoader` expects an existing **Diffusers-format SD 1.5 directory** containing `model_index.json`.

- By default, it looks for the `sd15` directory among ComfyUI's configured Diffusers model paths.
- Set the `TI_SD15_MODEL` environment variable to override the model location. A relative value is resolved against ComfyUI's Diffusers model paths; an absolute path is used directly.
- The selected directory must contain `model_index.json`.

### Dynamic Black (optional)

Set both environment variables before launching ComfyUI Desktop. Use the full file paths from the Dynamic Black Hybrid handoff archive.

- `TI_DYNAMIC_BLACK_LORA` points to `pytorch_lora_weights.safetensors`.
- `TI_DYNAMIC_BLACK_SEGMENTER` points to `birefnet.onnx`.

Install `onnxruntime` and `opencv-python-headless` in ComfyUI's Python environment. TIModelLoader applies the LoRA at strength 0.85, and TIAdjustments runs BiRefNet cleanup before dithering.

### HED annotator weights (optional)

Contouring uses `controlnet_aux.HEDdetector` and requests the annotator weights from `lllyasviel/Annotators`. The weights must be accessible in the ComfyUI environment. If the dependency or weights cannot be loaded, contouring raises an error with an installation/accessibility message.

### NudeNet ONNX model (optional)

Place the NudeNet ONNX model (by default, `nudenet.onnx`) in a configured ComfyUI model directory named `Nudenet`, typically:

```text
ComfyUI/models/Nudenet/nudenet.onnx
```

The loader registers the `Nudenet` model path and accepts `.onnx` files. It uses ONNX Runtime's CPU execution provider. The model must have the expected single NCHW float32 image input and output format supported by this implementation.

## Usage notes

- **Image adjustments:** Connect an image batch to `TIAdjustments`. The adjustment values default to sharpness `1.0`, contrast `1.15`, color `1.05`, and brightness `1.0`. Enable `degamma` or `contouring` only when needed.
- **PNDM sampling:** Connect the model, conditioning, and latent inputs to `TIPNDMSampler`. The default settings are seed `1234`, `50` steps, and guidance `7.5`.
- **Video filtering:** Load the ONNX model, configure the label filter, and pass frame batches to `TINudenetDetect`. Use its boolean output to control `TISelectImageByBoolean`, with `TIBlockedFrame` (or another replacement image) connected as the true/replacement input.
- **Telemetry:** The integration is activated during package import when ComfyUI's `PromptServer` instance is available. The telemetry wrapper specifically measures image jobs that include the expected TI metadata; ordinary jobs are passed through without TI metrics collection.

## Troubleshooting

- **Nodes do not appear:** Confirm the folder is named `ti_gui`, is directly inside `ComfyUI/custom_nodes`, and contains all six Python files. Restart ComfyUI and inspect the startup log.
- **SD 1.5 model error:** Confirm the configured directory exists and contains `model_index.json`. Check `TI_SD15_MODEL` and the Diffusers model paths.
- **Dynamic Black LoRA error:** Confirm the safetensors file exists and is compatible with the loaded SD 1.5 model. Check `TI_DYNAMIC_BLACK_LORA` if using a custom path.
- **Contouring unavailable:** Install `controlnet-aux` in ComfyUI's Python environment and ensure the HED annotator weights can be accessed.
- **NudeNet model missing:** Put the ONNX file in a configured `Nudenet` model directory, then restart ComfyUI.
- **ONNX Runtime import error:** Install `onnxruntime` in the Python environment used by ComfyUI.
- **Missing telemetry values:** Some metrics depend on the operating system, GPU, drivers, and optional monitoring packages. Check the `warnings` field in the metrics JSON and the response from `/ti/status`.

## Notes and limitations

- This package provides ComfyUI custom nodes and a telemetry adapter; it does not include a complete ComfyUI installation, workflow JSON files, model checkpoints, LoRA weights, or ONNX weights.
- GPU metrics depend on NVIDIA NVML availability. CUDA memory metrics are only available when the active device is CUDA.
- The video filter processes image batches; it does not itself decode or encode video files.
- The README describes behavior implemented by the included source files. Workflow-specific connections and deployment settings may need to be configured in ComfyUI.
