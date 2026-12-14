"""ComfyUI image telemetry adapted from a0f55df; self-contained package."""
import statistics
import threading
import time
from typing import Any

import torch

try:
    import psutil
except ImportError:
    psutil = None

try:
    import pynvml
except ImportError:
    pynvml = None


BYTES_PER_MIB = 1024 * 1024


def _bytes_to_mib(value: int | float | None):
    if value is None:
        return None
    return round(float(value) / BYTES_PER_MIB, 2)


def _avg(values: list[float]):
    return round(statistics.fmean(values), 2) if values else None


def _peak(values: list[float]):
    return round(max(values), 2) if values else None


class RenderMetricsCollector:
    # Collects CPU, RAM, GPU, VRAM, and timing metrics during image generation.

    def __init__(self, device: str, sample_interval: float = 0.2, device_index=None):
        self.device = device
        self.device_index = device_index
        self.sample_interval = sample_interval
        self.warnings: list[str] = []

        self._process: Any = None
        self._nvml_handle: Any = None
        self._nvml_ready = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._started_at: float | None = None

        self._rss_start: int | None = None
        self._rss_end: int | None = None
        self._rss_samples: list[float] = []
        self._cpu_samples: list[float] = []

        self._cuda_allocated_start: int | None = None
        self._cuda_reserved_start: int | None = None
        self._cuda_allocated_end: int | None = None
        self._cuda_reserved_end: int | None = None
        self._cuda_allocated_peak: int | None = None
        self._cuda_reserved_peak: int | None = None

        self._vram_used_start: int | None = None
        self._vram_total: int | None = None
        self._vram_used_samples: list[float] = []
        self._gpu_util_samples: list[float] = []
        self._gpu_memory_util_samples: list[float] = []
        self._gpu_temperature_samples: list[float] = []
        self._gpu_power_samples: list[float] = []

    def start(self):
        self._started_at = time.perf_counter()
        self._init_process_metrics()
        self._init_cuda_metrics()
        self._init_nvml_metrics()
        self._sample_once()

        if psutil is not None or self._nvml_ready:
            self._thread = threading.Thread(target=self._sample_loop, daemon=True)
            self._thread.start()

    def finish(
        self,
        *,
        generation_seconds: float | None,
        pixels: int | None,
        queue_seconds: float | None = None,
    ):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.sample_interval * 4))

        self._sample_once()
        self._finish_process_metrics()
        self._finish_cuda_metrics()
        self._shutdown_nvml()

        processing_seconds = None
        if self._started_at is not None:
            processing_seconds = round(time.perf_counter() - self._started_at, 4)

        pixels_per_second = None
        if generation_seconds and generation_seconds > 0 and pixels:
            pixels_per_second = round(float(pixels) / float(generation_seconds), 2)

        vram_peak = _peak(self._vram_used_samples)
        vram_total = _bytes_to_mib(self._vram_total)
        vram_peak_percent = None
        if vram_peak is not None and vram_total:
            vram_peak_percent = round((vram_peak / vram_total) * 100, 2)

        rss_delta = None
        rss_start = self._rss_start
        rss_end = self._rss_end
        if rss_start is not None and rss_end is not None:
            rss_delta = round((rss_end - rss_start) / BYTES_PER_MIB, 2)

        return {
            "timing": {
                "queue_seconds": round(queue_seconds, 4) if queue_seconds is not None else None,
                "processing_seconds": processing_seconds,
                "generation_seconds": round(generation_seconds, 4)
                if generation_seconds is not None
                else None,
                "pixels_per_second": pixels_per_second,
            },
            "memory": {
                "process_rss_start_mb": _bytes_to_mib(self._rss_start),
                "process_rss_end_mb": _bytes_to_mib(self._rss_end),
                "process_rss_peak_mb": _peak(self._rss_samples),
                "process_rss_delta_mb": rss_delta,
                "cuda_allocated_start_mb": _bytes_to_mib(self._cuda_allocated_start),
                "cuda_allocated_end_mb": _bytes_to_mib(self._cuda_allocated_end),
                "cuda_allocated_peak_mb": _bytes_to_mib(self._cuda_allocated_peak),
                "cuda_reserved_start_mb": _bytes_to_mib(self._cuda_reserved_start),
                "cuda_reserved_end_mb": _bytes_to_mib(self._cuda_reserved_end),
                "cuda_reserved_peak_mb": _bytes_to_mib(self._cuda_reserved_peak),
                "vram_used_start_mb": _bytes_to_mib(self._vram_used_start),
                "vram_used_end_mb": _peak(self._vram_used_samples[-1:]),
                "vram_used_peak_mb": vram_peak,
                "vram_total_mb": vram_total,
                "vram_peak_percent": vram_peak_percent,
            },
            "utilization": {
                "cpu_avg_percent": _avg(self._cpu_samples),
                "cpu_peak_percent": _peak(self._cpu_samples),
                "gpu_avg_percent": _avg(self._gpu_util_samples),
                "gpu_peak_percent": _peak(self._gpu_util_samples),
                "gpu_memory_avg_percent": _avg(self._gpu_memory_util_samples),
                "gpu_memory_peak_percent": _peak(self._gpu_memory_util_samples),
            },
            "temperature": {
                "gpu_peak_c": _peak(self._gpu_temperature_samples),
            },
            "power": {
                "gpu_avg_w": _avg(self._gpu_power_samples),
            },
            "warnings": self.warnings,
        }

    def _add_warning(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)

    def _init_process_metrics(self) -> None:
        if psutil is None:
            self._add_warning("psutil is not installed; CPU and RAM telemetry unavailable.")
            return

        try:
            self._process = psutil.Process()
            self._rss_start = self._process.memory_info().rss
            self._process.cpu_percent(interval=None)
        except Exception as exc:
            self._process = None
            self._add_warning(f"CPU and RAM telemetry unavailable: {exc}")

    def _init_cuda_metrics(self) -> None:
        if self.device != "cuda" or not torch.cuda.is_available():
            return

        try:
            # Explicit device indices do not trigger lazy CUDA initialization
            # in reset_peak_memory_stats on PyTorch 2.12.
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(*(() if self.device_index is None else (self.device_index,)))
            self._cuda_allocated_start = torch.cuda.memory_allocated(*(() if self.device_index is None else (self.device_index,)))
            self._cuda_reserved_start = torch.cuda.memory_reserved(*(() if self.device_index is None else (self.device_index,)))
        except Exception as exc:
            self._add_warning(f"PyTorch CUDA memory telemetry unavailable: {exc}")

    def _init_nvml_metrics(self) -> None:
        if self.device != "cuda":
            return

        if pynvml is None:
            self._add_warning("nvidia-ml-py is not installed; GPU telemetry unavailable.")
            return

        try:
            pynvml.nvmlInit()
            device_index = self.device_index if self.device_index is not None else (torch.cuda.current_device() if torch.cuda.is_available() else 0)
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            memory_info = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
            self._vram_used_start = int(memory_info.used)
            self._vram_total = int(memory_info.total)
            self._nvml_ready = True
        except Exception as exc:
            self._nvml_ready = False
            self._add_warning(f"NVML GPU telemetry unavailable: {exc}")
            self._shutdown_nvml()

    def _sample_loop(self) -> None:
        while not self._stop_event.wait(self.sample_interval):
            self._sample_once()

    def _sample_once(self) -> None:
        if self._process is not None and psutil is not None:
            try:
                self._cpu_samples.append(float(self._process.cpu_percent(interval=None)))
                self._rss_samples.append(self._process.memory_info().rss / BYTES_PER_MIB)
            except Exception as exc:
                self._add_warning(f"CPU and RAM sample failed: {exc}")
                self._process = None

        if self._nvml_ready and self._nvml_handle is not None and pynvml is not None:
            try:
                utilization = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                memory_info = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                self._gpu_util_samples.append(float(utilization.gpu))
                self._gpu_memory_util_samples.append(float(utilization.memory))
                self._vram_used_samples.append(int(memory_info.used) / BYTES_PER_MIB)
            except Exception as exc:
                self._add_warning(f"GPU utilization sample failed: {exc}")

            try:
                temperature = pynvml.nvmlDeviceGetTemperature(
                    self._nvml_handle,
                    pynvml.NVML_TEMPERATURE_GPU,
                )
                self._gpu_temperature_samples.append(float(temperature))
            except Exception as exc:
                self._add_warning(f"GPU temperature unavailable: {exc}")

            try:
                power_mw = pynvml.nvmlDeviceGetPowerUsage(self._nvml_handle)
                self._gpu_power_samples.append(float(power_mw) / 1000)
            except Exception as exc:
                self._add_warning(f"GPU power unavailable: {exc}")

    def _finish_process_metrics(self) -> None:
        if self._process is None:
            return

        try:
            rss_end = self._process.memory_info().rss
            self._rss_end = rss_end
            self._rss_samples.append(rss_end / BYTES_PER_MIB)
        except Exception as exc:
            self._add_warning(f"Final RAM sample failed: {exc}")

    def _finish_cuda_metrics(self) -> None:
        if self.device != "cuda" or not torch.cuda.is_available():
            return

        try:
            torch.cuda.synchronize(*(() if self.device_index is None else (self.device_index,)))
            self._cuda_allocated_end = torch.cuda.memory_allocated(*(() if self.device_index is None else (self.device_index,)))
            self._cuda_reserved_end = torch.cuda.memory_reserved(*(() if self.device_index is None else (self.device_index,)))
            self._cuda_allocated_peak = torch.cuda.max_memory_allocated(*(() if self.device_index is None else (self.device_index,)))
            self._cuda_reserved_peak = torch.cuda.max_memory_reserved(*(() if self.device_index is None else (self.device_index,)))
        except Exception as exc:
            self._add_warning(f"Final PyTorch CUDA memory sample failed: {exc}")

    def _shutdown_nvml(self) -> None:
        if pynvml is None:
            return

        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

"""Compatibility adapter for pinned ComfyUI execution lifecycle; no core edits."""
import functools
import hashlib
import importlib.util
import json
import logging
from contextvars import ContextVar
from pathlib import Path

from aiohttp import web

_sampling = ContextVar("ti_sampling", default=None)
_generation = ContextVar("ti_generation", default=None)
_model_dtypes = {}
_active_device = ContextVar("ti_active_device", default=None)


def _synchronize_timer():
    device = _active_device.get()
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)



def timed_generation(stage, function=None):
    if function is None:
        return lambda fn: timed_generation(stage, fn)
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        timings = _generation.get()
        if timings is None:
            return function(*args, **kwargs)
        _synchronize_timer()
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            _synchronize_timer()
            elapsed = time.perf_counter() - start
            timings[stage] = timings.get(stage, 0.0) + elapsed
            if stage == "sampling" and _sampling.get() is not None:
                _sampling.get().append(elapsed)
    return wrapped


def generation_seconds(stages, sampling):
    # Cached sampling is not a newly generated image; preserve null timing.
    keys = ("text_encoding", "sampling", "vae_decode", "image_conversion")
    return sum(stages.get(key, 0) for key in keys) if sampling and stages is not None else (sum(sampling) if sampling else None)


VALIDATED_PROFILES = {
    "f00bfd610cb001381603669e2cc01160ae37aaf3": (
        "163a73b09122c62ad3e51ba4269599bc43b71d17de0eca859d171a118a0744a8",
        "2850b400e0c07ddb73429f35e5da3de01952e7ee58f4c050124ea948cbda53ae",
    ),
    "7fd919f0caff66a52289ea5b19cb6eaca0da04ef": (
        "dcac4074826ac9121624ad113f6027684650579da626e24a4011617aae5f3fc0",
        "a768a33b296c08055925f176e60e004a6f33fa95ecee3df6dd5583dccbc87a88",
    ),
    "b53f77a74e21091cbdebfdf7b85fc80326932646": (
        "bf61eed32e9db0fe87ab8c108ea21adeb948e0596242c9cc55334de4a6e451a1",
        "f2c264ca9d394612f828e3ffe167c856a278a10e1711b269f0ba65dccb66393f",
    ),
}


def compatibility_profile(executor, samplers):
    fingerprints = tuple(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                         for module in (executor, samplers))
    return next((commit for commit, expected in VALIDATED_PROFILES.items()
                 if fingerprints == expected), None)


def install():
    import execution
    import comfy.samplers
    import comfy.model_management
    from .nodes import resolve_sd15
    import folder_paths
    from server import PromptServer
    if getattr(install, "_installed", False):
        return
    install._installed = True
    root = Path(folder_paths.get_output_directory()) / "ti_metrics"
    root.mkdir(exist_ok=True, parents=True)
    profile = compatibility_profile(execution, comfy.samplers)
    errors = []
    if profile is None:
        errors.append("ComfyUI executor/sampler combination differs from the validated telemetry profiles.")

    @PromptServer.instance.routes.get("/ti/status")
    async def status(request):
        return web.json_response({"errors": errors, "telemetry_profile": profile,
            "sd15_available": (resolve_sd15() / "model_index.json").is_file(),
            "contouring": {"available": importlib.util.find_spec("controlnet_aux") is not None,
                           "errors": [] if importlib.util.find_spec("controlnet_aux") else ["Install controlnet-aux in ComfyUI"]}})

    @PromptServer.instance.routes.get("/ti/metrics/{prompt_id}")
    async def metrics(request):
        pid = request.match_info["prompt_id"]
        if not all(c.isalnum() or c == "-" for c in pid):
            raise web.HTTPBadRequest()
        path = root / f"{pid}.json"
        if not path.exists():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    if not callable(getattr(execution.PromptExecutor, "execute_async", None)):
        errors.append("ComfyUI executor interface unavailable.")
    import nodes as comfy_nodes
    for cls, method in ((comfy_nodes.CLIPTextEncode, "encode"), (comfy_nodes.VAEDecode, "decode")):
        if not callable(getattr(cls, method, None)):
            errors.append(f"ComfyUI {cls.__name__}.{method} interface unavailable.")
    if errors or getattr(execution.PromptExecutor.execute_async, "_ti_wrapped", False):
        return
    original = execution.PromptExecutor.execute_async
    import nodes as comfy_nodes
    for cls, method, stage in (
        (comfy_nodes.CLIPTextEncode, "encode", "text_encoding"),
        (comfy_nodes.VAEDecode, "decode", "vae_decode"),
    ):
        setattr(cls, method, timed_generation(stage, getattr(cls, method)))

    @functools.wraps(original)
    async def measured(self, prompt, prompt_id, extra_data=None, execute_outputs=None):
        extra_data = extra_data or {}
        if not extra_data.get("ti_job_id") or extra_data.get("ti_kind") != "image":
            return await original(self, prompt, prompt_id, extra_data, execute_outputs or [])
        active_device = comfy.model_management.get_torch_device()
        device = active_device.type
        collector = RenderMetricsCollector(device, device_index=active_device.index)
        try:
            collector.start()
        except Exception:
            logging.exception("TI telemetry initialization failed; continuing image generation")
            try:
                collector.finish(generation_seconds=None, pixels=None)
            except Exception:
                pass
            return await original(self, prompt, prompt_id, extra_data, execute_outputs or [])
        sampling = []
        token = _sampling.set(sampling)
        image_models = [node["inputs"]["model_path"] for node in prompt.values()
                        if node["class_type"] == "TIModelLoader"]
        stages = {} if image_models else None
        generation_token = _generation.set(stages)
        device_token = _active_device.set(active_device)
        started = time.perf_counter()
        try:
            return await original(self, prompt, prompt_id, extra_data, execute_outputs or [])
        finally:
            workflow_seconds = time.perf_counter() - started
            try:
                result = collector.finish(generation_seconds=generation_seconds(stages, sampling), pixels=None)
                result["runtime"] = {"engine": "ComfyUI", "device": device,
                    "process_scope": "ComfyUI", "gpu_scope": "whole device (includes other applications)"}
                result["timing"]["workflow_seconds"] = workflow_seconds
                result["timing"]["inference_seconds"] = sum(sampling) if sampling else None
                if image_models:
                    result["runtime"]["dtype"] = _model_dtypes.get(image_models[0])
                    result["timing"]["generation_stages_seconds"] = stages
                    result["timing"]["generation_scope"] = "text_encoding+sampling+vae_decode+image_conversion (executed stages)"
                if not sampling:
                    result["warnings"].append("No sampler ran (cached or failed before sampling); inference timing unavailable.")
                cached = next((data.get("nodes", []) for name, data in self.status_messages if name == "execution_cached"), [])
                result["cached_nodes"] = cached
                samplers = {key for key, node in prompt.items() if node["class_type"] in ("TIPNDMSampler", "KSamplerAdvanced", "KSampler")}
                result["cached"] = bool(samplers) and samplers.issubset(cached) and not sampling
                result["cache_status"] = "inference_cached" if result["cached"] else "partial" if cached else "none"
                path = root / f"{prompt_id}.json"
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(result), encoding="utf-8")
                temp.replace(path)
            except Exception:
                logging.exception("TI telemetry persistence failed")
            finally:
                _sampling.reset(token)
                _generation.reset(generation_token)
                _active_device.reset(device_token)
    measured._ti_wrapped = True
    execution.PromptExecutor.execute_async = measured
