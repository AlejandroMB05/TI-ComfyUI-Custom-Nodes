"""TI image nodes; install this package in ComfyUI/custom_nodes."""
import os
from functools import lru_cache
from itertools import product
from .telemetry import timed_generation, _model_dtypes
from pathlib import Path


def resolve_sd15(value="sd15"):
    """Resolve the model override or a ComfyUI Diffusers folder alias."""
    import folder_paths
    path = Path(os.environ.get("TI_SD15_MODEL", value))
    if not path.is_absolute():
        for base in folder_paths.get_folder_paths("diffusers"):
            candidate = Path(base) / path
            if (candidate / "model_index.json").is_file():
                return candidate
    return path

from PIL import ImageEnhance, ImageFilter


@timed_generation("adjustments")
def adjust(image, sharpness=1, contrast=1.15, color=1.05, brightness=1, degamma=False):
    image = image.convert("RGB")
    if degamma:
        image = image.point([int((v / 255) ** 2.2 * 255) for v in range(256)] * 3)
    image = image.filter(ImageFilter.SHARPEN)
    for enhancer, value in ((ImageEnhance.Contrast, contrast), (ImageEnhance.Color, color),
                            (ImageEnhance.Sharpness, sharpness), (ImageEnhance.Brightness, brightness)):
        image = enhancer(image).enhance(float(value))
    if degamma:
        image = image.point([int((v / 255) ** (1 / 2.2) * 255) for v in range(256)] * 3)
    return image

def pndm_scheduler(steps):
    from diffusers import PNDMScheduler
    scheduler = PNDMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
        num_train_timesteps=1000, skip_prk_steps=True, set_alpha_to_one=False, steps_offset=1)
    scheduler.set_timesteps(steps)
    return scheduler


def sample_pndm(denoiser, x, sigmas, extra_args=None, callback=None, disable=None, *, scheduler):
    extra_args = extra_args or {}
    # KSAMPLER scales fresh noise by sqrt(1+sigma^2) at maximum denoise.
    sample = x / (1 + sigmas[0] ** 2).sqrt()
    for i, timestep in enumerate(scheduler.timesteps):
        alpha = scheduler.alphas_cumprod[timestep].to(x)
        sigma = ((1-alpha)/alpha).sqrt()
        denoised = denoiser(sample / alpha.sqrt(), sigma.expand(x.shape[0]), **extra_args)
        epsilon = (sample - alpha.sqrt() * denoised) / (1-alpha).sqrt()
        sample = scheduler.step(epsilon, timestep, sample).prev_sample
        if callback:
            callback({"x": sample, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})
    return sample

from functools import partial


import numpy as np
import torch
from PIL import Image





@lru_cache(maxsize=1)
def hed_detector():
    try:
        from controlnet_aux import HEDdetector
        return HEDdetector.from_pretrained("lllyasviel/Annotators")
    except Exception as exc:
        raise RuntimeError("HED contouring unavailable; install controlnet-aux and make annotator weights accessible in ComfyUI") from exc


@timed_generation("contouring")
def contour(image):
    # HED uses its own inference resolution; keep the requested output size.
    return hed_detector()(image).resize(image.size, Image.Resampling.LANCZOS)


def _comfy_lora_keys(weights):
    """Map legacy Diffusers UNet tensor names to ComfyUI's UNet aliases."""
    converted = {}
    expected_layers = set()
    for name, tensor in weights.items():
        if name.startswith("unet.") and name.endswith((".lora.down.weight", ".lora.up.weight", ".alpha")):
            module, separator, suffix = name[5:].rpartition(".lora.")
            if separator:
                expected_layers.add(module)
                name = "lora_unet_" + module.replace(".", "_") + ".lora_" + suffix
            else:
                module = name[5:-len(".alpha")]
                name = "lora_unet_" + module.replace(".", "_") + ".alpha"
        converted[name] = tensor
    return converted, len(expected_layers)


class TIModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_path": ("STRING", {"default": "sd15"})},
                "optional": {"feature": (["None", "Dynamic Black"], {"default": "None"})}}
    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    FUNCTION = "load"
    CATEGORY = "TI GUI"

    def load(self, model_path, feature="None"):
        path = resolve_sd15(model_path)
        if not (path / "model_index.json").is_file():
            raise ValueError("Set TI_SD15_MODEL to the existing SD 1.5 Diffusers directory")
        import comfy.diffusers_load
        import folder_paths
        model, clip, vae = comfy.diffusers_load.load_diffusers(str(path), output_vae=True, output_clip=True,
            embedding_directory=folder_paths.get_folder_paths("embeddings"))
        _model_dtypes[model_path] = str(model.model.get_dtype())
        if feature not in ("None", "Dynamic Black"):
            raise ValueError(f"Unsupported image feature: {feature}")
        if feature == "Dynamic Black":
            import comfy.sd
            import comfy.utils
            default = Path(__file__).resolve().parents[2] / "loras/dynamic_black/pytorch_lora_weights.safetensors"
            weights = Path(os.environ.get("TI_DYNAMIC_BLACK_LORA", str(default)))
            if not weights.is_file():
                raise ValueError("Dynamic Black weights missing; set TI_DYNAMIC_BLACK_LORA in ComfyUI to the LoRA safetensors file")
            try:
                lora = comfy.utils.load_torch_file(str(weights), safe_load=True)
                lora, expected_layers = _comfy_lora_keys(lora)
                patched_model, patched_clip = comfy.sd.load_lora_for_models(model, clip, lora, 0.85, 0.85)
                if not patched_model.patches and not patched_clip.patcher.patches:
                    raise ValueError("No compatible model/CLIP patches found")
                if expected_layers and len(patched_model.patches) != expected_layers:
                    raise ValueError(f"Loaded {len(patched_model.patches)} of {expected_layers} expected UNet LoRA layers")
                model, clip = patched_model, patched_clip
            except Exception as exc:
                raise RuntimeError(f"Dynamic Black LoRA could not be applied: {exc}") from exc
        return model, clip, vae


class TIAdjustments:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",),
            **{k: ("FLOAT", {"default": v, "min": 0, "max": 10}) for k,v in
               dict(sharpness=1, contrast=1.15, color=1.05, brightness=1).items()},
            "degamma": ("BOOLEAN", {"default": False}), "contouring": ("BOOLEAN", {"default": False})},
            "optional": {"dithering": (["Off", "Black and white", "Color"], {"default": "Off"}),
                         "dynamic_black": ("BOOLEAN", {"default": False})}}
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "process"
    CATEGORY = "TI GUI"

    @staticmethod
    @timed_generation("image_conversion")
    def to_pil(tensor):
        return Image.fromarray(np.clip(tensor.cpu().numpy() * 255, 0, 255).astype(np.uint8))

    def process(self, images, contouring=False, dithering="Off", dynamic_black=False, **settings):
        if dynamic_black:
            default = Path(__file__).resolve().parents[2] / "loras/dynamic_black/birefnet.onnx"
            weights = Path(os.environ.get("TI_DYNAMIC_BLACK_SEGMENTER", str(default)))
            if not weights.is_file():
                raise ValueError("Dynamic Black segmentation weights missing; set TI_DYNAMIC_BLACK_SEGMENTER in ComfyUI")
            from .dynamic_black import finish
        palette = None
        if dithering == "Color":
            palette = Image.new("P", (1, 1))
            palette.putpalette([channel for rgb in product(range(0, 256, 51), repeat=3) for channel in rgb])
        result = []
        for tensor in images:
            image = self.to_pil(tensor)
            image = adjust(image, **settings)
            if contouring:
                image = contour(image)
            if dynamic_black:
                image = finish(image, weights)
            if dithering == "Black and white":
                image = image.convert("L").convert("1", dither=Image.Dither.FLOYDSTEINBERG).convert("RGB")
            elif palette is not None:
                size = image.size
                half_size = tuple((dimension + 1) // 2 for dimension in size)
                image = image.resize(half_size, Image.Resampling.LANCZOS)
                image = image.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)
                image = image.resize(size, Image.Resampling.NEAREST).convert("RGB")
            result.append(torch.from_numpy(np.asarray(image).copy()).float() / 255)
        return (torch.stack(result),)




class TIPNDMSampler:
    """PNDM in VP coordinates, adapted to ComfyUI's denoised/sigma interface."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",), "latent": ("LATENT",),
            "seed": ("INT", {"default": 1234, "min": 0, "max": 2**63-1}),
            "steps": ("INT", {"default": 50, "min": 2, "max": 200}),
            "guidance": ("FLOAT", {"default": 7.5, "min": 0, "max": 30})}}
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "TI GUI"

    @timed_generation("sampling")
    def sample(self, model, positive, negative, latent, seed, steps, guidance):
        import comfy.sample
        import comfy.samplers
        import comfy.utils
        scheduler = pndm_scheduler(steps)
        alphas = scheduler.alphas_cumprod[scheduler.timesteps]
        sigmas = torch.cat([((1-alphas)/alphas).sqrt(), torch.zeros(1)])
        # Cross-engine seeds need not be pixel-identical.
        noise = comfy.sample.prepare_noise(latent["samples"], seed)


        progress = comfy.utils.ProgressBar(len(scheduler.timesteps))
        sampler = comfy.samplers.KSAMPLER(partial(sample_pndm, scheduler=scheduler))
        # PNDM always starts from unit Gaussian VP noise, even when its first
        # scheduled timestep is below the model's maximum training timestep.
        sampler.max_denoise = lambda model_wrap, schedule: True
        samples = comfy.sample.sample_custom(model, noise, guidance, sampler,
            sigmas, positive, negative, latent["samples"], seed=seed,
            callback=lambda i, denoised, x, total: progress.update_absolute(i+1, total))
        return ({**latent, "samples": samples},)


NODE_CLASS_MAPPINGS = {"TIModelLoader": TIModelLoader, "TIAdjustments": TIAdjustments, "TIPNDMSampler": TIPNDMSampler}
