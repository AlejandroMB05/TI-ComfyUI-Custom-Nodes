"""Acknowledged, idle-only cleanup, independent of optional telemetry hooks."""
import asyncio
import functools
import gc
import threading
import weakref


def install():
    from aiohttp import web
    import execution
    import comfy.model_management as memory
    from server import PromptServer

    if getattr(execution.PromptExecutor, "_ti_cleanup_installed", False):
        return
    executors = weakref.WeakSet()
    gate = threading.RLock()
    original_init = execution.PromptExecutor.__init__
    original_execute = execution.PromptExecutor.execute

    @functools.wraps(original_init)
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        executors.add(self)

    @functools.wraps(original_execute)
    def execute(self, *args, **kwargs):
        with gate:
            return original_execute(self, *args, **kwargs)

    def cleanup():
        # Do not wait on a running generation and accidentally clean up a new one.
        if not gate.acquire(blocking=False):
            raise RuntimeError("ComfyUI is executing a workflow")
        try:
            queue = PromptServer.instance.prompt_queue
            # Block external queue admission until this operation has completed.
            with queue.mutex:
                running, pending = queue.get_current_queue()
                if running or pending:
                    raise RuntimeError("ComfyUI queue must be idle before cleanup")
                if not executors:
                    raise RuntimeError("Cleanup executor hook unavailable; restart ComfyUI")
                memory.unload_all_models()
                for executor in list(executors):
                    executor.reset()
                from .nodes import hed_detector
                hed_detector.cache_clear()
                gc.collect()
                memory.soft_empty_cache()
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                if memory.current_loaded_models:
                    raise RuntimeError("ComfyUI still reports loaded generation models")
                return {"completed": True, "loaded_models": 0}
        finally:
            gate.release()

    @PromptServer.instance.routes.post("/ti/cleanup")
    async def cleanup_endpoint(request):
        try:
            result = await asyncio.to_thread(cleanup)
            return web.json_response(result)
        except Exception as exc:
            return web.json_response({"completed": False, "error": str(exc)}, status=409)

    execution.PromptExecutor.__init__ = initialize
    execution.PromptExecutor.execute = execute
    execution.PromptExecutor._ti_cleanup_installed = True
