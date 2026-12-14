from .nodes import NODE_CLASS_MAPPINGS
from .video_filter import NODE_CLASS_MAPPINGS as VIDEO_NODES

NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **VIDEO_NODES}

try:
    from server import PromptServer
except ImportError:
    pass
else:
    if getattr(PromptServer, "instance", None) is not None:
        from .cleanup import install as install_cleanup
        install_cleanup()
        from .telemetry import install
        try:
            install()
        except Exception:
            import logging
            logging.exception("TI telemetry adapter unavailable; generation nodes remain registered")

__all__ = ["NODE_CLASS_MAPPINGS"]
