"""
Compatibility shims loaded automatically by Python when this repo is on PYTHONPATH.
"""

try:
    import torch

    if not hasattr(torch, "GradScaler") and hasattr(torch.cuda.amp, "GradScaler"):
        _CudaGradScaler = torch.cuda.amp.GradScaler

        class _CompatGradScaler(_CudaGradScaler):
            def __init__(
                self,
                device="cuda",
                init_scale=65536.0,
                growth_factor=2.0,
                backoff_factor=0.5,
                growth_interval=2000,
                enabled=True,
            ):
                enabled = enabled and device == "cuda"
                super().__init__(
                    init_scale=init_scale,
                    growth_factor=growth_factor,
                    backoff_factor=backoff_factor,
                    growth_interval=growth_interval,
                    enabled=enabled,
                )

        torch.GradScaler = _CompatGradScaler
except Exception:
    # Do not break interpreter startup if torch is unavailable in a given context.
    pass
