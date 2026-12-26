"""v6 Qwen3.5-27B Full-Parameter FSDP2 Compatibility Extensions.

Appended to `/checkpoints/pycompat/sitecustomize.py` and strictly opt-in via
`ENABLE_BNB_DTENSOR_PATCH=1` so CPU-only pods never import bitsandbytes.

Provides:
  1. DTensor-aware `bitsandbytes.optim.optimizer.Optimizer2State` (`adamw_bnb_8bit`):
     Operates directly on each FSDP2 rank's local shard (`p._local_tensor`,
     `p.grad._local_tensor`), reducing 27B optimizer VRAM by 4x (3.86 GiB/GPU across
     14x RTX 5090) while keeping native FP32 master weights & zero CPU offload.
  2. `swift.pipelines.train.tuner.apply_liger` routing for `qwen3_5` ->
     `liger_kernel.transformers.apply_liger_kernel_to_qwen3_5()` (fused RMSNorm,
     partial RoPE, SwiGLU, and Fused Linear Cross-Entropy without 248K logits alloc).
"""

import os

if os.environ.get("ENABLE_BNB_DTENSOR_PATCH") == "1":
    try:
        import torch
        from torch.distributed.tensor import DTensor
        import bitsandbytes.functional as _bnb_F
        from bitsandbytes.optim.optimizer import Optimizer2State as _Opt2

        _orig_init_state = _Opt2.init_state
        _orig_update_step = _Opt2.update_step

        @torch.no_grad()
        def _dtensor_init_state(self, group, p, gindex, pindex):
            if not isinstance(p, DTensor):
                return _orig_init_state(self, group, p, gindex, pindex)
            lp = p._local_tensor
            state = self.state[p]
            state["step"] = 0
            if lp.numel() == 0:
                return
            config = self.get_config(gindex, pindex, group)
            if config["optim_bits"] == 32:
                dtype = torch.float32
            elif config["optim_bits"] == 8:
                dtype = torch.uint8
            else:
                raise NotImplementedError(f"Unsupported optim_bits: {config['optim_bits']}")
            if lp.numel() < config["min_8bit_size"]:
                dtype = torch.float32
            if dtype == torch.float32:
                state["state1"] = self.get_state_buffer(lp, dtype=torch.float32)
                state["state2"] = self.get_state_buffer(lp, dtype=torch.float32)
            elif dtype == torch.uint8:
                if "dynamic" not in self.name2qmap:
                    self.fill_qmap()
                self.name2qmap["dynamic"] = self.name2qmap["dynamic"].to(lp.device)
                self.name2qmap["udynamic"] = self.name2qmap["udynamic"].to(lp.device)
                state["state1"] = self.get_state_buffer(lp, dtype=torch.uint8)
                state["qmap1"] = self.name2qmap["dynamic"]
                state["state2"] = self.get_state_buffer(lp, dtype=torch.uint8)
                state["qmap2"] = self.name2qmap["udynamic"]
                blocksize = 256
                n = lp.numel()
                blocks = (n // blocksize) + bool(n % blocksize)
                state["absmax1"] = torch.zeros((blocks,), dtype=torch.float32, device=lp.device)
                state["absmax2"] = torch.zeros((blocks,), dtype=torch.float32, device=lp.device)
            if config["max_unorm"] > 0.0:
                state["unorm_vec"] = torch.zeros((1,), device=lp.device)

        @torch.no_grad()
        def _dtensor_update_step(self, group, p, gindex, pindex):
            if not isinstance(p, DTensor):
                return _orig_update_step(self, group, p, gindex, pindex)
            lp = p._local_tensor
            g = p.grad
            if lp.numel() == 0 or g is None:
                return
            lg = g._local_tensor if isinstance(g, DTensor) else g
            if lg.numel() == 0:
                return
            state = self.state[p]
            if "state1" not in state:
                return
            need_copyback = not lp.is_contiguous()
            p_buf = lp.contiguous() if need_copyback else lp
            g_buf = lg.contiguous()
            config = self.get_config(gindex, pindex, group)
            state["step"] += 1
            step = state["step"]
            if state["state1"].dtype == torch.float:
                _bnb_F.optimizer_update_32bit(
                    self.optimizer_name,
                    g_buf,
                    p_buf,
                    state["state1"],
                    config["betas"][0],
                    config["eps"],
                    step,
                    config["lr"],
                    state["state2"],
                    config["betas"][1],
                    config["betas"][2] if len(config["betas"]) >= 3 else 0.0,
                    config.get("alpha", 0.0),
                    config["weight_decay"],
                    1.0,
                    state["unorm_vec"] if config["max_unorm"] > 0.0 else None,
                    max_unorm=config["max_unorm"],
                    skip_zeros=config["skip_zeros"],
                )
            elif state["state1"].dtype == torch.uint8:
                _bnb_F.optimizer_update_8bit_blockwise(
                    self.optimizer_name,
                    g_buf,
                    p_buf,
                    state["state1"],
                    state["state2"],
                    config["betas"][0],
                    config["betas"][1],
                    config["betas"][2] if len(config["betas"]) >= 3 else 0.0,
                    config.get("alpha", 0.0),
                    config["eps"],
                    step,
                    config["lr"],
                    state["qmap1"],
                    state["qmap2"],
                    state["absmax1"],
                    state["absmax2"],
                    config["weight_decay"],
                    gnorm_scale=1.0,
                    skip_zeros=config["skip_zeros"],
                )
            if need_copyback:
                lp.copy_(p_buf)

        _Opt2.init_state = _dtensor_init_state
        _Opt2.update_step = _dtensor_update_step
    except Exception as _e:
        print(f"[pycompat_v6] WARN bnb DTensor patch failed: {_e}", flush=True)

    try:
        import gc as _gc
        import torch as _torch_fsdp
        import accelerate.utils.fsdp_utils as _ac_fsdp_utils
        import accelerate.accelerator as _ac_acc

        _orig_fsdp2_prepare_model = _ac_fsdp_utils.fsdp2_prepare_model

        def _mem_safe_fsdp2_prepare_model(accelerator, model):
            fsdp2_plugin = accelerator.state.fsdp_plugin
            if getattr(fsdp2_plugin, "cpu_ram_efficient_loading", False) and not accelerator.is_main_process:
                freed = 0
                for mod in model.modules():
                    for pname, p in list(mod._parameters.items()):
                        if p is not None and p.device.type != "meta":
                            freed += p.numel() * p.element_size()
                            mod._parameters[pname] = _torch_fsdp.nn.Parameter(
                                _torch_fsdp.empty(p.shape, dtype=p.dtype, device="meta"),
                                requires_grad=p.requires_grad,
                            )
                if hasattr(model, "tie_weights"):
                    try:
                        model.tie_weights()
                    except Exception:
                        pass
                _gc.collect()
                if accelerator.local_process_index in (0, 1):
                    print(
                        f"[pycompat_v6] Rank {accelerator.process_index} freed {freed/1e9:.1f} GB CPU weights -> meta before FSDP2 fp32 upcast",
                        flush=True,
                    )
            return _orig_fsdp2_prepare_model(accelerator, model)

        _ac_fsdp_utils.fsdp2_prepare_model = _mem_safe_fsdp2_prepare_model
        if hasattr(_ac_acc, "fsdp2_prepare_model"):
            _ac_acc.fsdp2_prepare_model = _mem_safe_fsdp2_prepare_model
    except Exception as _e:
        print(f"[pycompat_v6] WARN fsdp2 meta-rank patch failed: {_e}", flush=True)

    try:
        import liger_kernel.transformers.model.loss_utils as _lk_loss
        import liger_kernel.transformers.model.qwen3_5 as _lk_q35
        from torch.distributed.tensor import DTensor as _LigerDTensor

        _orig_liger_causal_loss = _lk_loss.LigerForCausalLMLoss

        def _fsdp2_dtensor_liger_loss(hidden_states, lm_head_weight, *args, **kwargs):
            if isinstance(lm_head_weight, _LigerDTensor):
                lm_head_weight = lm_head_weight.to(device=hidden_states.device, dtype=hidden_states.dtype).full_tensor()
            elif lm_head_weight.device != hidden_states.device or lm_head_weight.dtype != hidden_states.dtype:
                lm_head_weight = lm_head_weight.to(device=hidden_states.device, dtype=hidden_states.dtype)
            return _orig_liger_causal_loss(hidden_states, lm_head_weight, *args, **kwargs)

        _lk_loss.LigerForCausalLMLoss = _fsdp2_dtensor_liger_loss
        _lk_q35.LigerForCausalLMLoss = _fsdp2_dtensor_liger_loss
        print("[pycompat_v6] Enabled FSDP2 DTensor-aware Liger Fused Linear Cross-Entropy (zero logits alloc)", flush=True)
    except Exception as _e:
        print(f"[pycompat_v6] WARN liger DTensor LCE wrap failed: {_e}", flush=True)

    try:
        import contextlib as _cl
        from accelerate import Accelerator as _AccNoSync

        _orig_no_sync = _AccNoSync.no_sync

        @_cl.contextmanager
        def _fsdp2_mem_safe_no_sync(self, model):
            if self.is_fsdp2:
                # Never call set_requires_gradient_sync(False) on full-param 27B FSDP2:
                # it pins all 54 GiB of unsharded gradients on GPU instead of reduce-scattering
                # and offloading/sharding layer-by-layer during backward!
                yield
                return
            with _orig_no_sync(self, model):
                yield

        _AccNoSync.no_sync = _fsdp2_mem_safe_no_sync
        print("[pycompat_v6] Patched Accelerator.no_sync for FSDP2 per-layer reduce_scatter accumulation", flush=True)
    except Exception as _e:
        print(f"[pycompat_v6] WARN no_sync patch failed: {_e}", flush=True)

    try:
        import swift.pipelines.train.tuner as _stuner

        _orig_apply_liger = _stuner.apply_liger

        def _v6_apply_liger(model_type: str):
            if str(model_type) in ("qwen3_5", "qwen3_5_thinking", "qwen3_5_nothinking"):
                from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5

                apply_liger_kernel_to_qwen3_5()
                print(f"[pycompat_v6] Applied native liger_kernel to {model_type}", flush=True)
                return
            return _orig_apply_liger(model_type)

        _stuner.apply_liger = _v6_apply_liger
    except Exception as _e:
        print(f"[pycompat_v6] WARN liger qwen3_5 patch failed: {_e}", flush=True)
