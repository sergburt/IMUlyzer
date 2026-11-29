"""Explicit, worker-scoped native tensor-attention policy for the pinned probe.

Uses the equations in upstream Attention.forward(flash=False); never catches
kernel failures or returns a stale input as an attention result. Not a backend
registration, dependency waiver, checkpoint change, or global torch patch.
"""
import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

ATTENTION_POLICY_ID = "pinned_native_tensor_attention_finite_warning_v3"
SOURCE_SHA256 = "886f88b493af0df25433614d9490fdfa1d5baad329ba35e303acf0cd2d2bd8c4"


@contextmanager
def native_tensor_attention(module, *, on_failure=None, layer_names=None, on_exit=None):
    if sha256(Path(module.__file__).read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("attention policy requires the exact pinned co_tracker/utils.py")
    import torch

    original = module.Attention.forward
    evidence = {"policy_id": ATTENTION_POLICY_ID, "calls": 0,
                "finite_magnitude_warning_count": 0, "max_finite_raw_logit_abs": 0.0,
                "source_sha256": SOURCE_SHA256, "upstream_files_modified": False}

    def forward(self, x, context=None, attn_bias=None, flash=True):
        if self.training:
            raise ValueError("probe attention policy is inference-only")
        batch, queries, _ = x.shape
        context = x if context is None else context
        keys = context.shape[1]
        heads = self.heads
        if not queries or not keys or context.shape[0] != batch:
            raise ValueError("empty or mismatched attention input")
        q = self.to_q(x).reshape(batch, queries, heads, self.inner_dim // heads).permute(0, 2, 1, 3)
        k, v = self.to_kv(context).chunk(2, dim=-1)
        k = k.reshape(batch, keys, heads, self.inner_dim // heads).permute(0, 2, 1, 3)
        v = v.reshape(batch, keys, heads, self.inner_dim // heads).permute(0, 2, 1, 3)
        sim = (q @ k.transpose(-2, -1)) * self.scale
        if not torch.isfinite(sim).all():
            if on_failure is not None:
                tensors = {"input": x, "context": context, "q": q, "k": k,
                           "v": v, "raw_logits": sim}
                if attn_bias is not None:
                    tensors["additive_bias"] = attn_bias
                summaries = {}
                for name, tensor in tensors.items():
                    values = tensor.detach().float()
                    finite = torch.isfinite(values)
                    good = values[finite]
                    summaries[name] = {
                        "shape": list(tensor.shape), "dtype": str(tensor.dtype),
                        "elements": tensor.numel(), "nonfinite": int((~finite).sum().item()),
                        "minimum_finite": float(good.min().item()) if good.numel() else None,
                        "maximum_finite": float(good.max().item()) if good.numel() else None,
                        "absolute_maximum_finite": float(good.abs().max().item()) if good.numel() else None,
                    }
                on_failure({
                    "policy_id": ATTENTION_POLICY_ID, "guard": "raw_logits_before_bias",
                    "branch": ("nonfinite" if summaries["raw_logits"]["nonfinite"]
                               else "finite_magnitude_above_100"),
                    "layer": (layer_names or {}).get(id(self), "unnamed"),
                    "completed_attention_calls": evidence["calls"], "scale": self.scale,
                    "tensors": summaries,
                }, tensors)
            raise RuntimeError("nonfinite unmasked attention logits")
        magnitude = float(sim.abs().max().item())
        evidence["max_finite_raw_logit_abs"] = max(evidence["max_finite_raw_logit_abs"], magnitude)
        if magnitude > 100:
            evidence["finite_magnitude_warning_count"] += 1
            if evidence["finite_magnitude_warning_count"] <= 16:
                print(json.dumps({"warning": "finite_attention_magnitude_above_100",
                                  "layer": (layer_names or {}).get(id(self), "unnamed"),
                                  "absolute_maximum": magnitude}), flush=True)
        if attn_bias is not None:
            if attn_bias.dtype == torch.bool:
                raise ValueError("pinned attention accepts additive bias, not boolean masks")
            if not torch.isfinite(attn_bias).all():
                raise RuntimeError("nonfinite additive attention bias")
            sim = sim + attn_bias
        # CrossAttnBlock uses -finfo(dtype).max as a normal masking sentinel.
        # Test magnitude BEFORE adding that mask; afterwards only finiteness is
        # meaningful. No clipping, mask removal, or swallowed exception occurs.
        if not torch.isfinite(sim).all():
            raise RuntimeError("nonfinite masked attention logits")
        result = (sim.softmax(dim=-1) @ v).transpose(1, 2).reshape(batch, queries, self.inner_dim)
        if self.to_out.bias.dtype != result.dtype:
            result = result.to(self.to_out.bias.dtype)
        result = self.to_out(result)
        if not torch.isfinite(result).all():
            raise RuntimeError("nonfinite attention output")
        evidence["calls"] += 1
        return result

    module.Attention.forward = forward
    try:
        yield evidence
    finally:
        module.Attention.forward = original
        if on_exit is not None:
            on_exit(dict(evidence))
