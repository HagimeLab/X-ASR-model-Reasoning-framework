#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export X-ASR streaming ONNX at a chosen chunk size from a 5000-vocab ckpt.

This is a local, minimal export path for the X-ASR 0.16B checkpoint. It avoids
icefall/lhotse training imports by constructing the three exported modules
directly and loading the checkpoint's `model` state dict.

Example:
  python tools/export_chunk_xasr.py \
    --ckpt D:/desktop/models/云端训练包/kaggle_ckpt/fintuned_with_punctuation.pt \
    --repo-zipformer "D:/desktop/新建文件夹 (10)/X-ASR-main/X-ASR-zh-en/zipformer" \
    --out D:/desktop/加速推理框架/models_3840 \
    --chunk-size 192
"""
import argparse
import contextlib
import importlib.util
import pathlib
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

# Upstream checkpoints were saved on Linux and contain pathlib.PosixPath.
# Windows cannot instantiate it, so map it to a constructible POSIX path type.
class _CompatPosixPath(pathlib.PurePosixPath):
    pass

_CompatPosixPath.__module__ = "pathlib"
_CompatPosixPath.__qualname__ = "PosixPath"
pathlib.PosixPath = _CompatPosixPath
torch.serialization.add_safe_globals([_CompatPosixPath])

# torch 2.13 defaults to the dynamo exporter; k2's symbolic ops break it.
# Force the legacy exporter used by the X-ASR ONNX release recipe.
_orig_onnx_export = torch.onnx.export
def _legacy_onnx_export(*args, **kwargs):
    kwargs.setdefault("dynamo", False)
    return _orig_onnx_export(*args, **kwargs)
torch.onnx.export = _legacy_onnx_export

# torch_autocast is the only icefall API used by zipformer/scaling. The export
# runs on CPU in eval mode, so a no-op context manager is sufficient.
ice = types.ModuleType("icefall")
utils = types.ModuleType("icefall.utils")
utils.torch_autocast = lambda enabled=True, *a, **kw: contextlib.nullcontext()
utils.num_tokens = lambda x: 0
utils.str2bool = lambda x: str(x).lower() in ("1", "true", "yes")
checkpoint = types.ModuleType("icefall.checkpoint")
for _name in (
    "average_checkpoints",
    "average_checkpoints_with_averaged_model",
    "find_checkpoints",
    "load_checkpoint",
):
    setattr(checkpoint, _name, lambda *a, **kw: None)
ice.utils = utils
ice.checkpoint = checkpoint
sys.modules["icefall"] = ice
sys.modules["icefall.utils"] = utils
sys.modules["icefall.checkpoint"] = checkpoint

train = types.ModuleType("train")
train.add_model_arguments = lambda parser: None
train.get_model = lambda params: None
train.get_params = lambda: None
sys.modules["train"] = train


def load_export_module(repo_zipformer: Path):
    sys.path.insert(0, str(repo_zipformer))
    path = repo_zipformer / "export-onnx-streaming.py"
    spec = importlib.util.spec_from_file_location("xasr_export_onnx", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_model(repo_zipformer: Path, chunk_size: int):
    from decoder import Decoder
    from joiner import Joiner
    from subsampling import Conv2dSubsampling
    from zipformer import Zipformer2

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder_embed = Conv2dSubsampling(
                in_channels=80, out_channels=192, dropout=0.0
            )
            self.encoder = Zipformer2(
                output_downsampling_factor=2,
                downsampling_factor=(1, 2, 4, 8, 4, 2),
                num_encoder_layers=(2, 2, 4, 5, 4, 2),
                encoder_dim=(192, 256, 512, 768, 512, 256),
                encoder_unmasked_dim=(192, 192, 256, 320, 256, 192),
                query_head_dim=(32, 32, 32, 32, 32, 32),
                pos_head_dim=(4, 4, 4, 4, 4, 4),
                value_head_dim=(12, 12, 12, 12, 12, 12),
                pos_dim=48,
                num_heads=(4, 4, 4, 8, 4, 4),
                feedforward_dim=(512, 768, 1536, 2048, 1536, 768),
                cnn_module_kernel=(31, 31, 15, 15, 15, 31),
                dropout=0.0,
                warmup_batches=4000.0,
                causal=True,
                chunk_size=(chunk_size,),
                left_context_frames=(256,),
            )
            self.decoder = Decoder(
                vocab_size=5000, decoder_dim=512, blank_id=0, context_size=2
            )
            self.joiner = Joiner(
                encoder_dim=768, decoder_dim=512, joiner_dim=512, vocab_size=5000
            )

    return M()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--repo-zipformer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-size", type=int, default=96,
                    help="training chunk units; decode_chunk_len = 2*chunk_size")
    ap.add_argument("--state-key", default="model",
                    help="checkpoint state key: model or model_avg")
    ap.add_argument("--opset", type=int, default=13)
    args = ap.parse_args()

    repo = Path(args.repo_zipformer)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    exp = load_export_module(repo)

    model = build_model(repo, args.chunk_size)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True, mmap=True)
    sd = ck[args.state_key] if isinstance(ck, dict) and args.state_key in ck else ck
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("missing:", len(missing), missing[:8])
    print("unexpected:", len(unexpected), unexpected[:8])
    model.eval()

    from scaling_converter import convert_scaled_to_non_scaled
    convert_scaled_to_non_scaled(model, inplace=True)

    encoder = exp.OnnxEncoder(
        encoder=model.encoder,
        encoder_embed=model.encoder_embed,
        encoder_proj=model.joiner.encoder_proj,
    )
    decoder = exp.OnnxDecoder(
        decoder=model.decoder,
        decoder_proj=model.joiner.decoder_proj,
    )
    joiner = exp.OnnxJoiner(output_linear=model.joiner.output_linear)

    tag = f"chunk-{args.chunk_size * 20}ms-left-256"
    enc_path = out / f"encoder-{tag}.onnx"
    dec_path = out / f"decoder-{tag}.onnx"
    join_path = out / f"joiner-{tag}.onnx"
    print("export encoder...", flush=True)
    exp.export_encoder_model_onnx(
        encoder, str(enc_path), opset_version=args.opset,
        feature_dim=80, dynamic_batch=True,
    )
    print("export decoder...", flush=True)
    exp.export_decoder_model_onnx(
        decoder, str(dec_path), opset_version=args.opset, dynamic_batch=True
    )
    print("export joiner...", flush=True)
    exp.export_joiner_model_onnx(
        joiner, str(join_path), opset_version=args.opset, dynamic_batch=True
    )
    tokens = out / "tokens.txt"
    tokens.write_text(Path(args.tokens).read_text(encoding="utf-8"), encoding="utf-8")
    print("done:", enc_path, dec_path, join_path)


if __name__ == "__main__":
    main()