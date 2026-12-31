"""
Command-line interface for stereo_matching.

Currently supports:
  - list-models
  - info
  - predict
  - export
  - quantize-onnx
  - evaluate
  - video
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Optional, cast

from .output import StereoOutput
from .registry import MODEL_REGISTRY


def _model_source(args: argparse.Namespace) -> str:
    return args.model if getattr(args, "model", None) is not None else args.checkpoint


def _model_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    variant = getattr(args, "variant", None)
    if variant:
        kwargs["variant"] = variant
    if getattr(args, "trust_checkpoint", False):
        kwargs["trust_checkpoint"] = True
    return kwargs


def _print(msg: str = "", quiet: bool = False) -> None:
    if not quiet:
        print(msg)


def _load_model(args: argparse.Namespace):
    from .models.auto import AutoStereoModel

    source = _model_source(args)
    kwargs = _model_kwargs(args)
    model = AutoStereoModel.from_pretrained(
        source, device=getattr(args, "device", None), **kwargs
    )
    if getattr(args, "iters", None):
        model.config.num_iters = args.iters
    return model


def _config_for_model_id(model_id: str):
    config_cls = MODEL_REGISTRY.get_config_cls(model_id)
    if hasattr(config_cls, "from_variant"):
        try:
            return config_cls.from_variant(model_id)
        except Exception:
            pass
    return config_cls()


def _save_prediction_outputs(
    result,
    left_image_path: str,
    output_dir: str,
) -> list[Path]:
    import cv2
    import numpy as np
    from PIL import Image

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []

    disparity_u16 = np.clip(
        np.round(np.maximum(result.disparity, 0.0) * 256.0), 0, 65535
    ).astype(np.uint16)
    disparity_path = out_dir / "disparity.png"
    cv2.imwrite(str(disparity_path), disparity_u16)
    saved.append(disparity_path)

    if result.colored_disparity is not None:
        color_path = out_dir / "disparity_color.png"
        color_bgr = cv2.cvtColor(result.colored_disparity, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(color_path), color_bgr)
        saved.append(color_path)

        left_rgb = np.array(Image.open(left_image_path).convert("RGB"))
        side_by_side = np.concatenate([left_rgb, result.colored_disparity], axis=1)
        side_path = out_dir / "side_by_side.png"
        cv2.imwrite(str(side_path), cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR))
        saved.append(side_path)

    if result.depth is not None:
        depth_path = out_dir / "depth.npy"
        np.save(str(depth_path), result.depth.astype(np.float32))
        saved.append(depth_path)

    return saved


def cmd_list_models(args: argparse.Namespace) -> int:
    variants = sorted(MODEL_REGISTRY.list_variants())
    if args.json:
        print(json.dumps(variants, indent=2))
        return 0

    print("Registered stereo model variants:")
    for variant in variants:
        print(f"  {variant}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    quiet = getattr(args, "quiet", False)

    if args.model is not None:
        config = _config_for_model_id(args.model)
        source_label = args.model
    else:
        model = _load_model(args)
        config = model.config
        source_label = args.checkpoint

    config_dict = config.to_dict()

    if args.json:
        print(json.dumps({"model": source_label, **config_dict}, indent=2))
        return 0

    _print(f"Model: {source_label}", quiet=quiet)
    for key in sorted(config_dict.keys()):
        _print(f"  {key:<15}: {config_dict[key]}", quiet=quiet)
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    quiet = getattr(args, "quiet", False)

    if (args.focal_length is None) ^ (args.baseline is None):
        raise SystemExit(
            "Pass both --focal-length and --baseline together, or omit both."
        )

    from .processing_utils import StereoProcessor

    model = _load_model(args)
    processor = StereoProcessor(model.config)

    inputs = processor(args.left, args.right)
    device = next(model.parameters()).device
    left_t = inputs["left_values"].to(device)
    right_t = inputs["right_values"].to(device)

    import torch

    with torch.no_grad():
        disparity_raw = model(left_t, right_t)

    output = processor.postprocess(
        disparity_raw,
        inputs["original_sizes"],
        colorize=True,
        colormap=args.colormap,
        focal_length=args.focal_length,
        baseline=args.baseline,
    )
    result = cast(StereoOutput, output)  # one input pair gives one output

    disp = result.disparity
    _print(
        f"Disparity: {disp.min():.2f} to {disp.max():.2f} px (mean {disp.mean():.2f})",
        quiet=quiet,
    )
    if result.depth is not None:
        depth = result.depth
        _print(
            f"Depth: {depth.min():.3f} to {depth.max():.3f} m "
            f"(mean {depth.mean():.3f})",
            quiet=quiet,
        )

    if not args.no_save:
        saved = _save_prediction_outputs(result, args.left, args.output_dir)
        _print(f"Saved outputs to {Path(args.output_dir).resolve()}", quiet=quiet)
        for path in saved:
            _print(f"  {path.name}", quiet=quiet)

    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .evaluation import evaluate

    model = _load_model(args)
    results = evaluate(
        model,
        args.dataset,
        split=args.split,
        dataset_root=args.data_root,
        device=args.device,
        num_samples=args.num_samples,
    )

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print("Evaluation results:")
        for key, value in results.items():
            print(f"  {key}: {value}")
    return 0


def cmd_video(args: argparse.Namespace) -> int:
    from .pipeline_utils import StereoPipeline
    from .processing_utils import StereoProcessor
    from .video import process_video

    if (args.input is None) == (args.left is None or args.right is None):
        raise SystemExit("Pass either --left and --right, or --input with --layout.")
    if args.input is not None and args.layout is None:
        raise SystemExit("--input needs --layout sbs or tab.")

    def _source(value: str):
        return int(value) if value.isdigit() else value  # digits select a webcam

    source = (
        _source(args.input)
        if args.input is not None
        else (_source(args.left), _source(args.right))
    )
    model = _load_model(args)
    pipe = StereoPipeline(model, StereoProcessor(model.config), device=args.device)
    frames = process_video(
        pipe,
        source,
        args.output,
        colormap=args.colormap,
        side_by_side=not args.disparity_only,
        temporal_smoothing=args.temporal_smoothing,
        stereo_layout=args.layout,
        max_frames=args.max_frames,
    )
    _print(f"Wrote {frames} frames to {Path(args.output).resolve()}", quiet=args.quiet)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .export import export_onnx

    model = _load_model(args)
    if args.precision != "fp32":
        from .quantization import quantize_model

        model = quantize_model(model, dtype=args.precision)

    output = export_onnx(
        model,
        args.output,
        input_height=args.height,
        input_width=args.width,
        opset_version=args.opset,
        dynamic_batch=not args.static_batch,
        dynamic_spatial=args.dynamic_spatial,
        verify=args.verify,
    )
    _print(f"Exported ONNX model to {output.resolve()}", quiet=args.quiet)
    return 0


def cmd_quantize_onnx(args: argparse.Namespace) -> int:
    from .quantization import quantize_onnx

    output = quantize_onnx(
        args.input,
        args.output,
        weight_type=args.weight_type,
        verify=not args.no_verify,
        atol=args.atol,
        rtol=args.rtol,
        per_channel=args.per_channel,
        reduce_range=args.reduce_range,
    )
    _print(f"Quantized ONNX model written to {output.resolve()}", quiet=args.quiet)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stereo-matching",
        description="Stereo matching command-line interface.",
    )
    parser.add_argument(
        "--device", default=None, help="Device to use: cuda, cpu, or mps."
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress non-essential output."
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Reserved for future verbose logging."
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser(
        "list-models", help="List all registered model variants."
    )
    list_parser.add_argument(
        "--json", action="store_true", help="Print the model list as JSON."
    )
    list_parser.set_defaults(func=cmd_list_models)

    info_parser = subparsers.add_parser(
        "info", help="Show configuration for a model or checkpoint."
    )
    info_group = info_parser.add_mutually_exclusive_group(required=True)
    info_group.add_argument("--model", help="Registered model variant ID.")
    info_group.add_argument("--checkpoint", help="Path to a local checkpoint.")
    info_parser.add_argument(
        "--variant",
        default=None,
        help="Variant hint when loading a local checkpoint.",
    )
    info_parser.add_argument(
        "--json", action="store_true", help="Print the config as JSON."
    )
    info_parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help="Allow a local checkpoint that needs unsafe unpickling (it can run code).",
    )
    info_parser.set_defaults(func=cmd_info)

    predict_parser = subparsers.add_parser(
        "predict", help="Run stereo prediction on one image pair."
    )
    pred_group = predict_parser.add_mutually_exclusive_group(required=True)
    pred_group.add_argument("--model", help="Registered model variant ID.")
    pred_group.add_argument("--checkpoint", help="Path to a local checkpoint.")
    predict_parser.add_argument("--left", required=True, help="Path to the left image.")
    predict_parser.add_argument(
        "--right", required=True, help="Path to the right image."
    )
    predict_parser.add_argument(
        "--variant",
        default=None,
        help="Variant hint when using --checkpoint (for example: raft-stereo or igev-stereo).",
    )
    predict_parser.add_argument(
        "--iters", type=int, default=None, help="Override recurrent iteration count."
    )
    predict_parser.add_argument(
        "--focal-length",
        type=float,
        default=None,
        help="Camera focal length in pixels.",
    )
    predict_parser.add_argument(
        "--baseline", type=float, default=None, help="Camera baseline in metres."
    )
    predict_parser.add_argument(
        "--output-dir", default="./output", help="Directory to save outputs."
    )
    predict_parser.add_argument(
        "--colormap", default="turbo", help="Matplotlib colormap name."
    )
    predict_parser.add_argument(
        "--no-save", action="store_true", help="Print stats only; do not write files."
    )
    predict_parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help="Allow a local checkpoint that needs unsafe unpickling (it can run code).",
    )
    predict_parser.set_defaults(func=cmd_predict)

    eval_parser = subparsers.add_parser(
        "evaluate", help="Evaluate a model on a dataset."
    )
    eval_group = eval_parser.add_mutually_exclusive_group(required=True)
    eval_group.add_argument("--model", help="Registered model variant ID.")
    eval_group.add_argument("--checkpoint", help="Path to a local checkpoint.")
    eval_parser.add_argument(
        "--variant", default=None, help="Variant hint when using --checkpoint."
    )
    eval_parser.add_argument("--dataset", required=True, help="Dataset name.")
    eval_parser.add_argument(
        "--data-root",
        default=None,
        help="Dataset root (optional for middlebury_2014, which can be downloaded).",
    )
    eval_parser.add_argument("--split", default="train", help="Dataset split.")
    eval_parser.add_argument(
        "--iters", type=int, default=None, help="Override recurrent iteration count."
    )
    eval_parser.add_argument(
        "--num-samples", type=int, default=None, help="Evaluate the first N pairs."
    )
    eval_parser.add_argument(
        "--json", action="store_true", help="Print metrics as JSON."
    )
    eval_parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help="Allow a local checkpoint that needs unsafe unpickling (it can run code).",
    )
    eval_parser.set_defaults(func=cmd_evaluate)

    video_parser = subparsers.add_parser(
        "video", help="Run stereo matching on stereo video."
    )
    video_group = video_parser.add_mutually_exclusive_group(required=True)
    video_group.add_argument("--model", help="Registered model variant ID.")
    video_group.add_argument("--checkpoint", help="Path to a local checkpoint.")
    video_parser.add_argument(
        "--variant", default=None, help="Variant hint when using --checkpoint."
    )
    video_parser.add_argument("--left", help="Left video, frame glob or webcam index.")
    video_parser.add_argument(
        "--right", help="Right video, frame glob or webcam index."
    )
    video_parser.add_argument(
        "--input", help="One packed stereo source (use with --layout)."
    )
    video_parser.add_argument(
        "--layout", choices=["sbs", "tab"], help="Packing of --input."
    )
    video_parser.add_argument(
        "--output", required=True, help="Output .mp4 or .avi path."
    )
    video_parser.add_argument(
        "--iters", type=int, default=None, help="Override recurrent iteration count."
    )
    video_parser.add_argument(
        "--colormap", default="turbo", help="Matplotlib colormap name."
    )
    video_parser.add_argument(
        "--disparity-only", action="store_true", help="Omit the left view."
    )
    video_parser.add_argument(
        "--temporal-smoothing", type=float, default=0.0, help="EMA weight in [0, 1)."
    )
    video_parser.add_argument(
        "--max-frames", type=int, default=None, help="Stop after N frame pairs."
    )
    video_parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help="Allow a local checkpoint that needs unsafe unpickling (it can run code).",
    )
    video_parser.set_defaults(func=cmd_video)

    export_parser = subparsers.add_parser(
        "export", help="Export a registered model or local checkpoint to ONNX."
    )
    export_group = export_parser.add_mutually_exclusive_group(required=True)
    export_group.add_argument("--model", help="Registered model variant ID.")
    export_group.add_argument("--checkpoint", help="Path to a local checkpoint.")
    export_parser.add_argument(
        "--variant", default=None, help="Variant hint for a local checkpoint."
    )
    export_parser.add_argument(
        "--output", required=True, help="Destination .onnx path."
    )
    export_parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Trace input height; defaults to config.input_size.",
    )
    export_parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Trace input width; defaults to --height.",
    )
    export_parser.add_argument(
        "--iters",
        type=int,
        default=None,
        help="Override recurrent iteration count before export.",
    )
    export_parser.add_argument(
        "--opset", type=int, default=17, help="ONNX opset version."
    )
    export_parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp32",
        help="Cast model before export. Reduced precision is provider-dependent.",
    )
    export_parser.add_argument(
        "--static-batch",
        action="store_true",
        help="Fix the exported graph to batch size 1.",
    )
    export_parser.add_argument(
        "--dynamic-spatial",
        action="store_true",
        help="Mark input/output height and width as dynamic.",
    )
    export_parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare ONNX output with PyTorch using ONNX Runtime CPU.",
    )
    export_parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help="Allow a local checkpoint that needs unsafe unpickling (it can run code).",
    )
    export_parser.set_defaults(func=cmd_export)

    quant_parser = subparsers.add_parser(
        "quantize-onnx", help="Dynamically quantize an exported ONNX model."
    )
    quant_parser.add_argument(
        "--input", required=True, help="Floating-point source .onnx path."
    )
    quant_parser.add_argument(
        "--output", required=True, help="Destination quantized .onnx path."
    )
    quant_parser.add_argument(
        "--weight-type",
        choices=["int8", "uint8"],
        default="int8",
        help="ONNX Runtime weight type.",
    )
    quant_parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip numerical comparison with the source graph.",
    )
    quant_parser.add_argument(
        "--atol", type=float, default=5e-2, help="Absolute verification tolerance."
    )
    quant_parser.add_argument(
        "--rtol", type=float, default=5e-2, help="Relative verification tolerance."
    )
    quant_parser.add_argument(
        "--per-channel",
        action="store_true",
        help="Use per-channel weight quantization.",
    )
    quant_parser.add_argument(
        "--reduce-range",
        action="store_true",
        help="Use a reduced integer range when supported.",
    )
    quant_parser.set_defaults(func=cmd_quantize_onnx)

    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
