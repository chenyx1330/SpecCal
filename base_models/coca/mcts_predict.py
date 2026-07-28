from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run MCTS refinement on top of CoCa base model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--config_json", type=str, default=None, help="Optional JSON file for all settings.")

    parser.add_argument("--split_csv", type=str, default=None, help="Path to split.csv with test rows.")
    parser.add_argument("--vocab_path", type=str, default=None, help="Path to vocab.json.")
    parser.add_argument("--model_checkpoint_path", type=str, default=None, help="Path to model checkpoint (.pt).")

    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for MCTS artifacts.")
    parser.add_argument("--working_dir", type=str, default=None, help="Fallback root if output_dir is not provided.")
    parser.add_argument("--job_name", type=str, default="coca_mcts", help="Job name under working_dir.")

    parser.add_argument("--src_txt", type=str, default=None, help="Optional formulas text file aligned to test rows.")
    parser.add_argument("--src_raw_txt", type=str, default=None, help="Optional raw IR text file aligned to test rows.")
    parser.add_argument("--formula_column", type=str, default="molecular_formula", help="Formula column in split.csv.")
    parser.add_argument(
        "--raw_ir_column",
        type=str,
        default=None,
        help="Optional column in split.csv that stores raw IR (list/text).",
    )

    parser.add_argument("--reward_mode", type=str, default="chem", choices=["chem", "nochem"])
    parser.add_argument("--chemprop_model", type=str, default=None, help="ChemProp checkpoint path/dir for chem reward.")
    parser.add_argument("--phase", type=str, default="gas", help="gas/liquid/kbr/nujolmull/ccl4/all")
    parser.add_argument("--use_gaussian_smoothing", action="store_true")
    parser.add_argument("--gaussian_sigma", type=float, default=1.0)
    parser.add_argument("--target_ir_len", type=int, default=1800)

    parser.add_argument("--n_best", type=int, default=10)
    parser.add_argument("--mcts_iterations", type=int, default=50)
    parser.add_argument("--reward_threshold", type=float, default=0.85)
    parser.add_argument("--mcts_c", type=float, default=1.5)
    parser.add_argument("--sample_tokens", type=int, default=2)
    parser.add_argument("--num_pos", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_sampling_attempts", type=int, default=3)
    parser.add_argument("--formula_penalty_weight", type=float, default=0.25)
    parser.add_argument("--position_penalty_weight", type=float, default=0.4)

    parser.add_argument("--mmr_lambda", type=float, default=0.7)
    parser.add_argument("--similarity_dedup_threshold", type=float, default=0.9)
    parser.add_argument("--refined_quota", type=int, default=7)

    parser.add_argument("--decode_max_len", type=int, default=23)
    parser.add_argument("--decode_max_extra_tokens", type=int, default=24)

    parser.add_argument("--seed", type=int, default=3247)

    parser.add_argument("--seq_len", type=int, default=2000)
    parser.add_argument("--patch_size", type=int, default=40)
    parser.add_argument("--vit_dim", type=int, default=1024)
    parser.add_argument("--vit_depth", type=int, default=6)
    parser.add_argument("--vit_heads", type=int, default=8)
    parser.add_argument("--vit_mlp_dim", type=int, default=1024)
    parser.add_argument("--vit_channels", type=int, default=1)
    parser.add_argument("--dim_head", type=int, default=64)

    parser.add_argument("--coca_dim", type=int, default=512)
    parser.add_argument("--image_dim", type=int, default=1024)
    parser.add_argument("--unimodal_depth", type=int, default=6)
    parser.add_argument("--multimodal_depth", type=int, default=9)
    parser.add_argument("--coca_heads", type=int, default=8)
    parser.add_argument("--caption_loss_weight", type=float, default=1.0)
    parser.add_argument("--contrastive_loss_weight", type=float, default=0.0)

    return parser


def _strip_none_values(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def _load_json_config(path: str) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _merge_config(args_dict: Dict[str, Any], json_config: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(json_config)
    for k, v in args_dict.items():
        if v is not None:
            merged[k] = v
    return merged


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    cli_config = _strip_none_values(vars(args))

    if args.config_json:
        file_config = _load_json_config(args.config_json)
        config = _merge_config(cli_config, file_config)
    else:
        config = cli_config

    required = ["split_csv", "vocab_path", "model_checkpoint_path"]
    missing = [k for k in required if not config.get(k)]
    if missing:
        raise ValueError(f"Missing required arguments: {', '.join(missing)}")

    from mcts.pipeline import run_mcts_pipeline

    summary = run_mcts_pipeline(config)

    output_dir = Path(summary["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "mcts_run_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"MCTS summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
