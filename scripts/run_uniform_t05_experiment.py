#!/usr/bin/env python3
"""Recompute OmniDocBench matching uniformly at S >= 0.5 for all parsers.

This script writes new ``uniform_t05_*`` artifacts and never overwrites the
frozen manuscript results.  It uses the same body-text GT allowlist and
Markdown segmentation for PaddleOCR-VL-1.6, Upstage, and MinerU.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))

import run_matching_sensitivity as M  # noqa: E402

_RESULT = _ROOT / "result"
_THRESHOLD = 0.5
_K = 3
_KS = (1, 2, 3, 5, 10)
_THRESHOLDS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7)


def match(
    S: np.ndarray, threshold: float = _THRESHOLD
) -> tuple[list[int], list[int]]:
    """Hungarian assignment followed by a similarity cutoff."""
    if not S.size:
        return [], []
    rows, cols = linear_sum_assignment(-S)
    pairs = [
        (int(i), int(j))
        for i, j in zip(rows, cols)
        if float(S[i, j]) >= threshold
    ]
    return [i for i, _ in pairs], [j for _, j in pairs]


def score(
    mg: list[int],
    mp: list[int],
    n_gt: int,
    n_pred: int,
    *,
    K: int = _K,
) -> dict[str, Any]:
    tau = M.compute_tau(mg, mp)
    return {
        "n_matched": len(mg),
        "n_miss": n_gt - len(mg),
        "n_fp": n_pred - len(mg),
        "kendall_tau": None if tau is None else round(tau, 6),
        "wEPR_uni_K": round(M.compute_wEPR(mg, mp, K=K), 6),
        "matching_pairs": [[g, p] for g, p in zip(mg, mp)],
    }


def summarise(pages: list[dict[str, Any]], key: str) -> dict[str, Any]:
    valid = [
        page[key]
        for page in pages
        if page[key]["n_matched"] >= 2
        and page[key]["kendall_tau"] is not None
    ]
    tau = np.array([row["kendall_tau"] for row in valid], dtype=float)
    wepr = np.array([row["wEPR_uni_K"] for row in valid], dtype=float)
    r = float(np.corrcoef(tau, wepr)[0, 1]) if len(valid) >= 3 else float("nan")
    return {
        "n_pages": len(valid),
        "mean_tau": round(float(tau.mean()), 6),
        "mean_wEPR": round(float(wepr.mean()), 6),
        "R2_tau_wEPR": round(r * r, 6),
    }


def run_parser(
    name: str,
    source_file: str,
    gt: dict[str, list[str]],
    pred_paths: dict[str, Path],
    *,
    strip_headings: bool = False,
) -> dict[str, Any]:
    source = json.loads((_RESULT / source_file).read_text(encoding="utf-8"))
    source_ids = sorted({
        page["page_id"]
        for page in source["pages"]
        if page.get("page_id")
    })
    pages: list[dict[str, Any]] = []
    for index, pid in enumerate(source_ids, 1):
        gt_texts = gt.get(pid)
        pred_path = pred_paths.get(pid)
        if not gt_texts or pred_path is None or not pred_path.is_file():
            continue
        pred_texts = M._split_paragraphs(
            pred_path.read_text(encoding="utf-8"),
            strip_headings=strip_headings,
        )
        if not pred_texts:
            continue

        S_ned = M.build_S_ned(gt_texts, pred_texts)
        ng, npred = match(S_ned)
        S_tfidf = M.build_S_tfidf(gt_texts, pred_texts)
        tg, tpred = match(S_tfidf)

        threshold_sweep = {}
        for threshold in _THRESHOLDS:
            sg, sp = match(S_ned, threshold)
            threshold_sweep[str(threshold)] = score(
                sg, sp, len(gt_texts), len(pred_texts)
            )
        k_sweep = {
            str(K): score(
                ng, npred, len(gt_texts), len(pred_texts), K=K
            )
            for K in _KS
        }

        pages.append({
            "page_id": pid,
            "n_gt": len(gt_texts),
            "n_pred": len(pred_texts),
            "pred_md": str(pred_path),
            "match_ned": score(ng, npred, len(gt_texts), len(pred_texts)),
            "match_tfidf": score(tg, tpred, len(gt_texts), len(pred_texts)),
            "ned_threshold_sweep": threshold_sweep,
            "ned_k_sweep": k_sweep,
            "pair_jaccard": round(M.jaccard(ng, npred, tg, tpred), 6),
        })
        if index % 200 == 0:
            print(f"  {name}: {index}/{len(source_ids)}", flush=True)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parser": name,
        "source_page_index": source_file,
        "matching_threshold": _THRESHOLD,
        "matching_rule": "Hungarian assignment, then keep S >= 0.5",
        "K": _K,
        "K_sweep": list(_KS),
        "threshold_sweep": list(_THRESHOLDS),
        "gt_textish_categories": sorted(M._TEXTISH_CATEGORIES),
        "n_pages_with_inputs": len(pages),
        "summary": {
            "ned": summarise(pages, "match_ned"),
            "tfidf": summarise(pages, "match_tfidf"),
        },
        "pages": pages,
    }

    both = [
        page for page in pages
        if page["match_ned"]["n_matched"] >= 2
        and page["match_tfidf"]["n_matched"] >= 2
    ]
    report["summary"]["matching_stability"] = {
        "n_pages": len(both),
        "mean_pair_jaccard": round(
            float(np.mean([page["pair_jaccard"] for page in both])), 6
        ),
        "spearman_tau": _spearman(
            [page["match_ned"]["kendall_tau"] for page in both],
            [page["match_tfidf"]["kendall_tau"] for page in both],
        ),
        "spearman_wEPR": _spearman(
            [page["match_ned"]["wEPR_uni_K"] for page in both],
            [page["match_tfidf"]["wEPR_uni_K"] for page in both],
        ),
    }
    return report


def _spearman(a: list[float], b: list[float]) -> float:
    from scipy.stats import spearmanr

    value = spearmanr(a, b).correlation
    return round(float(value), 6)


def main() -> int:
    cfg = json.loads(M._PATHS.read_text(encoding="utf-8"))
    gt_path = Path(cfg["OMNI_GT_JSON"])
    gt = M.load_gt_texts(gt_path)
    all_stems = set(gt)

    paddle_dirs = [
        Path(cfg["OMNI_PADDLE16_PRED_MD"]),
        Path(cfg["OMNI_PADDLE_PRED_MD"]),
    ]
    specs = [
        (
            "Paddle",
            "auto_m_order_metrics_paddle_all.json",
            M.build_flat_pred_map(paddle_dirs, all_stems),
            False,
        ),
        (
            "Upstage",
            "auto_m_order_metrics_all1651_upstage.json",
            M.build_flat_pred_map(
                [Path(cfg["OMNI_UPSTAGE_PRED_MD"])],
                all_stems,
            ),
            False,
        ),
        (
            "MinerU",
            "auto_m_order_metrics_mineru_all.json",
            M.build_stem_to_mineru_md(M._MINERU_PRED_DIR, all_stems),
            True,
        ),
    ]

    reports: dict[str, dict[str, Any]] = {}
    for name, source, paths, strip in specs:
        print(f"=== {name}: {len(paths)} mapped predictions ===", flush=True)
        report = run_parser(
            name,
            source,
            gt,
            paths,
            strip_headings=strip,
        )
        reports[name] = report
        out = _RESULT / f"uniform_t05_{name.lower()}_metrics.json"
        out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report["summary"], indent=2), flush=True)
        print(f"  wrote {out}", flush=True)

    page_maps = {
        name: {
            page["page_id"]: page
            for page in report["pages"]
            if page["match_ned"]["n_matched"] >= 2
            and page["match_tfidf"]["n_matched"] >= 2
        }
        for name, report in reports.items()
    }
    shared = sorted(set.intersection(*(set(pages) for pages in page_maps.values())))
    comparison: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "matching_threshold": _THRESHOLD,
        "K": _K,
        "n_shared_pages": len(shared),
        "parsers": {},
    }
    for name, pages in page_maps.items():
        comparison["parsers"][name] = {}
        for key in ("match_ned", "match_tfidf"):
            tau = [pages[pid][key]["kendall_tau"] for pid in shared]
            wepr = [pages[pid][key]["wEPR_uni_K"] for pid in shared]
            comparison["parsers"][name][key] = {
                "mean_tau": round(float(np.mean(tau)), 6),
                "mean_wEPR": round(float(np.mean(wepr)), 6),
            }
    for key in ("match_ned", "match_tfidf"):
        comparison[f"{key}_tau_order"] = sorted(
            reports,
            key=lambda name: comparison["parsers"][name][key]["mean_tau"],
            reverse=True,
        )
        comparison[f"{key}_wEPR_order"] = sorted(
            reports,
            key=lambda name: comparison["parsers"][name][key]["mean_wEPR"],
            reverse=True,
        )

    out = _RESULT / "uniform_t05_3parser_shared.json"
    out.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"=== shared pages: {len(shared)} ===")
    print(json.dumps(comparison, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
