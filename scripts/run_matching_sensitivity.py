#!/usr/bin/env python3
"""Matching-algorithm sensitivity experiment.

For each parser, compute tau and wEPR under two independent matchings:
  (A) NED-Hungarian  — normalised edit distance, already the paper baseline
  (B) TF-IDF-Hungarian — character 3-gram TF-IDF cosine similarity

Then report:
  1. Page-level rank consistency  (Spearman between wEPR_NED and wEPR_TFIDF)
  2. Parser-level ranking         (tau / wEPR order among the parsers that are run)
  3. Axis independence            (R^2 between tau and wEPR under each matching)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import kendalltau, spearmanr

_ROOT = Path(__file__).resolve().parents[1]
_PATHS = _ROOT / "scripts" / "omni_pilot_paths.local.json"
_K = 3


def _configured(key: str) -> Path:
    """A path from the local path file (see omni_pilot_paths.example.json)."""
    cfg = json.loads(_PATHS.read_text(encoding="utf-8")) if _PATHS.is_file() else {}
    return Path(cfg.get(key, ""))


_MINERU_PRED_DIR = _configured("OMNI_MINERU_PRED_DIR")
_TEXTISH_CATEGORIES = frozenset({
    "code_txt",
    "figure_caption",
    "list_group",
    "plain_text",
    "reference",
    "table_caption",
    "text_block",
    "title",
})


# ── text utilities ──

def _split_paragraphs(md_text: str, strip_headings: bool = False) -> list[str]:
    parts = re.split(r"\n\s*\n", (md_text or "").strip())
    out: list[str] = []
    for part in parts:
        part = part.strip()
        if strip_headings:
            part = re.sub(r"^#{1,6}\s+", "", part).strip()
        if part:
            out.append(part)
    return out


def build_stem_to_mineru_md(mineru_dir: Path, gt_stems: set[str]) -> dict[str, Path]:
    """Map GT stems to MinerU .md files, with prefix-match fallback."""
    mapping: dict[str, Path] = {}
    mineru_folders: dict[str, Path] = {}
    for d in sorted(mineru_dir.iterdir()):
        if not d.is_dir():
            continue
        md_candidates = sorted(d.glob("**/*.md"))
        if md_candidates:
            mineru_folders[d.name] = md_candidates[0]
    for stem in gt_stems:
        if stem in mineru_folders:
            mapping[stem] = mineru_folders[stem]
    unmatched_gt = gt_stems - set(mapping.keys())
    if unmatched_gt:
        unmatched_mineru = {
            k: v for k, v in mineru_folders.items() if k not in gt_stems
        }
        for mstem, mpath in unmatched_mineru.items():
            candidates = [gs for gs in unmatched_gt if gs.startswith(mstem)]
            if len(candidates) == 1:
                mapping[candidates[0]] = mpath
                unmatched_gt.discard(candidates[0])
    return mapping


def build_flat_pred_map(
    pred_dirs: list[Path], stems: set[str]
) -> dict[str, Path]:
    """Resolve flat ``{stem}.md`` outputs, preferring earlier directories."""
    mapping: dict[str, Path] = {}
    for stem in stems:
        for pred_dir in pred_dirs:
            path = pred_dir / f"{stem}.md"
            if path.is_file():
                mapping[stem] = path
                break
    return mapping


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    try:
        from rapidfuzz.distance import Levenshtein as _Lev
        return int(_Lev.distance(a, b))
    except Exception:
        pass
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ned(a: str, b: str) -> float:
    a, b = a or "", b or ""
    return _levenshtein(a, b) / max(len(a), len(b), 1)


# ── similarity matrices ──

def build_S_ned(gt: list[str], pred: list[str]) -> np.ndarray:
    n, m = len(gt), len(pred)
    S = np.zeros((n, m), dtype=np.float64)
    for i in range(n):
        for j in range(m):
            S[i, j] = 1.0 - ned(gt[i], pred[j])
    return S


def _char_ngrams(s: str, n: int = 3) -> dict[str, int]:
    s = re.sub(r"\s+", " ", (s or "").lower()).strip()
    if len(s) < n:
        return {s: 1} if s else {}
    counts: dict[str, int] = {}
    for i in range(len(s) - n + 1):
        g = s[i : i + n]
        counts[g] = counts.get(g, 0) + 1
    return counts


def build_S_tfidf(gt: list[str], pred: list[str]) -> np.ndarray:
    all_texts = list(gt) + list(pred)
    docs = [_char_ngrams(t) for t in all_texts]
    vocab_set: set[str] = set()
    for d in docs:
        vocab_set |= set(d)
    vocab = sorted(vocab_set)
    if not vocab:
        return np.zeros((len(gt), len(pred)), dtype=np.float64)
    vindex = {g: i for i, g in enumerate(vocab)}
    N, V = len(all_texts), len(vocab)
    df = np.zeros(V, dtype=np.float64)
    for d in docs:
        for g in d:
            df[vindex[g]] += 1
    idf = np.log((N + 1) / (df + 1)) + 1.0
    X = np.zeros((N, V), dtype=np.float64)
    for i, d in enumerate(docs):
        for g, c in d.items():
            X[i, vindex[g]] = c
        X[i] *= idf
        nrm = np.linalg.norm(X[i])
        if nrm > 0:
            X[i] /= nrm
    n = len(gt)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        similarity = X[:n] @ X[n:].T
    return np.clip(
        np.nan_to_num(similarity, nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    ).astype(np.float64)


# ── matching + scoring ──

def hungarian(S: np.ndarray) -> tuple[list[int], list[int]]:
    """Maximise similarity, then discard assignments with zero overlap."""
    n, m = S.shape
    if n == 0 or m == 0:
        return [], []
    ri, cj = linear_sum_assignment(-S)
    pairs = [
        (int(i), int(j))
        for i, j in zip(ri, cj)
        if float(S[i, j]) > 0.0
    ]
    return [i for i, _ in pairs], [j for _, j in pairs]


def compute_tau(mg: list[int], mp: list[int]) -> float | None:
    if len(mg) < 2:
        return None
    order = sorted(range(len(mg)), key=lambda t: mg[t])
    g = [mg[t] for t in order]
    p = [mp[t] for t in order]
    tau, _ = kendalltau(g, p)
    return None if (tau is None or np.isnan(tau)) else float(tau)


def compute_wEPR(mg: list[int], mp: list[int], K: int = _K) -> float:
    if len(mg) < 2:
        return 0.0
    pp = {g: p for g, p in zip(mg, mp)}
    sg = sorted(mg)
    num = den = 0.0
    for i, gi in enumerate(sg):
        for off in range(1, K + 1):
            k = i + off
            if k >= len(sg):
                break
            den += 1
            if abs(pp[gi] - pp[sg[k]]) <= K:
                num += 1
    return num / den if den > 0 else 0.0


def jaccard(mg1, mp1, mg2, mp2) -> float:
    s1 = {(g, p) for g, p in zip(mg1, mp1)}
    s2 = {(g, p) for g, p in zip(mg2, mp2)}
    u = len(s1 | s2) or 1
    return len(s1 & s2) / u


# ── GT loader (same as auto_m_order pipeline) ──

def load_gt_texts(omni_json: Path) -> dict[str, list[str]]:
    """Page ID to main-table body-text targets in reading order."""
    data = json.loads(omni_json.read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    for item in data:
        img = (item.get("page_info") or {}).get("image_path") or ""
        stem = Path(img).stem
        dets = item.get("layout_dets") or []
        ro_items = []
        for d in dets:
            if d.get("category_type") not in _TEXTISH_CATEGORIES:
                continue
            order = d.get("order")
            if order is None:
                continue
            if d.get("ignore", False):
                continue
            text = (d.get("text") or "").strip()
            if not text:
                continue
            ro_items.append((int(order), text))
        ro_items.sort(key=lambda x: x[0])
        if ro_items:
            out[stem] = [t for _, t in ro_items]
    return out


# ── main ──

def run_parser(
    parser_name: str,
    gt_by_stem: dict[str, list[str]],
    pred_dir: Path,
    existing_pages: list[dict],
    pred_paths: dict[str, Path] | None = None,
    strip_headings: bool = False,
) -> dict[str, Any]:
    """Run both matchers on exactly the main-table scorable page set."""
    pages_out: list[dict[str, Any]] = []
    n_ok = 0
    t0 = time.time()

    main_records: dict[str, dict[str, Any]] = {}
    for page in existing_pages:
        pid = page.get("page_id")
        mn = page.get("match_ned")
        if (
            pid
            and mn
            and mn.get("n_matched", 0) >= 2
            and mn.get("kendall_tau") is not None
            and mn.get("wEPR_uni_K") is not None
        ):
            main_records[pid] = mn
    page_ids = sorted(main_records)

    for idx, pid in enumerate(page_ids):
        gt_texts = gt_by_stem.get(pid)
        if not gt_texts:
            continue
        if pred_paths is not None:
            pred_path = pred_paths.get(pid)
            if pred_path is None or not pred_path.is_file():
                continue
        else:
            pred_path = pred_dir / f"{pid}.md"
            if not pred_path.is_file():
                continue
        pred_texts = _split_paragraphs(
            pred_path.read_text(encoding="utf-8"),
            strip_headings=strip_headings,
        )
        if not pred_texts:
            continue

        n, m = len(gt_texts), len(pred_texts)

        # NED matching
        S_ned = build_S_ned(gt_texts, pred_texts)
        ng, np_ = hungarian(S_ned)
        tau_ned = compute_tau(ng, np_)
        wEPR_ned = compute_wEPR(ng, np_)

        # TF-IDF matching
        S_tf = build_S_tfidf(gt_texts, pred_texts)
        tg, tp = hungarian(S_tf)
        tau_tf = compute_tau(tg, tp)
        wEPR_tf = compute_wEPR(tg, tp)

        jac = jaccard(ng, np_, tg, tp)

        pages_out.append({
            "page_id": pid,
            "n_gt": n,
            "n_pred": m,
            "ned": {
                "n_matched": len(ng),
                "tau": None if tau_ned is None else round(tau_ned, 6),
                "wEPR": round(wEPR_ned, 6),
            },
            "tfidf": {
                "n_matched": len(tg),
                "tau": None if tau_tf is None else round(tau_tf, 6),
                "wEPR": round(wEPR_tf, 6),
            },
            "pair_jaccard": round(jac, 6),
        })
        n_ok += 1
        if (n_ok % 100 == 0) or n_ok == 1:
            elapsed = time.time() - t0
            print(f"  [{n_ok:5d}] {elapsed:.0f}s  pid={pid}", flush=True)

    elapsed = time.time() - t0
    print(f"  done: {n_ok} pages in {elapsed:.0f}s")

    # ── aggregate ──
    tau_ned_list, tau_tf_list = [], []
    wEPR_ned_list, wEPR_tf_list = [], []
    jac_list = []

    for p in pages_out:
        tn = p["ned"]["tau"]
        tt = p["tfidf"]["tau"]
        wn = p["ned"]["wEPR"]
        wt = p["tfidf"]["wEPR"]
        if tn is not None and tt is not None:
            tau_ned_list.append(tn)
            tau_tf_list.append(tt)
        wEPR_ned_list.append(wn)
        wEPR_tf_list.append(wt)
        jac_list.append(p["pair_jaccard"])

    def safe_spearman(a, b):
        if len(a) < 3:
            return None
        r, _ = spearmanr(a, b)
        return None if (r is None or np.isnan(r)) else round(float(r), 6)

    def r_squared(a, b):
        if len(a) < 3:
            return None
        a, b = np.array(a), np.array(b)
        ss_res = np.sum((a - b) ** 2)
        ss_tot = np.sum((a - np.mean(a)) ** 2)
        if ss_tot < 1e-12:
            return None
        # R^2 as correlation-based
        corr = np.corrcoef(a, b)[0, 1]
        return round(float(corr ** 2), 6) if not np.isnan(corr) else None

    summary = {
        "ned": {
            "mean_tau": round(float(np.mean(tau_ned_list)), 6) if tau_ned_list else None,
            "mean_wEPR": round(float(np.mean(wEPR_ned_list)), 6),
        },
        "tfidf": {
            "mean_tau": round(float(np.mean(tau_tf_list)), 6) if tau_tf_list else None,
            "mean_wEPR": round(float(np.mean(wEPR_tf_list)), 6),
        },
        "cross": {
            "mean_pair_jaccard": round(float(np.mean(jac_list)), 6),
            "spearman_tau_ned_vs_tfidf": safe_spearman(tau_ned_list, tau_tf_list),
            "spearman_wEPR_ned_vs_tfidf": safe_spearman(wEPR_ned_list, wEPR_tf_list),
            "R2_tau_wEPR_ned": r_squared(tau_ned_list, wEPR_ned_list[:len(tau_ned_list)]),
            "R2_tau_wEPR_tfidf": r_squared(tau_tf_list, wEPR_tf_list[:len(tau_tf_list)]),
        },
    }

    main_tau = [main_records[pid]["kendall_tau"] for pid in page_ids]
    main_wepr = [main_records[pid]["wEPR_uni_K"] for pid in page_ids]
    reference = {
        "n_pages": len(page_ids),
        "mean_tau": round(float(np.mean(main_tau)), 6),
        "mean_wEPR": round(float(np.mean(main_wepr)), 6),
    }
    reproduced = {
        "n_pages_diff": n_ok - reference["n_pages"],
        "mean_tau_abs_diff": round(
            abs(summary["ned"]["mean_tau"] - reference["mean_tau"]), 6
        ),
        "mean_wEPR_abs_diff": round(
            abs(summary["ned"]["mean_wEPR"] - reference["mean_wEPR"]), 6
        ),
    }
    reproduced["ok"] = (
        reproduced["n_pages_diff"] == 0
        and reproduced["mean_tau_abs_diff"] <= 1e-6
        and reproduced["mean_wEPR_abs_diff"] <= 1e-6
    )

    return {
        "parser": parser_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "K": _K,
        "n_pages": n_ok,
        "page_policy": "main-table scorable pages",
        "gt_textish_categories": sorted(_TEXTISH_CATEGORIES),
        "main_table_reference": reference,
        "ned_reproduction": reproduced,
        "summary": summary,
        "pages": pages_out,
    }


def shared_summary(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Summarise NED and TF-IDF on pages shared by all parser outputs."""
    page_maps = {
        name: {page["page_id"]: page for page in result["pages"]}
        for name, result in results.items()
    }
    shared = sorted(set.intersection(*(set(pages) for pages in page_maps.values())))
    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "K": _K,
        "n_shared_pages": len(shared),
        "parsers": {},
    }
    for name, pages in page_maps.items():
        parser_report: dict[str, Any] = {}
        for matching in ("ned", "tfidf"):
            tau = [pages[pid][matching]["tau"] for pid in shared]
            wepr = [pages[pid][matching]["wEPR"] for pid in shared]
            parser_report[matching] = {
                "mean_tau": round(float(np.mean(tau)), 6),
                "mean_wEPR": round(float(np.mean(wepr)), 6),
            }
        report["parsers"][name] = parser_report
    for matching in ("ned", "tfidf"):
        report[f"{matching}_tau_order"] = sorted(
            results,
            key=lambda name: report["parsers"][name][matching]["mean_tau"],
            reverse=True,
        )
        report[f"{matching}_wEPR_order"] = sorted(
            results,
            key=lambda name: report["parsers"][name][matching]["mean_wEPR"],
            reverse=True,
        )
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--parser",
        choices=("paddle", "upstage", "mineru", "both", "all"),
        default="both",
    )
    args = ap.parse_args()

    cfg = json.loads(_PATHS.read_text(encoding="utf-8")) if _PATHS.is_file() else {}
    omni_gt = Path(cfg.get("OMNI_GT_JSON", ""))
    if not omni_gt.is_file():
        sys.exit(f"GT not found: {omni_gt}")

    print("Loading GT texts...", flush=True)
    gt_by_stem = load_gt_texts(omni_gt)
    print(f"  {len(gt_by_stem)} pages with reading-order GT")

    result_dir = _ROOT / "result"

    results: dict[str, dict[str, Any]] = {}

    if args.parser in ("paddle", "both", "all"):
        paddle_dirs = [
            Path(cfg.get("OMNI_PADDLE16_PRED_MD", "")),
            Path(cfg.get("OMNI_PADDLE_PRED_MD", "")),
        ]
        paddle_existing = json.loads(
            (result_dir / "auto_m_order_metrics_paddle_all.json").read_text()
        )
        paddle_stems = {
            page["page_id"]
            for page in paddle_existing["pages"]
            if page.get("page_id")
        }
        paddle_paths = build_flat_pred_map(paddle_dirs, paddle_stems)
        print(f"\n=== Paddle 1.6 ({len(paddle_existing['pages'])} pages) ===")
        result = run_parser(
            "paddle16",
            gt_by_stem,
            paddle_dirs[0],
            paddle_existing["pages"],
            pred_paths=paddle_paths,
        )
        out = result_dir / "matching_sensitivity_paddle.json"
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        results["Paddle"] = result
        print(f"  Saved: {out}")
        print(f"  Summary: {json.dumps(result['summary'], indent=2)}")
        print(f"  NED reproduction: {json.dumps(result['ned_reproduction'])}")

    if args.parser in ("upstage", "both", "all"):
        upstage_pred = Path(cfg.get("OMNI_UPSTAGE_PRED_MD", ""))
        upstage_existing = json.loads(
            (result_dir / "auto_m_order_metrics_all1651_upstage.json").read_text()
        )
        print(f"\n=== Upstage ({len(upstage_existing['pages'])} pages) ===")
        result = run_parser("upstage", gt_by_stem, upstage_pred, upstage_existing["pages"])
        out = result_dir / "matching_sensitivity_upstage.json"
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        results["Upstage"] = result
        print(f"  Saved: {out}")
        print(f"  Summary: {json.dumps(result['summary'], indent=2)}")
        print(f"  NED reproduction: {json.dumps(result['ned_reproduction'])}")

    if args.parser in ("mineru", "all"):
        if not _MINERU_PRED_DIR.is_dir():
            sys.exit(f"MinerU pred dir not found: {_MINERU_PRED_DIR}")
        mineru_existing = json.loads(
            (result_dir / "auto_m_order_metrics_mineru_all.json").read_text()
        )
        mineru_pages = mineru_existing["pages"]
        stems = {p["page_id"] for p in mineru_pages if p.get("page_id")}
        pred_paths = build_stem_to_mineru_md(_MINERU_PRED_DIR, stems)
        print(
            f"\n=== MinerU 3.4.4 ({len(mineru_pages)} records, "
            f"{len(pred_paths)} pred files mapped) ==="
        )
        result = run_parser(
            "mineru_3.4.4",
            gt_by_stem,
            _MINERU_PRED_DIR,
            mineru_pages,
            pred_paths=pred_paths,
            strip_headings=True,
        )
        out = result_dir / "matching_sensitivity_mineru.json"
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        results["MinerU"] = result
        print(f"  Saved: {out}")
        print(f"  Summary: {json.dumps(result['summary'], indent=2)}")
        print(f"  NED reproduction: {json.dumps(result['ned_reproduction'])}")

    failed = [
        name for name, result in results.items()
        if not result["ned_reproduction"]["ok"]
    ]
    if failed:
        sys.exit(f"NED reproduction failed for: {', '.join(failed)}")

    if args.parser == "all":
        report = shared_summary(results)
        out = result_dir / "matching_sensitivity_3parser_shared.json"
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"\n=== Three-parser shared set ({report['n_shared_pages']} pages) ===")
        print(json.dumps(report, indent=2))
        print(f"  Saved: {out}")


if __name__ == "__main__":
    main()
