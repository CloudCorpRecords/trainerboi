"""
math_signal.py - decide what a math round is allowed to learn from.

A group of attempts at one problem teaches something only when the group is
mixed: at least one attempt checks out and at least one does not. Groups that
are all right or all wrong have no contrast, so they are dropped (the same
idea as dynamic sampling). When almost every group is all wrong, there is
nothing for that contrast to grab, and the round instead keeps correct
attempts that show the work so a short format warmup can run.
"""

import re

import math_gym as G


def shows_work(text):
    """True when a reply does more than state a bare answer."""
    body = text or ""
    words = re.findall(r"[A-Za-z0-9']+", body)
    if len(words) >= 25:
        return True
    return bool(re.search(r"(=|therefore|because|\bso\b|\bstep\b)", body, re.I))


def _flags(cands, gold):
    return [bool(G.is_correct(c, gold)) for c in cands]


def classify(problems, completions):
    """Split (problem, attempts) into mixed, all-correct and all-wrong groups."""
    mixed, all_correct, all_wrong = [], [], []
    for problem, cands in zip(problems, completions):
        flags = _flags(cands, problem["answer"])
        row = (problem, list(cands), flags)
        if flags and any(flags) and not all(flags):
            mixed.append(row)
        elif flags and all(flags):
            all_correct.append(row)
        else:
            all_wrong.append(row)
    return mixed, all_correct, all_wrong


def cold_start_rows(problems, completions, keep=2):
    """Correct boxed attempts, shown work first. Longer reasoning is kept ahead of a bare answer."""
    rows = []
    for problem, cands in zip(problems, completions):
        good = [c for c in cands if G.is_correct(c, problem["answer"]) and G.has_boxed(c) and len(c) > 20]
        good = sorted(set(good), key=lambda c: (shows_work(c), len(c.split())), reverse=True)[:keep]
        for c in good:
            rows.append({"messages": [
                {"role": "user", "content": G.prompt_text(problem)},
                {"role": "assistant", "content": c.strip()},
            ]})
    return rows


def learn_plan(problems, completions, min_mixed=8, min_cold=8, keep=2):
    """Choose GRPO on mixed groups, a shown-work warmup, or skip the round."""
    mixed, all_correct, all_wrong = classify(problems, completions)
    stats = {
        "mixed": len(mixed),
        "all_correct": len(all_correct),
        "all_wrong": len(all_wrong),
        "problems": len(problems),
    }
    if len(mixed) >= min_mixed:
        return {
            "mode": "grpo",
            "problems": [problem for problem, _, _ in mixed],
            "rows": [],
            "stats": stats,
        }
    rows = cold_start_rows(problems, completions, keep=keep)
    if len(rows) >= min_cold:
        return {"mode": "cold_start", "problems": [], "rows": rows, "stats": stats}
    return {"mode": "skip", "problems": [], "rows": rows, "stats": stats}


def weakness(skill_accuracy):
    """Practice weights: weak skills are sampled more often. Accuracy is in 0..1."""
    return {skill: round((1.0 - float(acc)) + 0.15, 4) for skill, acc in skill_accuracy.items()}


def score_math_lab(text, gold):
    """Score one attempt. A wrong answer scores 0, boxed or not.

    A correct answer scores 1. A box adds 0.1 and shown work adds 0.15, and
    both bonuses count only when the answer itself is correct.
    """
    if gold is None or not G.is_correct(text, gold):
        return 0.0
    score = 1.0
    if G.has_boxed(text or ""):
        score += 0.1
    if shows_work(text):
        score += 0.15
    return score


def practice_levels(min_level, max_level, mixed_rounds):
    """Open the next level only after a round that had mixed groups to learn from."""
    lo = int(min_level)
    hi = min(int(max_level), lo + max(0, int(mixed_rounds)))
    if hi < lo:
        hi = lo
    return tuple(range(lo, hi + 1))


def format_warmup_rows(problems):
    """Short gold traces that teach the model to finish in \\boxed{}.

    These rows are practice problems, never held-out items. The caller keeps
    them out of both exams.
    """
    rows = []
    for problem in problems:
        answer = str(problem["answer"])
        rows.append({"messages": [
            {"role": "user", "content": G.prompt_text(problem)},
            {"role": "assistant", "content": f"The result is {answer}.\n\\boxed{{{answer}}}"},
        ]})
    return rows
