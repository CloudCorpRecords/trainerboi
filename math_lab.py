"""
math_lab.py - Verified self-improvement for maths ("Math Lab").

A short run is the default: one round, a small scout, levels 1–2. The held-out exam
is the result. The gym exam only steers practice.

Each round:  1) grade the gym exam and the held-out exam with the adapter still on
             2) scout a small set of new problems aimed at the weak skills
             3) keep groups that contain both a correct and an incorrect attempt
             4) GRPO on those groups, with the original model as the KL anchor
             5) merge the adapter once, when the run finishes

The first run writes a short format warmup so a small model learns to finish in
\\boxed{}. When too few groups are mixed, the round uses correct attempts that
show the work. All-correct and all-wrong groups are dropped. Difficulty climbs
only after a round that still had mixed groups.

  python math_lab.py --model Qwen/Qwen2.5-0.5B-Instruct --name math1
"""

import os
import re
import sys
import json
import time
import random
import argparse
import subprocess
import traceback
from collections import defaultdict

import math_gym as G
import math_heldout as H
import math_signal as S

ROOT = os.path.dirname(os.path.abspath(__file__))
FORMAT_WARMUP_N = 24


class Lab:
    def __init__(self, args):
        self.a = args
        self.dir = os.path.join(ROOT, "runs", args.name)
        self.mdir = os.path.join(self.dir, "math")
        os.makedirs(self.mdir, exist_ok=True)
        self.s = {"pid": os.getpid(), "state": "running", "phase": "Starting", "started_at": time.time(), "model": args.model,
                  "rounds_total": args.rounds, "rounds": [], "exam": [], "error": None, "config": vars(args), "kept": 0}
        prev = os.path.join(self.mdir, "status.json")
        if args.resume and os.path.exists(prev):
            try:
                with open(prev, encoding="utf-8") as f:
                    old = json.load(f)
                for k in ("rounds", "kept", "baseline", "current_model", "latest", "recoveries",
                          "adapter", "anchor_model", "heldout_baseline", "heldout_latest",
                          "format_warmup", "warmup_questions", "commands", "heldout_ids",
                          "heldout_n", "seed", "per_skill", "exam_size", "checker"):
                    if k in old:
                        self.s[k] = old[k]
                self.s["started_at"] = old.get("started_at", self.s["started_at"])
            except Exception:
                pass
        self.s["anchor_model"] = self.s.get("anchor_model") or args.model
        if not self.s.get("adapter") and self.s.get("current_model"):
            # A run from before adapters were kept has only a merged checkpoint.
            # Keep training on that checkpoint so a resume does not throw away finished rounds.
            self.s["anchor_model"] = self.s["current_model"]
        self.save()

    def save(self):
        self.s["updated_at"] = time.time()
        tmp = os.path.join(self.mdir, "status.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.s, f)
        for _ in range(5):
            try:
                os.replace(tmp, os.path.join(self.mdir, "status.json"))
                break
            except PermissionError:
                time.sleep(0.05)

    def phase(self, text, **extra):
        print(f"--> {text}", flush=True)
        self.s["phase"] = text
        self.s.update(extra)
        self.save()


# ------------------------------------------------------------------------------------------------ model helpers
def load(model_path):
    import device_utils
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, attn_implementation="sdpa",
                                                 **device_utils.model_load_kwargs()).eval()
    return tok, device_utils.to_device(model)


def free(model):
    import device_utils
    del model
    device_utils.empty_cache()


def load_exam(model_path, adapter=None):
    """Load the anchor, with the LoRA on top when a round has one.

    Grading uses this directly. A full merged copy is written once, at the end,
    so chat and export have a plain model folder.
    """
    tok, model = load(model_path)
    if not adapter:
        return tok, model
    from peft import PeftModel
    import device_utils
    model = PeftModel.from_pretrained(model, adapter).eval()
    return tok, device_utils.to_device(model)


def loop_start(rounds, rounds_total):
    """What the loop should do next.

    A round that finished training and has not been graded yet is graded before
    any new training, so a crash during the exam does not train that round again.
    """
    if not rounds:
        return "baseline", 0
    if rounds[-1].get("exam_state") == "pending":
        return "grade", rounds[-1]["round"]
    nxt = len(rounds)
    if nxt > rounds_total:
        return "finish", None
    return "train", nxt


def run_train(lab, cmd, log_path, env):
    """Run one trainer subprocess. On a GPU error, cool down and retry a smaller run."""
    import friendly_errors
    import gpu_guard
    gpu_guard.wait_until_cool(66)
    for attempt in range(1, 5):
        with open(log_path, "w", encoding="utf-8") as log:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
        if rc == 0:
            return
        tail = open(log_path, encoding="utf-8", errors="replace").read()[-2500:]
        kind = (friendly_errors.explain(tail) or {}).get("key")
        if attempt == 4 or kind not in ("gpu_hw", "oom"):
            raise RuntimeError(f"Training failed:\n{tail}")
        lab.phase(f"The GPU hit an error ({kind}); cooling down and retrying ({attempt}/3)")
        if kind == "oom" and "--max_completion" in cmd:
            slot = cmd.index("--max_completion") + 1
            cmd[slot] = str(max(64, int(cmd[slot]) // 2))
        elif kind == "oom" and "--batch_size" in cmd:
            cmd[cmd.index("--batch_size") + 1] = "2"
            if "--grad_accum" in cmd:
                cmd[cmd.index("--grad_accum") + 1] = "8"
        gpu_guard.wait_until_cool(62)


def generate(tok, model, prompts, k=1, temperature=0.0, max_new=320, bs=24, guard=None, progress=None):
    """-> list (per prompt) of k completion strings."""
    import torch
    out = []
    for i in range(0, len(prompts), bs):
        if guard:
            guard.maybe_cool()
        chunk = prompts[i:i + bs]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=0.95, num_return_sequences=k, remove_invalid_values=True)
        else:
            kw.update(do_sample=False)
        with torch.no_grad():
            seq = model.generate(**enc, **kw)
        dec = tok.batch_decode(seq[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        per = k if temperature > 0 else 1
        out += [dec[j * per:(j + 1) * per] for j in range(len(chunk))]
        if progress:
            progress(min(i + bs, len(prompts)), len(prompts))
    return out


def out_dir_rel(args, rnd):
    return os.path.join("runs", args.name, f"round{rnd}")


def _round_record(res, held, kept=0, extra=None):
    record = {"round": extra.get("round", 0) if extra else 0,
              **{k: res[k] for k in ("label", "overall", "skills", "boxed_pct")},
              "heldout": held["overall"], "heldout_boxed_pct": held["boxed_pct"], "kept": kept}
    if extra:
        record.update(extra)
    return record


def run_exam(lab, tok, model, exam, label, guard):
    """Greedy accuracy per skill on the fixed exam."""
    def prog(d, t):
        lab.phase(f"{label}: exam {d}/{t}")
    outs = generate(tok, model, [G.prompt_text(p) for p in exam], k=1, temperature=0.0, max_new=lab.a.max_new, guard=guard, progress=prog)
    by = defaultdict(lambda: [0, 0])
    boxed = 0
    for p, o in zip(exam, outs):
        ok = G.is_correct(o[0], p["answer"])
        by[p["skill"]][0] += ok
        by[p["skill"]][1] += 1
        boxed += G.has_boxed(o[0])
    skills = {s: round(c / max(n, 1), 3) for s, (c, n) in by.items()}
    overall = round(sum(c for c, _ in by.values()) / max(len(exam), 1), 3)
    return {"label": label, "overall": overall, "skills": skills, "boxed_pct": round(boxed / max(len(exam), 1), 3),
            "samples": [{"q": p["question"], "gold": p["answer"], "out": o[0][-400:], "ok": G.is_correct(o[0], p["answer"])}
                        for p, o in list(zip(exam, outs))[:6]]}


# ------------------------------------------------------------------------------------------------ main loop
def main(a):
    lab = Lab(a)
    try:
        _main(lab, a)
        lab.s.update(state="done", phase="Finished")
    except KeyboardInterrupt:
        lab.s.update(state="stopped", phase="Stopped")
        raise
    except Exception as e:
        lab.s.update(state="error", phase="Crashed", error=f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")
        lab.save()
        raise
    lab.save()


def _main(lab, a):
    from gpu_guard import ThermalGuard
    guard = ThermalGuard(max_temp=min(76.0, float(os.environ.get("TB_MAX_GPU_TEMP", 76)) or 76.0), hysteresis=8.0, check_every_s=1.0)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONWARNINGS="ignore")
    from_disk = bool(lab.s["rounds"])
    seed = lab.s.get("seed", a.seed)
    lab.s["seed"] = seed
    heldout = H.exam()
    lab.s["heldout_ids"] = [f"heldout-{i}" for i in range(len(heldout))]
    lab.s["heldout_n"] = len(heldout)
    lab.s["checker"] = G.checker_backend()
    anchor = lab.s["anchor_model"]
    exam_levels = tuple(range(a.min_level, a.max_level + 1))
    if from_disk and lab.s.get("exam_size"):
        per_skill = max(1, round(lab.s["exam_size"] / max(len(G.SKILLS), 1)))
    else:
        per_skill = 2 if a.exam <= 0 else max(1, a.exam // len(G.SKILLS))
    lab.s["per_skill"] = per_skill
    exam = []
    for i, skill in enumerate(G.SKILLS):
        rng = random.Random(1000 + i + seed * 17)
        seen = set()
        tries = 0
        while len([p for p in exam if p["skill"] == skill]) < per_skill and tries < per_skill * 40:
            tries += 1
            problem = G.problem(skill, rng.choice(exam_levels), rng)
            if problem["question"] not in seen:
                seen.add(problem["question"])
                exam.append(problem)
    random.Random(7 + seed).shuffle(exam)
    lab.s["exam_size"] = len(exam)
    exam_q = {p["question"] for p in exam} | H.questions()
    tok, model = None, None

    def unload():
        nonlocal tok, model
        if model is not None:
            free(model)
            tok, model = None, None

    def ensure_loaded():
        nonlocal tok, model
        if model is None:
            lab.phase("Loading model" + (" (continuing after a GPU hiccup)" if from_disk else ""))
            tok, model = load_exam(anchor, lab.s.get("adapter"))

    def grade_record(record, gym_label, held_label):
        ensure_loaded()
        res = run_exam(lab, tok, model, exam, gym_label, guard)
        held = run_exam(lab, tok, model, heldout, held_label, guard)
        record.update({
            "label": res["label"], "overall": res["overall"], "skills": res["skills"], "boxed_pct": res["boxed_pct"],
            "heldout": held["overall"], "heldout_boxed_pct": held["boxed_pct"], "exam_state": "done",
        })
        lab.s["latest"] = res
        lab.s["heldout_latest"] = held
        if record.get("round") == 0:
            lab.s["baseline"] = res
            lab.s["heldout_baseline"] = held
        lab.save()
        return res

    def maybe_warmup():
        if lab.s.get("adapter") or lab.s.get("format_warmup"):
            return
        if from_disk and lab.s.get("current_model"):
            return
        blocked = exam_q | set(lab.s.get("warmup_questions") or [])
        pool = [p for p in G.make_set(FORMAT_WARMUP_N + 8, levels=(a.min_level,), seed=seed + 3) if p["question"] not in blocked]
        pool = pool[:FORMAT_WARMUP_N]
        if len(pool) < 8:
            lab.phase("Format warmup skipped: not enough fresh easy problems")
            lab.s["format_warmup"] = {"skipped": True}
            lab.save()
            return
        rows = S.format_warmup_rows(pool)
        data_path = os.path.join(lab.mdir, "warmup.jsonl")
        with open(data_path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        rel = os.path.join("runs", a.name, "warmup")
        steps = 30
        cmd = [sys.executable, "-u", "train_llm_sft.py", "--model", anchor, "--dataset", data_path, "--backend", "hf",
               "--mode", "lora", "--max_steps", str(steps), "--batch_size", "4", "--grad_accum", "4",
               "--lr", str(a.lr), "--max_seq_len", "768", "--lora_r", "16", "--lora_alpha", "32",
               "--save_steps", "100000", "--sample_every", "0", "--eval_ratio", "0.0",
               "--output_dir", rel]
        lab.phase(f"Format warmup: {len(rows)} easy problems, so answers land in a box")
        unload()
        run_train(lab, cmd, os.path.join(lab.mdir, "warmup.log"), env)
        lab.s["adapter"] = os.path.join(ROOT, rel, "final")
        lab.s["format_warmup"] = {"problems": len(rows), "steps": steps, "command": cmd}
        lab.s["warmup_questions"] = [p["question"] for p in pool]
        lab.s.setdefault("commands", []).append({"round": "warmup", "cmd": cmd})
        lab.save()

    while True:
        action, rnd = loop_start(lab.s["rounds"], a.rounds)
        if action == "finish":
            break
        if action == "baseline":
            record = {"round": 0, "learn": "baseline", "exam_state": "pending", "kept": 0}
            lab.s["rounds"].append(record)
            grade_record(record, "Before training", "Held-out, before training")
            unload()
            continue
        if action == "train":
            maybe_warmup()
            done = [r for r in lab.s["rounds"] if r.get("exam_state") != "pending" and "skills" in r]
            weights = S.weakness(done[-1]["skills"]) if done else {skill: 1.0 for skill in G.SKILLS}
            mixed_done = sum(1 for r in lab.s["rounds"] if r.get("learn") == "grpo" and r.get("exam_state") != "pending" and (r.get("mixed") or 0) >= a.min_mixed)
            lv = S.practice_levels(a.min_level, a.max_level, mixed_done)
            blocked = exam_q | set(lab.s.get("warmup_questions") or [])
            lab.phase(f"Round {rnd}/{a.rounds}: writing practice problems")
            probs = [p for p in G.make_set(a.problems, levels=lv, weights=weights, seed=rnd * 101 + 5 + seed) if p["question"] not in blocked]
            attempts = max(2, a.samples)
            ensure_loaded()
            lab.phase(f"Round {rnd}/{a.rounds}: solving {len(probs)} problems × {attempts} attempts")
            outs = generate(tok, model, [G.prompt_text(p) for p in probs], k=attempts, temperature=a.temperature, max_new=a.max_new,
                            bs=max(4, 96 // attempts), guard=guard,
                            progress=lambda done_n, total: lab.phase(f"Round {rnd}/{a.rounds}: practising {done_n}/{total} problems"))
            plan = S.learn_plan(probs, outs, min_mixed=a.min_mixed, keep=a.keep_per_problem)
            stats = plan["stats"]
            lab.phase(
                f"Round {rnd}/{a.rounds}: {stats['mixed']} mixed groups, {stats['all_correct']} all correct, {stats['all_wrong']} all wrong",
                last_round={"round": rnd, "problems": len(probs), **stats, "levels": list(lv), "learn": plan["mode"]},
            )
            if plan["mode"] == "skip":
                lab.phase(f"Round {rnd}: no mixed groups and too few correct attempts to warm up on - stopping early")
                unload()
                break
            data_path = os.path.join(lab.mdir, f"round{rnd}.jsonl")
            if plan["mode"] == "grpo":
                rows = [{"prompt": G.prompt_text(p), "answer": p["answer"]} for p in plan["problems"]]
                kept = len(rows)
                steps = max(30, min(160, kept * 2))
                generations = max(2, a.samples)
                phase = f"Round {rnd}/{a.rounds}: GRPO on {kept} mixed problems ({steps} steps), anchored to the starting model"
                cmd = [sys.executable, "-u", "train_llm_grpo.py", "--model", anchor, "--dataset", "math_lab",
                       "--dataset_file", data_path, "--reward", "math_lab", "--num_generations", str(generations),
                       "--max_completion", str(a.max_new), "--max_steps", str(steps), "--batch_size", "1",
                       "--grad_accum", "4", "--lr", str(a.grpo_lr), "--lora_r", "16", "--save_steps", "100000",
                       "--sample_every", "0", "--output_dir", out_dir_rel(a, rnd)]
            else:
                rows = plan["rows"]
                random.Random(rnd + seed).shuffle(rows)
                kept = len(rows)
                steps = max(30, min(200, int(kept * a.epochs / 8)))
                phase = f"Round {rnd}/{a.rounds}: warmup on {kept} correct attempts that show the work ({steps} steps)"
                cmd = [sys.executable, "-u", "train_llm_sft.py", "--model", anchor, "--dataset", data_path, "--backend", "hf",
                       "--mode", "lora", "--max_steps", str(steps), "--batch_size", "4", "--grad_accum", "4",
                       "--lr", str(a.lr), "--max_seq_len", "768", "--lora_r", "32", "--lora_alpha", "64",
                       "--save_steps", "100000", "--sample_every", "0", "--eval_ratio", "0.02",
                       "--output_dir", out_dir_rel(a, rnd)]
            if lab.s.get("adapter"):
                cmd += ["--init_adapter", lab.s["adapter"]]
            with open(data_path, "w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            lab.phase(phase)
            unload()
            run_train(lab, cmd, os.path.join(lab.mdir, f"round{rnd}.log"), env)
            record = {
                "round": rnd, "exam_state": "pending", "learn": plan["mode"], "kept": kept,
                "mixed": stats["mixed"], "all_correct": stats["all_correct"], "all_wrong": stats["all_wrong"],
                "levels": list(lv), "command": cmd,
            }
            lab.s["rounds"].append(record)
            lab.s["adapter"] = os.path.join(ROOT, out_dir_rel(a, rnd), "final")
            lab.s["kept"] = lab.s.get("kept", 0) + kept
            lab.s.setdefault("commands", []).append({"round": rnd, "cmd": cmd})
            lab.save()
        record = lab.s["rounds"][-1]
        if rnd == 0:
            grade_record(record, "Before training", "Held-out, before training")
        else:
            grade_record(record, f"After round {rnd}", f"Held-out, after round {rnd}")

    unload()
    if lab.s.get("adapter"):
        merged = os.path.join(ROOT, "runs", a.name, "merged")
        lab.phase("Merging the adapter into a model you can chat with")
        rc = subprocess.run([sys.executable, "merge_lora.py", "--adapter", lab.s["adapter"], "--out", merged], cwd=ROOT,
                            capture_output=True, text=True, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if rc.returncode != 0:
            raise RuntimeError("Merge failed:\n" + (rc.stderr or "")[-1200:])
        lab.s["final_model"] = merged
        lab.s["current_model"] = merged
    else:
        lab.s["final_model"] = anchor
    lab.phase("Finished", final_model=lab.s["final_model"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Math Lab: verified self-improvement")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--name", default=f"math-{time.strftime('%m%d-%H%M')}")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--problems", type=int, default=64, help="scout problems per round; only mixed groups are trained")
    p.add_argument("--samples", type=int, default=4, help="attempts per problem")
    p.add_argument("--keep_per_problem", type=int, default=2)
    p.add_argument("--exam", type=int, default=0, help="0 = two gym questions per skill. The held-out exam is the result.")
    p.add_argument("--min_level", type=int, default=1)
    p.add_argument("--max_level", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max_new", type=int, default=320)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-4, help="Learning rate for a cold-start warmup")
    p.add_argument("--grpo_lr", type=float, default=5e-6, help="Learning rate for the GRPO learn step")
    p.add_argument("--min_mixed", type=int, default=8, help="Mixed groups required before a round runs GRPO")
    p.add_argument("--seed", type=int, default=0, help="Seed for the gym exam and the scout. The held-out exam does not use it.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.child:
        main(args)
    else:
        # Supervisor: a hot laptop GPU can corrupt the CUDA context mid-run. Restart the worker after a cool-down; it resumes at the
        # last finished round (the merged model is saved each round).
        import gpu_guard
        from friendly_errors import explain
        argv = [x for x in sys.argv[1:] if x != "--resume"]
        for attempt in range(1, 5):
            rc = subprocess.call([sys.executable, "-u", os.path.abspath(__file__), *argv, "--child"] + (["--resume"] if attempt > 1 else []))
            if rc == 0:
                break
            try:
                with open(os.path.join(ROOT, "runs", args.name, "math", "status.json"), encoding="utf-8") as f:
                    err = json.load(f).get("error") or ""
            except Exception:
                err = ""
            kind = (explain(err) or {}).get("key")
            if kind not in ("gpu_hw", "oom") or attempt == 4:
                sys.exit(rc)
            print(f"--> GPU error ({kind}); cooling down, then resuming (retry {attempt}/3)", flush=True)
            gpu_guard.wait_until_cool(62)
        sys.exit(0 if rc == 0 else rc)
