"""
math_studio.py - the shared math checker any agent can call.

No model is loaded here. An agent asks for problems, submits attempts, and
gets a grade plus a per-skill weakness map. Trainer Boy's Math Lab uses the
same checker.

  python math_studio.py                 # http://127.0.0.1:8765
  python math_studio.py --host 0.0.0.0 --token "$MATH_STUDIO_TOKEN"
  GET  /v1/skills
  GET  /v1/exam                         # held-out questions, answers withheld
  POST /v1/problems   {"n": 10, "levels": [1, 3], "source": "gym"|"algebra"|"heldout", "seed": 0}
  POST /v1/grade      {"attempts": [{"id": "...", "response": "..."}]}
  POST /v1/weakness   {"skills": {"fractions": 0.4}}

Answers stay on the server unless the request sets "include_answer": true.
Held-out answers are never included. A stored problem keeps its own gold.
Dynamic problem ids are saved in runs/math-studio/bank.json.
A non-local bind requires --token.
"""

import argparse
import hmac
import json
import os
import threading
import uuid
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import math_gym as G
import math_heldout as H
import math_signal as S

MAX_BATCH = 500
ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BANK = os.path.join(ROOT, "runs", "math-studio", "bank.json")
LOOPBACK = {"127.0.0.1", "::1", "localhost"}


class Bank:
    """Problem ids and gold answers. Dynamic ids are stored on disk and survive a restart.

    Held-out items are reloaded from code so a restart cannot drift from the exam.
    """

    def __init__(self, path=DEFAULT_BANK):
        self.path = path
        self.lock = threading.Lock()
        self.items = {}
        for index, problem in enumerate(H.exam()):
            self.items[f"heldout-{index}"] = problem
        self._load()

    def _load(self):
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8") as handle:
                saved = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(saved, dict):
            return
        for key, problem in saved.items():
            if str(key).startswith("heldout-") or not isinstance(problem, dict):
                continue
            if "question" in problem and "answer" in problem:
                self.items[str(key)] = problem

    def _save(self):
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        dynamic = {key: value for key, value in self.items.items() if not str(key).startswith("heldout-")}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(dynamic, handle)
        os.replace(tmp, self.path)

    def remember(self, problem):
        with self.lock:
            if len(self.items) > 5000:
                for key in list(self.items):
                    if str(key).startswith("heldout-"):
                        continue
                    self.items.pop(key, None)
                    if len(self.items) < 4000:
                        break
            problem_id = f"p-{uuid.uuid4().hex[:12]}"
            self.items[problem_id] = problem
            self._save()
            return problem_id


BANK = Bank()


def _public(problem, problem_id, include_answer):
    item = {
        "id": problem_id,
        "question": problem["question"],
        "skill": problem["skill"],
        "level": problem["level"],
    }
    if include_answer:
        item["answer"] = problem["answer"]
    return item


def problems(n=10, skills=None, levels=(1, 2, 3), seed=0, source="gym", include_answer=False, bank=None):
    """Build a batch. source is gym, algebra, or heldout."""
    bank = bank if bank is not None else BANK
    n = max(1, min(int(n), MAX_BATCH))
    source = source or "gym"
    if source not in ("gym", "algebra", "heldout"):
        raise ValueError("source must be gym, algebra, or heldout")
    if isinstance(levels, int):
        levels = (levels,)
    if source == "heldout":
        if include_answer:
            raise ValueError("held-out answers stay on the server")
        chosen = H.exam()[:n]
        ids = [f"heldout-{i}" for i in range(len(chosen))]
    else:
        skill_list = list(skills) if skills else (list(G.ALGEBRA_SKILLS) if source == "algebra" else None)
        unknown = [skill for skill in (skill_list or []) if skill not in G.SKILLS]
        if unknown:
            raise ValueError("unknown skills: " + ", ".join(unknown))
        level_list = tuple(levels) if levels else (1, 2, 3)
        chosen = G.make_set(n, levels=level_list, skills=skill_list, seed=int(seed))
        ids = [bank.remember(problem) for problem in chosen]
    return [_public(problem, problem_id, include_answer) for problem, problem_id in zip(chosen, ids)]


def _resolve(attempt, bank):
    """A stored problem keeps its own gold. A caller cannot overwrite a banked answer."""
    problem_id = attempt.get("id")
    stored = bank.items.get(problem_id) if problem_id else None
    if stored is not None:
        gold = stored["answer"]
    else:
        gold = attempt.get("answer")
    skill = attempt.get("skill") or (stored or {}).get("skill") or "unknown"
    question = attempt.get("question") or (stored or {}).get("question")
    return gold, skill, question


def grade(attempts, bank=None):
    """Grade attempts. Each needs an id known to the bank, or its own answer."""
    bank = bank if bank is not None else BANK
    attempts = list(attempts or [])[:MAX_BATCH]
    results = []
    by_skill = defaultdict(lambda: [0, 0])
    for attempt in attempts:
        if not isinstance(attempt, dict):
            results.append({"correct": False, "error": "each attempt must be an object"})
            continue
        gold, skill, question = _resolve(attempt, bank)
        if gold is None:
            results.append({"id": attempt.get("id"), "correct": False, "error": "unknown problem; pass id or answer"})
            continue
        response = attempt.get("response") or ""
        correct = bool(G.is_correct(response, gold))
        by_skill[skill][1] += 1
        by_skill[skill][0] += int(correct)
        results.append({
            "id": attempt.get("id"),
            "question": question,
            "skill": skill,
            "correct": correct,
            "boxed": bool(G.has_boxed(response)),
        })
    scored = [row for row in results if "error" not in row]
    skills = {skill: round(correct / total, 3) for skill, (correct, total) in by_skill.items()}
    overall = round(sum(row["correct"] for row in scored) / len(scored), 3) if scored else 0.0
    return {
        "results": results,
        "overall": overall,
        "skills": skills,
        "weakness": S.weakness(skills),
        "graded": len(scored),
    }


def weakness_from_skills(skill_accuracy):
    if not isinstance(skill_accuracy, dict) or not skill_accuracy:
        raise ValueError("skills must be a map of skill name to accuracy between 0 and 1")
    cleaned = {}
    for skill, accuracy in skill_accuracy.items():
        value = float(accuracy)
        if value < 0 or value > 1:
            raise ValueError(f"accuracy for {skill} must be between 0 and 1")
        cleaned[str(skill)] = value
    return S.weakness(cleaned)


def _same_site(headers):
    site = headers.get("Sec-Fetch-Site")
    if site is None:
        return True
    return site in ("same-origin", "none")


def require_local_or_token(host, token):
    """Localhost is open. Any other bind needs a token, or the held-out gold would be exposed."""
    if host in LOOPBACK:
        return
    if not token:
        raise ValueError("refusing a non-local checker with no token")


def token_ok(headers, token):
    if not token:
        return True
    header = headers.get("Authorization") or ""
    supplied = headers.get("X-Math-Studio-Token") or ""
    if header.lower().startswith("bearer "):
        supplied = header[7:].strip()
    if not supplied:
        return False
    return hmac.compare_digest(supplied, token)


def make_handler(bank, token=None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            return

        def _send(self, code, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > 1_000_000:
                raise ValueError("request body is too large")
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def _authorized(self):
            if token_ok(self.headers, token):
                return True
            self._send(401, {"error": "token required"})
            return False

        def do_GET(self):
            if not self._authorized():
                return
            path = self.path.split("?", 1)[0]
            if path == "/v1/skills":
                self._send(200, {"skills": list(G.SKILLS), "algebra": list(G.ALGEBRA_SKILLS), "checker": G.checker_backend()})
                return
            if path == "/v1/exam":
                items = [_public(problem, f"heldout-{i}", False) for i, problem in enumerate(H.exam())]
                self._send(200, {"exam": "heldout", "problems": items})
                return
            if path in ("/", "/health"):
                self._send(200, {"status": "online", "service": "Math Studio checker", "checker": G.checker_backend()})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._authorized():
                return
            if not _same_site(self.headers):
                self._send(403, {"error": "cross-site request refused"})
                return
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
                if path == "/v1/problems":
                    levels = body.get("levels") or [1, 2, 3]
                    self._send(200, {"problems": problems(
                        n=body.get("n", 10),
                        skills=body.get("skills"),
                        levels=levels,
                        seed=body.get("seed", 0),
                        source=body.get("source", "gym"),
                        include_answer=bool(body.get("include_answer")),
                        bank=bank,
                    )})
                    return
                if path == "/v1/grade":
                    self._send(200, grade(body.get("attempts") or [], bank=bank))
                    return
                if path == "/v1/weakness":
                    self._send(200, {"weakness": weakness_from_skills(body.get("skills") or {})})
                    return
                self._send(404, {"error": "not found"})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send(400, {"error": str(exc)})

    return Handler


def serve(host="127.0.0.1", port=8765, bank=None, token=None):
    """Serve until interrupted. A non-local bind requires token."""
    require_local_or_token(host, token)
    httpd = ThreadingHTTPServer((host, port), make_handler(bank or BANK, token=token))
    httpd.serve_forever()
    return httpd


def bind(host="127.0.0.1", port=0, token=None):
    """Bind a server without serving, so a test can run it in a thread. port 0 picks a free port.

    The test bank is memory-only so a test run does not write the shared bank file.
    """
    require_local_or_token(host, token)
    bank = Bank(path=None)
    httpd = ThreadingHTTPServer((host, port), make_handler(bank, token=token))
    return httpd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Math Studio checker for any agent")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", default=None, help="Required when --host is not localhost")
    args = parser.parse_args()
    try:
        require_local_or_token(args.host, args.token)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"--> Math Studio checker on http://{args.host}:{args.port} ({G.checker_backend()})")
    serve(args.host, args.port, token=args.token)
