"""Checker, group filter, held-out exam, and the agent HTTP API.

These tests stay inside the dependency-free suite: sympy is optional, and the
numeric polynomial check covers the algebra the gym generates.
"""
import ast
import argparse
import json
import os
import random
import re
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import math_lab

import math_gym as G
import math_heldout as H
import math_signal as S
import math_studio


class CheckerTest(unittest.TestCase):
    def test_boxed_fraction_decimal_and_units(self):
        self.assertTrue(G.is_correct("working...\n\\boxed{3/4}", "0.75"))
        self.assertTrue(G.is_correct("The answer is 1,200.", "1200"))
        self.assertTrue(G.is_correct("\\boxed{15 cm}", "15"))
        self.assertFalse(G.is_correct("\\boxed{15}", "16"))

    def test_polynomials_match_under_reordering(self):
        self.assertTrue(G.expressions_equal("6x+2", "2+6*x"))
        self.assertTrue(G.expressions_equal("x^2-9", "x**2-9"))
        self.assertTrue(G.expressions_equal("12x^2-2", "12*x**2-2"))
        self.assertTrue(G.expressions_equal("(x+3)(x-3)", "x^2-9"))
        self.assertFalse(G.expressions_equal("6x+2", "6x+3"))
        self.assertTrue(G.is_correct("so the derivative is \\boxed{10x-1}", "10x-1"))

    def test_sympy_agrees_when_installed(self):
        try:
            import sympy  # noqa: F401
        except ImportError:
            self.skipTest("sympy is optional in the dependency-free suite")
        self.assertTrue(G.expressions_equal("(x+3)(x-3)", "x**2-9"))
        self.assertFalse(G.expressions_equal("(x+3)(x-3)", "x**2+9"))

    def test_every_skill_answer_checks_out(self):
        for seed in range(6):
            rng = random.Random(seed)
            for skill in G.SKILLS:
                problem = G.problem(skill, 4, rng)
                boxed = "\\boxed{" + problem["answer"] + "}"
                self.assertTrue(G.is_correct(boxed, problem["answer"]), problem)
                self.assertNotIn(problem["question"], H.questions())

    def test_practice_does_not_include_the_heldout_exam(self):
        batch = G.make_set(400, levels=(1, 2, 3, 4, 5), seed=1)
        self.assertTrue(H.questions().isdisjoint(p["question"] for p in batch))

    def test_heldout_golds_are_accepted(self):
        self.assertGreaterEqual(len(H.exam()), 20)
        for problem in H.exam():
            self.assertTrue(G.is_correct("\\boxed{" + problem["answer"] + "}", problem["answer"]), problem["question"])

    def test_heldout_answers_match_an_independent_calculation(self):
        by_q = {p["question"]: p["answer"] for p in H.exam()}
        expect = {
            "A tank starts full with 240 litres. It leaks 15 litres an hour and a pipe refills 9 litres an hour. How many litres are left after 6 hours?": str(240 - (15 - 9) * 6),
            "Three consecutive integers add up to 72. What is the largest of the three?": "25",
            "A rectangle's length is 4 cm more than its width, and its perimeter is 36 cm. What is its area in square centimetres?": "77",
            "A shop buys a lamp for $40 and sells it for $58. What is the profit as a percent of the buying price?": "45",
            "Two towns are 180 km apart. Cyclists leave at the same time, one from each town, riding toward each other at 15 km/h and 21 km/h. How many hours until they meet?": str(180 // (15 + 21)),
            "The mean of five numbers is 18. Four of the numbers are 12, 15, 20 and 22. What is the fifth number?": str(5 * 18 - (12 + 15 + 20 + 22)),
            "A coat costs $80. The price is reduced by 25 percent, and then $6 is taken off that sale price. What is the final price in dollars?": str(80 * 75 // 100 - 6),
            "A bus holds 46 students and 200 students need a ride. After as many buses as possible are filled, how many students are still waiting?": str(200 % 46),
            "How many 3-digit codes can be made from the digits 1, 2, 3 and 4 if no digit repeats?": str(4 * 3 * 2),
        }
        for question, answer in expect.items():
            self.assertEqual(by_q[question], answer)
        self.assertTrue(G.expressions_equal(by_q["Expand (x + 3)(x - 3) and write the result as a polynomial in x."], "(x+3)(x-3)"))
        self.assertTrue(G.expressions_equal(by_q["The slope of y = 5x^2 - x is its derivative. Write that derivative as a polynomial in x."], "10*x-1"))

    def test_generated_algebra_matches_the_question(self):
        rng = random.Random(11)
        for _ in range(30):
            question, root = G.g_quadratic(rng, 4)
            equation = question.split("The equation ", 1)[1].split(" = 0", 1)[0]
            node = ast.parse(G._python_expr(equation), mode="eval")
            self.assertEqual(G._eval_expr(node.body, {"x": G.Fraction(int(root))}), 0)

            question, answer = G.g_simplify(rng, 4)
            match = re.search(r"\((\d+)x \+ (\d+)\)/(\d+)", question)
            coef, const, divisor = (int(match.group(i)) for i in (1, 2, 3))
            self.assertEqual(coef % divisor, 0)
            self.assertEqual(const % divisor, 0)
            self.assertEqual(answer, f"{coef // divisor}x+{const // divisor}")

            question, answer = G.g_derivative(rng, 4)
            match = re.search(r"(\d+)x\^(\d+) \+ (\d+)x", question)
            coef, power, linear = (int(match.group(i)) for i in (1, 2, 3))
            deriv_power = power - 1
            expect = f"{coef * power}x+{linear}" if deriv_power == 1 else f"{coef * power}x^{deriv_power}+{linear}"
            self.assertEqual(answer, expect)


class SignalTest(unittest.TestCase):
    def _problem(self, answer="4"):
        return {"question": "What is 2 + 2?", "answer": answer, "skill": "addition & subtraction", "level": 1}

    def test_mixed_groups_are_kept_and_uniform_groups_are_dropped(self):
        problems = [self._problem(), self._problem(), self._problem("9")]
        completions = [
            ["\\boxed{4}", "\\boxed{5}"],
            ["\\boxed{4}", "\\boxed{4}"],
            ["\\boxed{1}", "\\boxed{2}"],
        ]
        plan = S.learn_plan(problems, completions, min_mixed=1, min_cold=8)
        self.assertEqual(plan["mode"], "grpo")
        self.assertEqual(len(plan["problems"]), 1)
        self.assertEqual(plan["stats"]["all_correct"], 1)
        self.assertEqual(plan["stats"]["all_wrong"], 1)

    def test_cold_start_prefers_shown_work_over_a_short_answer(self):
        short = "The final answer is \\boxed{4}."
        shown = "I add the ones and then the tens, so the total is \\boxed{4}."
        self.assertGreater(len(short), 20)
        self.assertTrue(S.shows_work(shown))
        self.assertFalse(S.shows_work(short))
        rows = S.cold_start_rows([self._problem()], [[short, shown]], keep=1)
        self.assertEqual(len(rows), 1)
        self.assertIn("tens", rows[0]["messages"][1]["content"])

    def test_weak_skills_get_more_weight(self):
        weights = S.weakness({"fractions": 0.2, "addition & subtraction": 0.9})
        self.assertGreater(weights["fractions"], weights["addition & subtraction"])

    def test_one_attempt_cannot_be_a_mixed_group(self):
        plan = S.learn_plan([self._problem()], [["\\boxed{4}"]], min_mixed=1, min_cold=1)
        self.assertEqual(plan["stats"]["mixed"], 0)
        self.assertNotEqual(plan["mode"], "grpo")


class ResumeTest(unittest.TestCase):
    def _args(self, name, resume, model="org/base"):
        return argparse.Namespace(name=name, model=model, rounds=1, resume=resume)

    def tearDown(self):
        shutil.rmtree(os.path.join(math_lab.ROOT, "runs", "unit-resume-math"), ignore_errors=True)

    def test_resume_restores_the_adapter_and_anchor(self):
        first = math_lab.Lab(self._args("unit-resume-math", False))
        first.s["adapter"] = os.path.join(math_lab.ROOT, "runs", "unit-resume-math", "round1", "final")
        first.s["anchor_model"] = "org/original"
        first.s["heldout_baseline"] = {"overall": 0.25}
        first.s["rounds"] = [{"round": 0, "overall": 0.4, "skills": {}}]
        first.save()
        again = math_lab.Lab(self._args("unit-resume-math", True, model="org/other"))
        self.assertEqual(again.s["adapter"], first.s["adapter"])
        self.assertEqual(again.s["anchor_model"], "org/original")
        self.assertEqual(again.s["heldout_baseline"]["overall"], 0.25)

    def test_old_run_without_an_adapter_keeps_the_merged_checkpoint(self):
        first = math_lab.Lab(self._args("unit-resume-math", False))
        merged = os.path.join(math_lab.ROOT, "runs", "unit-resume-math", "round1", "merged")
        first.s.pop("adapter", None)
        first.s["current_model"] = merged
        first.s["anchor_model"] = "org/original"
        first.s["rounds"] = [{"round": 1, "overall": 0.5, "skills": {}}]
        first.save()
        again = math_lab.Lab(self._args("unit-resume-math", True))
        self.assertEqual(again.s["anchor_model"], merged)
        self.assertFalse(again.s.get("adapter"))


class AgentApiTest(unittest.TestCase):
    def setUp(self):
        self.httpd = math_studio.bind("127.0.0.1", 0)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3)

    def _json(self, method, path, payload=None, headers=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        for key, value in (headers or {}).items():
            req.add_header(key, value)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_problem_then_grade_hides_the_answer(self):
        status, body = self._json("POST", "/v1/problems", {"n": 3, "seed": 2, "source": "algebra"})
        self.assertEqual(status, 200)
        self.assertEqual(len(body["problems"]), 3)
        self.assertNotIn("answer", body["problems"][0])
        problem = body["problems"][0]
        # A wrong attempt, then we confirm the bank still knows the gold.
        status, graded = self._json("POST", "/v1/grade", {"attempts": [{"id": problem["id"], "response": "\\boxed{0}"}]})
        self.assertEqual(status, 200)
        self.assertIn("correct", graded["results"][0])
        self.assertNotIn("answer", graded["results"][0])
        self.assertIn("weakness", graded)
        self.assertIn(problem["skill"], graded["skills"])

    def test_heldout_exam_can_be_graded_by_id(self):
        status, body = self._json("GET", "/v1/exam")
        self.assertEqual(status, 200)
        first = body["problems"][0]
        self.assertTrue(first["id"].startswith("heldout-"))
        self.assertNotIn("answer", first)
        status, graded = self._json("POST", "/v1/grade", {"attempts": [{
            "id": first["id"],
            "response": "\\boxed{" + H.exam()[0]["answer"] + "}",
        }]})
        self.assertEqual(status, 200)
        self.assertTrue(graded["results"][0]["correct"])

    def test_cross_site_write_is_refused(self):
        status, body = self._json("POST", "/v1/problems", {"n": 1}, headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(status, 403)
        self.assertIn("error", body)

    def test_unknown_source_is_rejected(self):
        status, body = self._json("POST", "/v1/problems", {"source": "contest"})
        self.assertEqual(status, 400)
        self.assertIn("source", body["error"])

    def test_heldout_answers_are_not_handed_out(self):
        status, body = self._json("POST", "/v1/problems", {"source": "heldout", "include_answer": True})
        self.assertEqual(status, 400)
        self.assertIn("held-out", body["error"])

    def test_health_names_the_checker(self):
        status, body = self._json("GET", "/health")
        self.assertEqual(status, 200)
        self.assertIn(body["checker"], ("sympy", "numeric"))


class RewardAndCurriculumTest(unittest.TestCase):
    def test_wrong_answers_score_zero_even_when_boxed_or_long(self):
        self.assertEqual(S.score_math_lab("\\boxed{5}", "4"), 0.0)
        long_wrong = "so I write a long explanation and still finish with \\boxed{5}"
        self.assertEqual(S.score_math_lab(long_wrong, "4"), 0.0)

    def test_bonuses_count_only_on_a_correct_answer(self):
        bare = S.score_math_lab("4", "4")
        boxed = S.score_math_lab("\\boxed{4}", "4")
        shown = S.score_math_lab("I add the ones and then the tens, so the total is \\boxed{4}.", "4")
        self.assertGreater(boxed, bare)
        self.assertGreater(shown, boxed)

    def test_levels_climb_only_after_mixed_rounds(self):
        self.assertEqual(S.practice_levels(1, 2, 0), (1,))
        self.assertEqual(S.practice_levels(1, 2, 1), (1, 2))
        self.assertEqual(S.practice_levels(1, 2, 5), (1, 2))

    def test_format_warmup_is_a_correct_boxed_answer(self):
        problem = G.problem("addition & subtraction", 1, random.Random(0))
        rows = S.format_warmup_rows([problem])
        self.assertTrue(G.is_correct(rows[0]["messages"][1]["content"], problem["answer"]))
        self.assertTrue(G.has_boxed(rows[0]["messages"][1]["content"]))
        self.assertNotIn(problem["question"], H.questions())

    def test_a_trained_round_is_graded_before_it_is_trained_again(self):
        self.assertEqual(math_lab.loop_start([], 1), ("baseline", 0))
        baseline = [{"round": 0, "exam_state": "done", "overall": 0.1, "skills": {}}]
        self.assertEqual(math_lab.loop_start(baseline, 1), ("train", 1))
        pending = baseline + [{"round": 1, "exam_state": "pending"}]
        self.assertEqual(math_lab.loop_start(pending, 1), ("grade", 1))
        finished = baseline + [{"round": 1, "exam_state": "done", "overall": 0.2}]
        self.assertEqual(math_lab.loop_start(finished, 1), ("finish", None))


class CheckerHardeningTest(unittest.TestCase):
    def test_a_caller_cannot_replace_a_stored_answer(self):
        bank = math_studio.Bank(path=None)
        real = H.exam()[0]["answer"]
        forged = math_studio.grade([{"id": "heldout-0", "answer": "0", "response": "\\boxed{0}"}], bank=bank)
        self.assertFalse(forged["results"][0]["correct"])
        honest = math_studio.grade([{"id": "heldout-0", "answer": "0", "response": "\\boxed{" + real + "}"}], bank=bank)
        self.assertTrue(honest["results"][0]["correct"])

    def test_bank_survives_a_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bank.json")
            first = math_studio.Bank(path)
            problem = {"question": "What is 2 + 2?", "answer": "4", "skill": "addition & subtraction", "level": 1}
            problem_id = first.remember(problem)
            second = math_studio.Bank(path)
            graded = math_studio.grade([{"id": problem_id, "response": "\\boxed{4}"}], bank=second)
            self.assertTrue(graded["results"][0]["correct"])
            with open(path, encoding="utf-8") as handle:
                self.assertNotIn("heldout-0", json.load(handle))

    def test_non_local_bind_requires_a_token(self):
        math_studio.require_local_or_token("127.0.0.1", None)
        math_studio.require_local_or_token("0.0.0.0", "secret")
        with self.assertRaises(ValueError):
            math_studio.require_local_or_token("0.0.0.0", None)

    def test_token_check(self):
        self.assertTrue(math_studio.token_ok({}, None))
        self.assertFalse(math_studio.token_ok({}, "secret"))
        self.assertTrue(math_studio.token_ok({"Authorization": "Bearer secret"}, "secret"))
        self.assertFalse(math_studio.token_ok({"Authorization": "Bearer other"}, "secret"))


if __name__ == "__main__":
    unittest.main()
