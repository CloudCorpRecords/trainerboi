"""
math_heldout.py - a fixed exam the practice gym did not write.

Math Lab's own exam is drawn from math_gym, so a model can get better at that
generator without getting better at anything else. These items are hand-written,
use different wording from the gym templates, and stay out of practice.
Answers are exact. Expression answers are polynomials in x.
"""

HOLDOUT = [
    {
        "skill": "held-out",
        "level": 3,
        "question": "A tank starts full with 240 litres. It leaks 15 litres an hour and a pipe refills 9 litres an hour. How many litres are left after 6 hours?",
        "answer": "204",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "Three consecutive integers add up to 72. What is the largest of the three?",
        "answer": "25",
    },
    {
        "skill": "held-out",
        "level": 3,
        "question": "A rectangle's length is 4 cm more than its width, and its perimeter is 36 cm. What is its area in square centimetres?",
        "answer": "77",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "A shop buys a lamp for $40 and sells it for $58. What is the profit as a percent of the buying price?",
        "answer": "45",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "Two towns are 180 km apart. Cyclists leave at the same time, one from each town, riding toward each other at 15 km/h and 21 km/h. How many hours until they meet?",
        "answer": "5",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "A recipe uses 3 cups of flour to make 24 cookies. How many cups of flour are needed for 40 cookies?",
        "answer": "5",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "The mean of five numbers is 18. Four of the numbers are 12, 15, 20 and 22. What is the fifth number?",
        "answer": "21",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "A number is tripled, then 8 is subtracted, and the result is 43. What was the number?",
        "answer": "17",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "Sam's age is 4 years more than twice Rio's age. Together they are 28. How old is Rio?",
        "answer": "8",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "A coat costs $80. The price is reduced by 25 percent, and then $6 is taken off that sale price. What is the final price in dollars?",
        "answer": "54",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "Red and blue beads are in the ratio 3 to 5. There are 24 beads altogether. How many are blue?",
        "answer": "15",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "A printer prints 12 pages a minute. How many minutes does it take to print 90 pages? Give the answer as a fraction in lowest terms.",
        "answer": "15/2",
    },
    {
        "skill": "held-out",
        "level": 3,
        "question": "A right triangle has legs of 9 cm and 12 cm. How long is the hypotenuse in centimetres?",
        "answer": "15",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "Each term after the first is three times the one before it. The first four terms are 2, 6, 18 and 54. What is the fifth term?",
        "answer": "162",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "A fair coin is flipped twice. What is the probability of two heads? Give a fraction in lowest terms.",
        "answer": "1/4",
    },
    {
        "skill": "held-out",
        "level": 3,
        "question": "How many 3-digit codes can be made from the digits 1, 2, 3 and 4 if no digit repeats?",
        "answer": "24",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "A bus holds 46 students and 200 students need a ride. After as many buses as possible are filled, how many students are still waiting?",
        "answer": "16",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "I think of a number, multiply it by 6 and add 9. I get 57. What was the number?",
        "answer": "8",
    },
    {
        "skill": "held-out",
        "level": 3,
        "question": "Two pencils and one pen cost $8. One pencil and one pen cost $5. What does one pencil cost in dollars?",
        "answer": "3",
    },
    {
        "skill": "held-out",
        "level": 2,
        "question": "A plant was 40 cm tall and is now 50 cm tall. By what percent did its height increase?",
        "answer": "25",
    },
    {
        "skill": "held-out",
        "level": 3,
        "question": "A parabola crosses the x-axis at 2 and at 9. What is the larger intercept?",
        "answer": "9",
    },
    {
        "skill": "held-out",
        "level": 4,
        "question": "Expand (x + 3)(x - 3) and write the result as a polynomial in x.",
        "answer": "x^2-9",
    },
    {
        "skill": "held-out",
        "level": 4,
        "question": "The slope of y = 5x^2 - x is its derivative. Write that derivative as a polynomial in x.",
        "answer": "10x-1",
    },
    {
        "skill": "held-out",
        "level": 4,
        "question": "What is the derivative of 4x^3 - 2x with respect to x? Write a polynomial in x.",
        "answer": "12x^2-2",
    },
]


def exam():
    """A copy of the fixed exam, in a stable order."""
    return [dict(p) for p in HOLDOUT]


def questions():
    return {p["question"] for p in HOLDOUT}
