"""Only training-reference numerical work can distinguish entirely wrong math groups."""

import re
from grounded_reward import intermediate
from scoring import ANSWER, trim


def math_work(row, text):
    body = trim(text, ANSWER)[0].split("####", 1)[0]
    question = row["prompt"].rsplit("Question:", 1)[-1]
    trusted = {tuple(x) for x in row["verified_intermediate"]}
    # Copying an equation already stated in the question provides no process credit.
    return min(2, len((intermediate(body) - intermediate(question)) & trusted))


def adjust_math_reward(row, text, result):
    previous, correct, parsed, repetition = result
    verified = math_work(row, text)
    # Retain final-answer accuracy as the primary signal. A wrong ending earns
    # partial credit only for a reference-verified arithmetic step beyond the prompt.
    reward = 2.5 * float(correct) + 0.12 * verified - 0.20 * repetition
    return reward, correct, parsed, repetition


def reference_reasoning(solution):
    # Keep the original derivation up to the final balanced box. A canonical
    # answer is appended once by the trainer, only after all retained work.
    boxes = list(re.finditer(r"\\boxed\s*\{", solution))
    if not boxes:
        return solution.strip()
    pos = boxes[-1].start()
    depth = 1
    end = boxes[-1].end()
    while end < len(solution) and depth:
        depth += (solution[end] == "{") - (solution[end] == "}")
        end += 1
    if depth:
        return solution.strip()
    return (solution[:pos] + solution[boxes[-1].end():end-1] + solution[end:]).strip()
