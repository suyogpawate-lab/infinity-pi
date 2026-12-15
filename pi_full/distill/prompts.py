"""Prompt curriculum for Qwen-to-Infinity-Pi teacher distillation."""
import itertools
DOMAINS={
"English":["Explain metaphor versus simile.","Explain active and passive voice.","Show how to improve a vague sentence.","Summarize the main idea of a story.","Explain how to build a persuasive paragraph."],
"Physics":["Explain Newton's first law.","Derive speed, distance and time.","Explain conservation of energy.","Compare series and parallel circuits.","Explain electromagnetic induction."],
"Chemistry":["Explain covalent bonding in methane.","Explain acids and bases.","Explain homologous series.","Compare alkanes, alkenes and alkynes.","Explain why carbon forms many compounds."],
"Mathematics":["Solve a quadratic equation step by step.","Explain the Pythagorean theorem.","Prove a trigonometric identity.","Explain mean, median and mode.","Explain why square root of two is irrational."],
"Biology":["Explain how neurons transmit information.","Describe photosynthesis.","Explain natural selection.","Describe the role of DNA.","Explain the human endocrine system."],
"Programming":["Explain recursion with Python.","Compare lists and dictionaries.","Explain time complexity.","Write a prime-number test in Python.","Explain pointers in C."],
"Computer science":["Explain how a CPU executes instructions.","Compare RAM and persistent storage.","Explain binary representation.","Describe how a compiler works.","Explain gradient descent."],
"Robotics":["Explain a PID controller.","Explain how an ultrasonic sensor works.","Compare open-loop and closed-loop control.","Explain forward kinematics.","Describe obstacle avoidance logic."],
"Reasoning":["Solve a logic puzzle and explain deductions.","Find a flaw in a correlation-causation argument.","Give a counterexample to an overgeneralization.","Separate evidence from assumptions.","Compare two solutions and justify one."],
"Conversation":["Help a student understand a difficult topic.","Explain a technical idea to a beginner.","Admit uncertainty and state what evidence is needed.","Make a realistic one-week study plan.","Explain a concept with an analogy and its limits."]
}
STYLES=["Teach me carefully: {}","Explain step by step with an example: {}","I want to understand, not memorize: {}","Give a concise but complete lesson: {}","Explain common mistakes and how to check understanding: {}","Answer accurately and show the reasoning: {}","Give a beginner-friendly explanation, then a deeper explanation: {}","Use a worked example and check the result: {}","Explain the key principles and their practical applications: {}","Teach this as if I will need to solve a new problem: {}","Give a structured answer with definitions and examples: {}","Explain misconceptions and correct them: {}"]
def build_prompts(limit=600):
    rows=[(d,s.format(q)) for d,qs in DOMAINS.items() for q,s in itertools.product(qs,STYLES)]
    rows.sort(key=lambda x:(sum(x[1].encode())*2654435761)%2147483647)
    return rows[:limit]
