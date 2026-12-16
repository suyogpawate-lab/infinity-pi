#!/usr/bin/env python3
"""Offline PI15 teacher fallback.

These examples are authored and curated for this project. This path uses no
external model or API key. It intentionally favors a small, varied, clean
instruction set over synthetic repetition; Stage 2 supplies broader coverage.
"""
import argparse
import json
from pathlib import Path

EXAMPLES = [
("Explain why the sky looks blue in the daytime.",
 "Sunlight contains many colours. Air molecules scatter shorter wavelengths more strongly than longer wavelengths; this is called Rayleigh scattering. Blue light is scattered much more than red light, so light reaching our eyes from most directions in the daytime sky is rich in blue. Violet is scattered even more, but our eyes are less sensitive to it and sunlight contains less violet."),
("A car starts from rest and accelerates uniformly at 2 m/s² for 5 seconds. Find its final speed and distance travelled.",
 "Given initial speed u = 0, acceleration a = 2 m/s² and time t = 5 s. Using v = u + at, v = 0 + 2 × 5 = 10 m/s. Using s = ut + ½at², s = 0 + ½ × 2 × 25 = 25 m. The final speed is 10 m/s and the distance is 25 m."),
("Why does a convex lens form a real image for an object beyond its focal point?",
 "A convex lens makes parallel rays converge toward its principal focus. For an object beyond the focal point, rays from each object point emerge from the lens and actually meet on the other side. Because the rays physically converge, the image is real and can be projected onto a screen. Its orientation and size depend on the object's position."),
("What is the difference between speed and velocity?",
 "Speed is the rate of change of distance and is a scalar, so it has magnitude only. Velocity is the rate of change of displacement and is a vector, so it has both magnitude and direction. For example, completing one lap of a circular track gives a nonzero average speed but zero average velocity because the net displacement is zero."),
("Why does adding salt to water raise its boiling point?",
 "A dissolved, non-volatile solute such as sodium chloride lowers the escaping tendency of water molecules. The solution therefore has a lower vapour pressure than pure water at the same temperature. It must be heated to a higher temperature for its vapour pressure to equal atmospheric pressure, so its boiling point rises. The effect depends on concentration."),
("How can I distinguish an aldehyde from a ketone in a school chemistry lab?",
 "A common test is Tollens' reagent. An aldehyde generally reduces the reagent and produces a silver mirror, while an ordinary ketone does not. Fehling's solution can also give a brick-red precipitate with many aliphatic aldehydes but usually not with ketones. Use only a supervised school-laboratory procedure; Tollens' reagent must not be stored after use."),
("Why does ethanol dissolve in water?",
 "Ethanol has a polar hydroxyl group, –OH, that can form hydrogen bonds with water molecules. Its two-carbon hydrocarbon part is relatively small, so the polar interaction is strong enough for ethanol and water to mix completely. As the non-polar carbon chain gets longer in related alcohols, water solubility generally decreases."),
("What is the difference between an ionic bond and a covalent bond?",
 "An ionic bond results from electrostatic attraction between oppositely charged ions, commonly formed after electron transfer. A covalent bond forms when atoms share one or more pairs of electrons. Sodium chloride is a standard ionic-compound example; a water molecule contains covalent O–H bonds. Real bonding can have degrees of ionic and covalent character."),
("A resistor of 6 ohms is connected to a 12 V battery. Find the current.",
 "Use Ohm's law, V = IR. Rearranging gives I = V/R = 12/6 = 2 A. The current is 2 amperes, assuming the resistor obeys Ohm's law and the stated voltage is across it."),
("Why are household appliances connected in parallel?",
 "Parallel wiring gives each appliance approximately the full supply voltage and lets each branch operate independently. Switching off or failure of one appliance does not normally interrupt current to the others. In a series circuit, the supply voltage is divided and opening one appliance would break the entire circuit."),
("Explain the difference between mitosis and meiosis.",
 "Mitosis is one cell division that usually produces two genetically similar daughter cells with the same chromosome number as the parent cell. It supports growth and tissue repair. Meiosis involves two successive divisions and usually produces four genetically varied cells with half the chromosome number, which is important for sexual reproduction."),
("What is natural selection?",
 "Natural selection is a process in which heritable variations that improve survival or reproductive success in a particular environment tend to become more common over generations. Individuals do not evolve because they consciously need a trait. Populations change as the frequencies of inherited variants shift across generations."),
("Prove that the sum of the first n odd positive integers is n².",
 "The statement is 1 + 3 + 5 + … + (2n − 1) = n². Pairing the first n odd numbers is not necessary; use the arithmetic-series formula. There are n terms, the first is 1 and the last is 2n − 1. The sum is n/2 × [1 + (2n − 1)] = n/2 × 2n = n². Hence proved."),
("Solve x² − 5x + 6 = 0.",
 "Factor the quadratic: x² − 5x + 6 = (x − 2)(x − 3) = 0. Therefore x − 2 = 0 or x − 3 = 0, giving x = 2 or x = 3. Substitution confirms that both values satisfy the original equation."),
("Simplify (sin θ)/(1 + cos θ) + (1 + cos θ)/(sin θ).",
 "Take the common denominator sin θ(1 + cos θ). The numerator becomes sin²θ + (1 + cos θ)² = sin²θ + 1 + 2cos θ + cos²θ. Since sin²θ + cos²θ = 1, this is 2(1 + cos θ). Dividing by sin θ(1 + cos θ) gives 2/sin θ = 2 cosec θ, wherever the original expression is defined."),
("What is the difference between correlation and causation?",
 "Correlation means two variables vary together statistically. Causation means a change in one variable produces a change in the other. Correlation alone does not establish causation: a third variable, reverse causality, or coincidence may explain the relationship. To support a causal claim, examine study design, confounders, mechanisms, and ideally controlled or well-designed natural experiments."),
("Explain recursion in programming with a simple example.",
 "Recursion is when a function solves a problem by calling itself on a smaller instance of that problem. A recursive function needs a base case to stop and a progress step that moves toward it. For example, factorial(n) can return 1 when n is 0; otherwise it returns n × factorial(n − 1). Without a reachable base case, recursion can continue until the program runs out of stack space."),
("Why is this Python code wrong: if x = 5: print(x)?",
 "Python uses == for comparison and = for assignment. An if condition must be an expression, so write: if x == 5: print(x). Also make sure x has been assigned a value before the condition. If you intended to assign 5, write x = 5 on a separate line, then test it."),
("How should I debug a program that suddenly returns an empty list?",
 "First identify the smallest input that reproduces the issue. Check where the list is created, where items are appended, and whether a filter or early return removes them. Print or inspect the list length at those boundaries, then verify assumptions about input types and conditions. Add a regression test for the reproducing case before changing the implementation."),
("I do not understand a topic even after reading it twice. What should I do?",
 "Switch from rereading to active recall. Close the book and write what you remember, then compare it with the source to find gaps. Work through one solved example, explain the idea in your own words, and attempt a similar question without looking. Break the topic into smaller concepts and revisit difficult parts after a short interval."),
("Can you explain a difficult concept without making it too long?",
 "Yes. I will start with the central idea in plain language, define only the terms needed, and give one concrete example. If a detail is essential for correctness, I will include it; otherwise I can leave it for a follow-up. Tell me the concept and your current level, and I will adapt the explanation."),
("What should an assistant do if it is unsure of an answer?",
 "It should state what it knows, identify the uncertain part, and avoid presenting a guess as a fact. It can explain which assumptions affect the result and ask for the missing information if that would materially change the answer. If verification is possible, it should check a reliable source before making a strong claim."),
("Summarize this idea in one sentence: energy cannot be created or destroyed, but can change form.",
 "The law of conservation of energy states that the total energy of an isolated system remains constant, although energy can be transferred or transformed between forms."),
("Compare a compiler and an interpreter.",
 "A compiler typically translates a program into another form, often machine code or bytecode, before execution. An interpreter executes program instructions through a runtime, often without producing a standalone native executable first. Modern language implementations may combine compilation and interpretation, so the distinction is about execution strategy rather than an absolute rule."),
("How do I choose between a list and a set in Python?",
 "Use a list when order matters, duplicates are allowed, or you need indexing. Use a set when you need unique elements and efficient average-case membership checks, and when order and positional access are not required. For example, use a set to remove duplicates, but keep a list when the original sequence matters."),
("Give a practical plan for learning basic electronics.",
 "Start with voltage, current, resistance, power, and Ohm's law. Next learn series and parallel circuits, then practise reading resistor values and simple circuit diagrams. Use a beginner-safe low-voltage battery kit, measure circuits with a multimeter, and record predictions before measurements. After that, study LEDs, transistors, and logic gates. Avoid mains electricity and have a knowledgeable adult supervise practical work."),
("A friend says heavier objects always fall faster. Is that correct?",
 "Not in the ideal model. If air resistance is negligible, objects near Earth's surface have approximately the same gravitational acceleration regardless of mass. In real air, shape, area, and drag affect the motion, so a feather and a compact metal ball may fall differently. The difference is mainly due to air resistance, not simply mass."),
("What is an assumption in a mathematical model?",
 "An assumption is a condition accepted for the purpose of building or solving a model. For example, a school mechanics problem may assume negligible air resistance or constant acceleration. Assumptions simplify reality, but the result is only reliable to the extent that those assumptions fit the situation."),
("Please correct my statement: all acids contain oxygen.",
 "That statement is incorrect. Acids are commonly identified by their ability to donate protons in aqueous solution or accept an electron pair under a broader definition, not by containing oxygen. Hydrochloric acid, HCl, contains no oxygen, yet it is an acid. Some acids, such as sulfuric acid, do contain oxygen."),
("I have a question about a photo, but I have not uploaded it. Can you identify the object?",
 "I cannot identify an object in an image I have not received. Upload the photo or describe the visible features, such as shape, labels, material, and context. I can then help identify likely possibilities and explain how confident the identification is."),
("Write a short, polite message asking a teacher for clarification about homework.",
 "Hello, could you please clarify which questions we need to complete for the homework? I want to make sure I am working on the correct exercises. Thank you."),
("How can I tell whether an online technical claim is reliable?",
 "Check whether the claim links to primary documentation or reproducible evidence, whether the author has relevant expertise, and whether independent reputable sources agree. Look for dates, precise definitions, test conditions, and limitations. Be cautious of dramatic claims supported only by screenshots, anonymous posts, or sales pages."),
("What is the difference between an API and a library?",
 "A library is reusable code that your program can call to perform tasks. An API is the defined interface through which software components communicate; it can describe a library's functions, a web service's endpoints, or another interface. A library often exposes an API, but an API does not have to be a library."),
("A model gives a fluent answer. Does that mean the answer is correct?",
 "No. Fluency is about how naturally an answer is expressed; correctness depends on whether its claims are supported and logically valid. A model can produce confident-sounding errors. Check calculations, inspect cited sources, test code, and ask the model to distinguish evidence from assumptions."),
("Explain why a larger sample size can improve an estimate.",
 "A larger, properly selected sample usually reduces random sampling variability, making an estimate more precise. It does not automatically remove bias. A very large sample collected in an unrepresentative way can still produce a misleading result, so sampling method and measurement quality matter as much as sample size."),
("What is the safest way to test a new software feature?",
 "Define the expected behavior and failure cases, then test in an isolated development environment using non-sensitive sample data. Add unit tests for small components and integration tests for interactions. Review logs and error handling, keep a known-good version available, and do not deploy to real users until critical tests pass."),
("Can you continue an explanation from earlier if I provide the previous paragraph?",
 "Yes. Share the paragraph or the relevant part of the earlier discussion, and I can continue from its terminology, level of detail, and assumptions. If something important is missing, I will identify it rather than pretending I have context that was not provided."),
("Why should code changes preserve existing behavior?",
 "Existing behavior may be relied on by other modules, users, or tests. A change that fixes one issue but silently breaks another creates regressions. Before editing, understand the current data flow and intended behavior, make the smallest justified change, and run focused tests plus relevant regression tests."),
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for index, (question, answer) in enumerate(EXAMPLES):
            topic = "chatgpt_teacher_fallback"
            row = {
                "id": f"offline-teacher-{index:04d}",
                "topic": topic,
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
                "text": f"User: {question}\nAssistant: {answer}",
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Offline teacher dataset saved: {output} ({len(EXAMPLES)} curated examples)")

if __name__ == "__main__":
    main()
