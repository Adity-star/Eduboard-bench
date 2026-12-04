# EduBoard-Bench: Teacher Evaluation Rubric

This rubric is used by qualified teachers to score AI-generated educational videos.
Each dimension uses a **1–5 integer scale**.

For each video, watch it in full, then score each dimension independently.
Do not let your score on one dimension influence another.

---

## How to Use This Rubric

1. Watch the full video without pausing.
2. Watch it a second time, pausing to verify specific claims.
3. Score each of the five dimensions using the criteria below.
4. Write brief notes on anything that influenced your scoring.

---

## Dimension 1: Accuracy

**What it measures:** The factual and mathematical correctness of everything written or shown on the board.

| Score | Description |
|---|---|
| 1 | Multiple critical errors that would directly mislead students (wrong answers, inverted formulas, incorrect facts). |
| 2 | Several errors that a student is likely to notice or repeat. |
| 3 | Minor errors (typos, imprecise notation) that do not affect the core teaching point. |
| 4 | Essentially accurate. Only negligible or borderline mistakes. |
| 5 | Completely accurate. All equations, facts, definitions, and answers are correct. |

**Indicators of a 1:** A quadratic solved incorrectly, a diagram with wrong labels, a formula with wrong variables.
**Indicators of a 5:** Every equation checks out, every fact is verifiable, every example produces the stated answer.

---

## Dimension 2: Clarity

**What it measures:** How easy it is to read and understand the visual content on the board.

| Score | Description |
|---|---|
| 1 | Text is illegible, overlapping, or missing. Diagrams are unrecognisable. |
| 2 | Some key content is hard to read or understand without prior knowledge. |
| 3 | Content is generally readable. Occasional unclear sections that do not block understanding. |
| 4 | Content is clear and well laid out. Minor presentation issues only. |
| 5 | Perfectly legible, well-spaced, labelled, and visually organised. A student could read and understand without teacher guidance. |

**Indicators of a 1:** Text renders over other text, equations too small to read, blank frames.
**Indicators of a 5:** Every word is readable, diagrams are labelled, layout guides the eye naturally.

---

## Dimension 3: Teaching Quality

**What it measures:** How effective the video would be for student learning at the stated grade level.

| Score | Description |
|---|---|
| 1 | Explanation is confusing, missing, or pedagogically harmful. Would leave students more confused. |
| 2 | Partial explanation. Students are likely to be confused about the main concept. |
| 3 | Adequate explanation. Covers the topic at the minimum acceptable level for the grade. |
| 4 | Good explanation with appropriate examples and language for the grade level. |
| 5 | Excellent, engaging explanation. Actively builds understanding. Examples are well-chosen, language is appropriate, the concept is made concrete. |

**Indicators of a 1:** Key concept never explained, terminology used without definition at primary level, misleading analogy.
**Indicators of a 5:** Concept motivated before introduced, example chosen for the grade level, verbal/visual explanation match.

---

## Dimension 4: Logical Progression

**What it measures:** Whether the video follows a coherent pedagogical sequence.

| Score | Description |
|---|---|
| 1 | Steps appear in a random or reversed order. Concepts are introduced before their prerequisites. |
| 2 | Mostly out of order. Some logical structure is evident but hard to follow. |
| 3 | Mostly logical with one or two steps in the wrong place. The main sequence is clear. |
| 4 | Clear logical flow with one minor ordering issue. |
| 5 | Perfect pedagogical sequence. Prerequisites before consequences. General before specific. Every step builds on the previous one. |

**Indicators of a 1:** Solution written before the problem is stated, formula used before variables are defined.
**Indicators of a 5:** The video could be used as a worked example in a textbook without reordering.

---

## Dimension 5: Completeness

**What it measures:** Whether the video covers everything required by the teaching prompt.

| Score | Description |
|---|---|
| 1 | Less than half of the required content is present. |
| 2 | Some key elements are missing. The video does not stand alone as a lesson. |
| 3 | Most elements present. One important piece is missing or skipped. |
| 4 | Nearly complete. Only a minor detail is absent. |
| 5 | Fully complete. All expected steps, diagrams, equations, and explanations are present. The lesson could be used as-is. |

**Indicators of a 1:** Prompt asks for a 6-step derivation but only 2 steps appear.
**Indicators of a 5:** Every item in `expected_steps` appears and is explained.

---

## Notes

- **Grade appropriateness:** Always score relative to the stated grade level. An explanation that is too advanced for a primary student should lose points on Teaching Quality even if it is technically accurate.
- **OCR artefacts:** If a character is garbled but the intended equation is unambiguous, treat it as minor and score accordingly.
- **Consistency across annotators:** If your score differs from another annotator's by more than 1 point on any dimension, review the video together and resolve the disagreement before finalising.
