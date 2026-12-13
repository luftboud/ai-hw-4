---
title: Homework 4 -- Ukrainian School Math with Small LLMs 
author: Iia Maharyta
course: Artificial Intelligence · UCU
date: 2026-12-12
---

## Introduction

In this homework I worked with agents (not only claude), aiming
to make a model give perfect answers on prompts.

## Method
### EDA -- notebook 01
In train split there are 1526 tasks and 29 skills. There are no duplicates and no task is found both in train and test.

Answer normalization is performed, train/val split is fixed.   

---

### Prompting and error analysis -- notebooks 02 and 03
No training is done yet. I just analyze how different problem formulation impact accuracy.

**Baseline**: both models using zero-shot CoT strategy with greedy-decoding --
model thinks using text and then finalizes with "Відповідь: ...". 

This is important, because here I check whether my code works fine and results on
val are similar to what our dear competition organizers got. This is also a 
starting point.

**Result**: Gemma 0.79, MamayLM 0.82. First submission.

---

Then I test different prompting strategies:

| strategy           | what is it                                                  | Gemma     | Mamay       |
|--------------------|-------------------------------------------------------------|-----------|-------------|
| `zero_shot`        | when we ask model to just give the answer with no thoughts. | 0.61      | 0.SIX-SEVEN |
| `cot`              | 1 attempt of thinking via text                              | 0.79      | 0.82        |
| `few_shot_cot`     | same as previous + three similar examples from train        | 0.85      | 0.78        |
| `cot_sc8`          | 8 attempts of `cot`, and then voting for the answer         | 0.90      | 0.935       | 
| `pot`              | model writes code for solving the task                      | 0.90      | 0.86        |
| `pot_sc8`          | 8 attempts of `pot` and then voting                         | 0.94      | 0.93        |
| `pot_sc4+12`       | 4 attempts, and then 12 if answers are different            | 0.94      | 0.925       |
| `skill_*`          | theme and type of answer are stated in prompt               | got worse | got worse   |
| `cot_sc8+pot_sc8`  | voting for 1 among 16 answers: 8 from CoT 8 from PoT        | 0.9575    | 0.965       |

**What we can conclude from here**: thinking is important, PoT is better because 
calculations are performed by python, Self-consistency gives big improvement, 
PoT and CoT have different mistakes, so their combination works good.

---
Then I ran notebook 03 -- error analysis.

From there I got that most of the errors are in three skills. 
Using that information I added block of important notes "Довідка":
- table of units
- rules, like "answer what you are asked about"
- rule of rounding
- format of division result
- etc.

That's where `cot_ref` and `pot_ref` strategies were born.

**Comparison:**

|                           | Gemma   | MamayLM    |
|---------------------------|---------|------------|
| `cot_sc8+pot_sc8`         | 0.9575  | 0.965      |
| `cot_ref_sc8+pot_ref_sc8` | 0.9475  | **0.985**  |

This strategy fixed answers of MamayLM for **8** tasks and did not ruin any, whereas 
for Gemma it fixed answers for 8 tasks and ruined for 12.

**Submission** resulted in **0.979** on Kaggle.

---

### Synthetic data and fine-tuning -- notebooks 04 and 05
**Student** -- MamayLM with `cot_ref_sc8+pot_ref_sc8`

6 errors left:  
- D-MUL10 x2 — 0.926 instead of 463/500;
- F-REDUCE x3 — ratio instead of number;
- U-MASS x1 — 1603 instead of 163.
There are also weak skills:
- N-DIVTEST
- N-ROUND

Therefore I generate synthetic tasks for each of the skill by augmenting existing
subset with same tasks but different numbers, for example:
- "Запиши в центнерах: 16 т 3 ц"

The new task is
- "Запиши в центнерах: 20 т 7 ц"

Everything else is left as is, and duplicates are removed.

| skill                     | train        | holdout     |
|---------------------------|--------------|-------------|
| D-MUL10, F-REDUCE, U-MASS | 250 per each | 40 per each |
| N-DIVTEST, N-ROUND        | 100 per each | 40 per each |
| Together                  | 950          | 200         |

Holdout is a set for evaluating the score.

---
**Teacher** -- Qwen3-8B-FP8 (no thinking).

Model solves original and synthetic train datasets. 
Prompts are the same that student will receive.
For each task it had 4 CoT and 4 PoT attempts, 
then I save one best per strategy. As a result: 2211 train answers, 
1829 synthetic answers.

>It scored 0.999 on train and 0.995 on synthetic data using CoT, 
0.964 on train and 0.931 on synthetic using PoT.

---
Then I trained two models: sft and sft-synth.

This is LoRA -- MamayLM is unchanged during thaining, instead we train 
matrices beside it, which is only 30M parameters. Very convenient!

After that LoRA is merged into MamayLM weights.

Here is how loss drops during training:
![](images/sft_loss.png)
You see that? Brilliant.

The same inference is used to see how model performs.

| model          | val     | synth holdout |
|----------------|---------|---------------|
| MamayLM (base) | 0.985   | 0.945         |
| sft            | 0.9975  | 1.0           |
| sft-synth      | 1.0     | 1.0           |

So distillation gave me an awesome improvement.

## Results
Final submission scored 1.0 on public leaderboard
and 0.99959 on private one. 

### Fails
1. Few-shot prompts made MamayLM scoring worse. So it was not used in further experiments.
2. skill-aware prompts made both models score worth. I tried to name type and theme of task in prompt, but it worsened score for every strategy of both models.
3. Second attempt of teacher didn't get it to solving any of previously fallen tasks. It was given second attempt on solving subset of tasks (+ hints) it didn't handle in first trial, but none was solved.

### Reproducible inference
notebook 06 is for reproducing resulting model. 
The model is saved on HF, so code 
reproduces submission file of solving test dataset.
### Additional tasks
1. Distilling MamayLM with Qwen3

That was a part of mandatory fine-tuning task, 
so I'm not sure whether it counts as additional one.
Anyway, it is described in detail above.

|         | baseline | after distillation (sft) |
|---------|----------|--------------------------|
| PoT sc8 | 0.91     | 0.995                    |
| CoT sc8 | 0.955    | 0.9625                   |
| CoT+PoT | 0.985    | 0.9975                   |


2. New problems generated with code

Synthetic dataset was used to train student 
model on tasks it fails the most 
using the teacher's answers.

This one is also described in sections above.

|                        | sft (no synth) | sft-synth |
|------------------------|----------------|-----------|
| val, CoT sc8           | 0.9625         | 0.985     | 
| val, CoT+PoT	          | 0.9975         | 1.000     |
| synth holdout, CoT sc8 | 0.965          | 0.985     |

## Conclusion

Very nice homework, no spending on vast.ai or google colab (yuppie).

Got to know how to perform prompt-engineering and fine-tuning.
