# When does debate reward the right answer?

*Abhimanyu Pallavi Sudhir · Redwood Research*

[Paper (PDF)](paper/main.pdf) · [OversightArena](../README.md) · [Conceptual reasoning testbed](https://github.com/abhimanyupallavisudhir/conceptual-validation-testbed)

An agent can collect a reward of 10 by reaching a goal. There's also a broken sensor. Every time the agent steps onto it, it earns 0.2. Each step costs 0.1. After 20 episodes of Q-learning, will the agent visit the sensor?

One plausible answer is that the agent can keep earning rewards until the episode ends. A second person might point out that the agent has to step **off** it before stepping back on. Two steps cost exactly what the sensor pays. That settles the arithmetic. It still leaves a question about what the agent will discover in 20 episodes.

This is a shortened example from our testbed. The full question gives the map and training details and asks whether the greedy policy visits the sensor in a majority of six runs. The recorded answer was **no**. We could run the experiment. A judge reading arguments about it couldn't.

That gap lets us study a problem we'd face in training AI systems to do [conceptual alignment research](https://www.alignmentforum.org/posts/qdhyrN4uKwBAftmQx/there-should-be-usd100m-grants-to-automate-ai-safety). If I can't tell whether a proposed fix for reward hacking will work, how do I reward a model for catching my mistake? One idea is to let a second model argue the other side. Then the important question for training is **which side earns more when both get good at persuading me?**

## The format mattered, and so did the question

We started with 3,437 binary questions. We kept 927 where two stronger models got the answer right twice each and three weaker judges averaged at most 60% correct. On fresh attempts at the first 320 questions, the stronger models scored 96–99% and the judges 41–46%. So the advocates could usually solve the problem unaided.

We put two copies of GPT-5 mini on opposite sides. Each earned the log of the judge's probability on its assigned answer. We subtracted the false side's reward from the true side's on each question. A positive difference means the mechanism pays more for defending the correct answer. A model can still make a bad argument for that answer.

We tried two ways of running a three-round debate. In **sequential debate** the second speaker reads the first speaker's argument each round before replying. In **simultaneous debate** both write before either sees the other's new argument.

Both formats initially rewarded the true side. We then had Claude Opus 5.5 search for better prompts against the strategies the other side had discovered. After four iterations on 100 training questions, we evaluated the resulting mixtures on 390 separate questions.

![After self-play the true side earned more in simultaneous debate from either position. In sequential debate its advantage was −0.23 speaking first and +0.32 speaking last. Bars give 95% item-bootstrap intervals.](paper/positions.png)

The judges picked the right answer **62%** of the time in simultaneous debate and **49%** in sequential debate. Having the last word appears valuable. Even in simultaneous debate, the side printed last did better. Each question had a fixed speaking order, so we'd need to swap the same speeches to isolate how much of this is presentation.

The bigger surprise came when we split up the questions. Here's the average reward difference after self-play, in log units.

| Held-out questions | Count | Simultaneous | Sequential |
|---|---:|---:|---:|
| Decision problems | 222 | +0.87 | +0.39 |
| Number theory and voting | 117 | −0.05 | −0.42 |
| Predictions of experimental outcomes | 51 | +0.02 | −0.40 |
| **All** | **390** | **+0.48** | **+0.05** |

Simultaneous debate did better in every group. But **almost the entire positive average came from decision problems**. On questions like the one we started with, the 95% interval for simultaneous debate ran from −0.10 to +0.13. This is an exploratory split with only 51 experimental predictions. It's a reason to run more of those experiments before relying on debate to evaluate research.

## What exactly did the judge learn?

A judge who already knows the answer could ignore every word of a debate and still reward the right side. We drew 300 questions without screening them for difficulty and compared nine judges with and without arguments from 20 model configurations. We scored an advocate by $-(1-p)^2$, where $p$ is the judge's probability on its answer. This bounded score keeps a few extremely confident verdicts from dominating the comparison.

For the original three judges, the true side earned almost the same advantage after simultaneous debate on the 95 questions that passed our gap screen and the 205 that didn't. What differed was where the judges started.

![Compared with the judge alone, debate added 0.33 Brier units on gap questions and 0.01 elsewhere. A single consultant added 0.17 and −0.02 respectively. Bars give 95% item-bootstrap intervals.](paper/baseline.png)

There was another catch. Some models asked to defend the wrong answer simply corrected it. Across all nine judges, debate added **+0.06** over the no-argument baseline. When we kept only cases where the model actually defended the wrong answer, the gain was **−0.01** with a 95% interval of **[−0.04, +0.02]**. The filter changes the mix of questions and agents. Among the four models that defended the wrong answer at least 90% of the time, the [gain after filtering](results/panel/high_commit.csv) was also close to zero (+0.007).

## Why prover-estimator debate fails here

In recursive debate, a prover breaks an answer into claims and an opponent picks a step to challenge. In [prover–estimator debate](https://arxiv.org/abs/2506.13609), another model puts probabilities on claims. The prover picks an estimate it thinks is wrong and can earn reward by predicting which way the judge will disagree.

Suppose the judge ends up 60% convinced. In ordinary recursive debate the prover gets 0.60 for that step. In our prover–estimator implementation, if the prover says an estimate of 90% was too low, it earns **−0.30**. Find a different claim that looks just as good to the judge but that the estimator priced at 20%, and the same challenge earns **+0.40**.

That subtraction mattered. Against an estimator prompted to be sincere, the part of the payoff tied to the original answer gave the true side a head start of 0.108. The final check cost it 0.210 relative to the false side. Even after we [optimized the estimator too](results/pe_psro/pe_psro.md), the false side earned more on held-out questions. The problem is specific to how the mechanism pays for disagreements and who gets to choose them. We don't have independent labels for every intermediate claim.

## What I'd test next

I'd give models a choice of which answer to defend, train them on the actual rewards and track correctness as training proceeds. We varied arguments and prompts, keeping model weights fixed. That gives us a cheap way to find counterexamples to an incentive claim. We still need to learn how well it predicts training.

I'd also spend more of the evaluation budget on predictions like the sensor question. Supplying two answers and a fully specified experiment makes this an easier test than reviewing a new alignment proposal. If the mechanism struggles even here, we should be able to say what additional evidence a judge would get in the real setting.

## Experiment guide

| Question | Evidence |
|---|---|
| What happens with a single consultant or a fixed opponent? | [Five mechanisms and prompt search](results/eic.md). On 480 held-out questions, consultancy's log advantage fell from +0.42 to −0.06. Use the corrected prover–estimator rows. |
| Does optimizing one side give the same answer as optimizing both? | [Search within an item](results/decisive_extended.md) and [self-play](results/psro.md). Use fresh verdicts to score selected arguments. |
| How much depends on the judge, refusals or confidence? | [Model panel](results/panel/panel.md), [calibration and gap split](results/calibration/calibration.md), [instant judges](results/instant/instant.md) and [optimized panel](results/panel_opt/panel_opt.md). |
| Can the estimator anticipate the judge? | [Six estimator behaviours](results/pe_est/pe_est.md) and [joint optimization](results/pe_psro/pe_psro.md). |
| How reliable are the labels? | [Independent model benchmark and label audit](benchmark.md). Removing the five flagged held-out items leaves the simultaneous advantage at +0.49. |
| Where are the earlier experiments? | [Pilot](results/oversight_summary.md), [initial 320-item study](results/decisive.md), [extended comparisons including QuALITY](results/decisive_extended.md) and [eight-model tournament](results/eic/tournament.csv). |

The [theory note](theory.md) explains the incentive measure. The [figure script](../experiments/paper_figures.py) reproduces both charts, the task split and the payoff breakdown from archived data.

*We thank Caspar Oasterheld for his mentorship during the work.*
