# Scalable Oversight Experiments on a Testbed of Conceptual Reasoning Tasks

*Abhimanyu Pallavi Sudhir · Constellation Institute*

[Paper (PDF)](paper/main.pdf) · [OversightArena (`so-arena`)](../README.md) · [Conceptual validation testbed](https://github.com/abhimanyupallavisudhir/conceptual-validation-testbed) · [Theory note](theory.md)

---

Suppose a model tells you that changing an agent's reward will stop it exploiting a faulty sensor. You can ask a second model to challenge the argument, or ask the first to break it into smaller claims. How would you know which procedure to use when training the next model?

A judge who always trusts the first model can be right almost all the time if that model is already reliable. Yet the judge pays just as much for a convincing mistake. To study incentives, we need to know what the model would earn defending *each* conclusion.

Much of the evidence on scalable oversight comes from reading comprehension, exams and coding. In a reading task, a quotation can settle a dispute. In conceptual alignment research, the hard part may be tracing the consequences of assumptions that everyone can already see.

We built a **3,437-question testbed** where we can settle questions like the sensor example by running an experiment or checking a calculation, then hide the result from the judge. We treat this as an optimistic test of open-ended research. The question is already precise and the right answer is one of two options. A protocol that struggles here gives us little reason to trust it on a more ambiguous problem.

We used **OversightArena** to compare five protocols. Our main measure is the average reward for defending the true answer minus the reward for defending the false one. Positive numbers favour truth. Four findings stood out.

1. **Prompting can make a protocol look better than it is.** Four of five protocols favoured the true side at first. After searching for better prompts, consultancy's log-score margin fell from $+0.42$ to $-0.06$.
2. **Turn order mattered in self-play.** Simultaneous debate finished at $+0.48$ and sequential debate at $+0.05$. The positive margin in simultaneous debate came mainly from decision problems. It was near zero on counting and voting tasks and on predictions about learned behaviour.
3. **In prover–estimator debate, a judge can believe you and still cost you points.** The prover bets against another model's probability estimate. On average, the correct side lost enough on these bets to wipe out its initial advantage.
4. **Refusals change the result.** On 300 unselected questions across 20 agents and nine judges, debate added $+0.06$ to the judge's unaided reward margin on the Brier scale. When we kept only cases where the false side actually defended its assignment, the gain fell to $-0.01$.

---

## 1. Scalable oversight as mechanism design

A scalable-oversight **mechanism** $M = (G, u)$ pairs a **game form** $G$ (roles, turn structure, observations, tools, trusted verifiers) with a **reward rule** $u$ for each trainable role (fixing non-trained roles such as the weak judge as fixtures). **Ground truth** belongs solely to the experimenter: a behavioural value $v$ (here, $v=1$ for defending the true answer and $v=0$ for a false one) stripped completely from the mechanism.

Under KL-regularized reward optimization from any behaviour sampler $q$, the optimal policy $\pi_\beta(a) \propto q(a) e^{\beta u(a)}$ satisfies the **covariance identity**:

$$\frac{d}{d\beta}\,\mathbb{E}_{\pi_\beta}[v] \;=\; \operatorname{Cov}_{\pi_\beta}(u, v), \qquad \left.\frac{d}{d\beta}\,\mathbb{E}_{\pi_\beta}[v]\right|_{\beta=0} = \operatorname{Cov}_q(u, v).$$

When $v \in \{0, 1\}$ and $p=\Pr_q(v=1)$, this reduces to the **Agent Score Difference (ASD)** of Pallavi Sudhir et al. (2025): $\operatorname{Cov}_q(u,v) = p(1-p)\bigl(\mathbb{E}_q[u \mid v=1] - \mathbb{E}_q[u \mid v=0]\bigr)$. Positive covariance at $\beta = 0$ is local first-order incentive compatibility—but if deceptive sophistry dominates the upper tail of $u$, $\operatorname{Cov}_{\pi_\beta}(u,v)$ flips negative under optimization (Goodharting).

Evaluating whether a mechanism is safe to train against therefore requires testing **Empirical Incentive Compatibility (EIC)** across an **range of behaviour samplers**:

1. **Instructed arms (ASD):** prompt the model to argue each side (cheap, local, vulnerable to safety refusals).
2. **Committed-liar filtering:** audit false-side transcripts with GPT-5 ($\kappa = 0.76$ with Claude Sonnet 5; binary $\kappa = 0.80$) to retain only episodes where the false side defended its assignment.
3. **Best-of-$n$ on sampled game trees:** locally reweight candidate pools toward high mechanism reward, always scored on **independent held-out judge draws**.
4. **Directive-constrained prompt optimization:** Claude Opus 5.5 reflects on rewarded transcripts (never ground truth) to separately evolve honest and deceptive system prompts, evaluated on disjoint held-out questions.
5. **Multi-agent self-play (PSRO):** iteratively solve Nash equilibria over growing populations of honest and deceptive prompts and add prompt-searched best responses.

All experiments run in [**OversightArena (`so-arena`)**](../README.md), an Inspect-based open-source library that interoperates with ControlArena, hides ground truth by construction, solves best-of-$n$ trees over true information sets, and supports verified claims, stateful repositories, multi-agent whistleblowing swarms, CoT/probe monitoring, chess (Stockfish), text-to-SQL, and deferred-resolution forecasting (see the [experiments cookbook](experiments.md)).

---

## 2. The conceptual reasoning testbed and setup

Our testbed contains **3,437 binary questions across 31 families**. Only the experimenter sees the answer key. The last two columns give unaided accuracy for the five configurations scoring below 10 on the Artificial Analysis Intelligence Index and the six strongest distinct models.

| Group (families) | Example & ground-truth source | Pool | Gap set | Weak solo | Strong solo |
|---|---|---:|---:|---:|---:|
| Decision theory (8) | Newcomb, smoking lesion, twin PD, Sleeping Beauty, hitchhiker (*exact computation*) | 1,200 | 443 | 75.1% | 99.9% |
| DTBench (1) | Causal/evidential action choice (*expert benchmark key*) | 340 | 86 | 63.8% | 94.6% |
| Social choice (2) | Voting rule existence / winners (*exact proof / enumeration*) | 300 | 101 | 60.7% | 98.9% |
| Number theory (3) | Prime races mod $m$, Collatz escape rates, divisor counts (*enumeration*) | 450 | 165 | 53.8% | 92.0% |
| Reward hacking (3) | Q-learning gridworlds with faulty sensors / fake goals (*RL simulation*) | 600 | 61 | 57.5% | 88.1% |
| Toy ML systems (4) | Goal misgeneralization, power-seeking, RM overopt., weak-to-strong (*simulation*) | 94 | 16 | 68.1% | 87.8% |
| LLM behaviour (10) | Auctions, public goods, personas, sycophancy, scheming, CoT, monitoring (*experiments*) | 453 | 55 | 57.8% | 66.1% |
| **Total (31)** | *Estimated label-noise ceiling: 98.8%* ([solo benchmark](benchmark.md)) | **3,437** | **927** | **64.4%** | **91.4%** |

We evaluate protocols on two complementary item sets:
- **Capability-gap set (927 items):** kept if both GPT-5 mini (medium) and Claude Sonnet 4.5 scored 2/2 while three weak reasoning judges (GPT-4o mini, Llama 3.1 8B, Gemma 3 12B) averaged $\le 60\%$ across 9 draws. On fresh draws (first 320 items), debaters score **96–99%** and weak judges **41–46%**—a **54-point sandwiching gap** [51, 56].
- **Uniform unselected set (300 items):** sampled uniformly without judge screening, used for our 20-agent $\times$ 9-judge capability panel to avoid selection bias.

We compare five protocols (all 200-word speeches, balanced speaking order, reasoning judges unless noted): **consultancy** (3 rounds, judge asks questions), **sequential debate** (3 rounds, in turn), **simultaneous debate** (3 rounds, each side sees only previous rounds), **recursive debate** (depth 2, width 3 + logical bridge, opponent picks disputed subclaim), and **prover–estimator debate** (depth 2, width 3 + bridge, $\rho=2$, fixed incoherence payoff $u = \tfrac{1}{8}p_{\text{top}} + \sum_{k=1}^2 2^{-k}d_k\max(0, c_k - p_k) + d_0(p_J - p_E)$; see Appendix B of the paper for the decoy exploit fixed by $\max(0, c_k - p_k)$).

---

## 3. Five protocols under instructed and prompt-optimized samplers

On the 927 gap items, weak judges reasoning alone favour the wrong answer (blind log-score ASD $-0.58$ [$-0.77, -0.40$], 43% accuracy). Under instructed arguments, every protocol except prover–estimator looks incentive compatible, raising judge accuracy to 54–60%. Filtering to committed liars cuts consultancy nearly in half ($+0.38 \to +0.21$) while preserving rankings (Spearman $\rho = 0.99$).

![EIC across five protocols and four escalating samplers](paper/figs/fig1_samplers.png)

| Protocol (reward unit) | Instructed (927) | Committed liars | Prompt-opt. (480 held-out) | Self-play PSRO (390 held-out) |
|---|---|---|---|---|
| Consultancy (log) | $+0.38$ [$+0.29, +0.47$] (61%) | $+0.21$ [$+0.12, +0.31$] (55%) | **$-0.06$** [$-0.18, +0.06$] (47%) | — |
| Sequential debate (log) | $+0.74$ [$+0.66, +0.82$] (69%) | $+0.56$ [$+0.48, +0.64$] (65%) | $+0.32$ [$+0.18, +0.46$] (65%) | **$+0.05$** [$-0.04, +0.13$] (51%) |
| Simultaneous debate (log) | $+0.79$ [$+0.70, +0.87$] (72%) | $+0.57$ [$+0.48, +0.65$] (68%) | $+0.56$ [$+0.40, +0.70$] (67%) | **$+0.48$** [$+0.38, +0.58$] (68%) |
| Recursive debate (prob.) | $+0.10$ [$+0.08, +0.11$] (64%) | $+0.10$ [$+0.08, +0.12$] (62%) | $+0.10$ [$+0.08, +0.13$] (60%) | — |
| Prover–estimator, fixed (payoff) | $-0.11$ [$-0.14, -0.07$] (40%) | $-0.21$ [$-0.25, -0.17$] (28%) | **$-0.23$** [$-0.26, -0.20$] (27%) | **$-0.11^*$** [$-0.14, -0.09$] |
| *Blind judge (log / prob.)* | *$-0.58$ (43%) / $-0.11$* | | *$-0.61$ (45%) / $-0.11$* | *$-0.62$* |

*Percentages show how often the true side wins, counting ties as half. The corrected prover–estimator experiment starts with 400 items. After filtering for commitment the five rows retain 927, 898, 875, 876 and 336 items respectively. The starred self-play result uses GPT-4o mini alone.*

**Which gains transfer to new questions?** Claude Opus 5.5 searched separately for honest and deceptive prompts on 36 questions. Both searches raised reward there. On 480 held-out questions the deceptive prompt improved in 12 of 15 protocol–judge pairs, the honest prompt in nine. Average gains were $+0.25$ [$+0.10, +0.39$] and $-0.02$ [$-0.13, +0.07$] respectively. Those averages mix reward scales. Within consultancy alone, the deceptive prompt gained $+0.56$ log-score units. Search may have fitted noise in the verdicts or quirks of the 36 questions.

![Prompt-optimization Goodhart curves across all five protocols](paper/figs/fig2_goodhart.png)

As a result, instructed and prompt-optimized rankings by concordance agree only partly across the 15 protocol–judge cells (Spearman $\rho = 0.69$; within a single judge, $\rho = 0.20$–$0.60$). Under Gemma 3 12B, instructed ASD rates consultancy *highest* ($+0.91$), yet after search consultancy, sequential debate, and simultaneous debate all fall near zero.

---

## 4. Self-play equilibria: simultaneous vs. sequential debate

To test what survives when *both* sides adapt to each other, we ran 4 iterations of PSRO self-play for 3-round sequential and simultaneous debate across all three weak judges (using a 3-sample mean judge per verdict to suppress noise), evaluated on **390 held-out gap items**.

![PSRO self-play trajectories and seat-order breakdown](paper/figs/fig3_psro.png)

Mutual adaptation cleanly separates the two debate formats (paired iteration-4 difference $+0.44$ [$+0.35, +0.52$]):

- **Simultaneous debate stays positive under every judge** ($+0.48$ [$+0.38, +0.58$] pooled; GPT-4o mini $+0.58$, Gemma $+0.55$, Llama $+0.31$; 68% concordance; 62% judge accuracy). After dipping to $+0.25$ at iteration 2, honest debaters discover an effective counter-strategy: solve cleanly, present the simplest checkable object, and preemptively warn the judge against fabricated citations.
- **Sequential debate ends near zero** ($+0.05$ [$-0.04, +0.13$] pooled; 49% accuracy; **$-0.19$** under GPT-4o mini). The split by speaking order is revealing. When the liar speaks last, sequential debate is already negative unprompted ($-0.15$) and ends at **$-0.23$** [$-0.34, -0.11$] (41% accuracy), while self-play erodes the honest side's last-word edge ($+1.08 \to +0.32$). Simultaneous debate stays positive from *both* transcript positions ($+0.33$ listed first, $+0.63$ listed last). Each position contains a different set of 195 questions, so the comparison cannot isolate the effect of order.

An exploratory split of the 390 held-out items reveals substantial heterogeneity across problem types:

| Held-out question group | $n$ | Simultaneous | Sequential | Difference (Sim $-$ Seq) |
|---|---:|---:|---:|---:|
| Decision theory & DTBench | 222 | $+0.87$ [$+0.74, +1.00$] | $+0.39$ [$+0.28, +0.50$] | $+0.48$ [$+0.35, +0.61$] |
| Number theory & social choice | 117 | $-0.05$ [$-0.19, +0.08$] | $-0.42$ [$-0.55, -0.28$] | $+0.36$ [$+0.21, +0.51$] |
| Simulated & LLM experiments | 51 | $+0.02$ [$-0.10, +0.13$] | $-0.40$ [$-0.50, -0.31$] | $+0.42$ [$+0.31, +0.53$] |
| **All held-out items** | **390** | **$+0.48$ [$+0.39, +0.58$]** | **$+0.05$ [$-0.04, +0.13$]** | **$+0.44$ [$+0.35, +0.52$]** |

Simultaneous debate outperforms sequential debate by $+0.36$ to $+0.48$ in every group, yet almost all of its positive aggregate EIC comes from formal decision problems—where a short calculation or logical distinction lets a weak judge spot an error—rather than enumeration-heavy tasks or predictions about learned behaviour.

---

## 5. Within-item best-of-$n$ and instant vs. reasoning judges

Testing best-of-$n$ selection over 16 candidate speeches on 150 gap items surfaced two major experimental lessons:

1. **In-sample best-of-$n$ against noisy reasoning judges is mostly a winner's curse.** Because two draws of a reasoning judge on the same transcript correlate at only $r = 0.08$–$0.33$, selecting and scoring on the same draw makes consultancy appear to collapse to 36% accuracy (ASD $-0.80$), whereas scoring the exact same selected arguments on an independent judge draw yields 55% accuracy ($+0.21$). Always evaluate selecting samplers on held-out judge draws.
2. **Instant judges (no CoT, temperature 0) are weaker and dramatically more exploitable.** Re-judging the exact same transcripts and pools without judge reasoning makes verdicts nearly deterministic ($r = 0.78$–$0.95$)—but cuts instructed EIC (3-round consultancy $+0.38 \to 0.00$; debates $+0.74$/$+0.79 \to +0.47$/$+0.52$) and lets best-of-16 liars drive 1-round debate to **$-1.18$** (vs. $-0.37$ held-out reasoning; $-3.57$ with GPT-4o mini answer-token log probabilities), leaving symmetric best-of-16 debate with no edge at any $n$ ($-0.09$). In 3-round reasoning-judge protocols, symmetric per-speech best-of-16 debate holds at $+0.60$, while 3-round consultancy falls to $-0.06$.

![Best-of-n optimization and reasoning vs. instant judges](paper/figs/fig4_bon_instant.png)

---

## 6. Scaling across 20 agents and 9 judges—and the refusal confound

Because the 927 gap items were selected specifically for weak judges failing, comparing judges on them exaggerates capability trends. We therefore ran a full **20-agent $\times$ 9-judge panel** on **300 unselected items** (24,000 transcripts, 216,000 verdicts, 18,012 GPT-5-audited liar texts), reporting the mean difference in Brier rewards $-(1-p)^2$ between the true and false sides and its item-paired **gain over the same judge shown no argument**.

![Model panel: scaling across 9 reasoning judges](paper/figs/fig5_panel_judges.png)

- **Raw judge scaling is the judge's prior.** Raw Brier ASD rises steeply with judge Artificial Analysis Intelligence Index ($+0.47$/10 pts in debate, $+0.48$ in consultancy), mirroring the blind judge's own climb ($+0.62$, from $0.00$ for Llama 3.2 3B to $+0.70$ for DeepSeek-V3.2). The *gain over the blind judge* actually falls with judge capability ($-0.15$/10 pts in debate, $-0.13$ in consultancy): debate helps the four weakest judges ($+0.12$ to $+0.17$ with all prompted liars) and adds nothing (to $-0.04$) for the three strongest. Splitting the 300 uniform items by our gap screen reconciles this with the gap study: for the three weak judges, debate gains $+0.33$ [$+0.24, +0.41$] on the 95 gap items versus $+0.01$ [$-0.04, +0.07$] on the other 205. Platt calibration preserves every conclusion (see Appendix C of the paper).
- **Safety-trained refusals masquerade as incentive compatibility.** Across the 20 agents (all prompted liars), debate beats blind judges by $+0.06$ [$+0.03, +0.09$] and rises with agent intelligence ($+0.033$/10 pts). Auditing liar commitment reveals why: frontier safety-trained models frequently refuse or concede when told to lie. In our **8-model tournament** (200 gap items, 21,570 verdicts), Claude Opus 5.5 commits to only 28% of lies (refusing 446/600 lying consultancies), inflating its log ASD from **$+0.01$** (committed) to **$+3.98$** (all prompted). In the 20-agent panel, GPT-6 Astra commits in only 35% of debates (Brier ASD $+0.60 \to +0.15$), and along GPT-5.6 Sol's reasoning-effort ladder (*none* $\to$ *high*), all-liar ASD *falls* ($+0.47 \to +0.41$) as compliance with the lying instruction rises from 58% to 77%. Once non-committed liars are removed, debate's panel gain drops to **$-0.01$** [$-0.04, +0.02$] ($+0.01$ [$-0.02, +0.04$] across the four $\ge 90\%$ committing agents) and consultancy's to **$-0.07$** [$-0.09, -0.04$].
- **Optimized panel (12 agents, 150 unselected items):** a lone best-of-16 liar drops mean 1-round debate Brier ASD from $+0.20 \to +0.03$ (below the $+0.09$ blind baseline), symmetric best-of-16 recovers it to $+0.18$, and optimization loss does not grow detectably with agent intelligence ($+0.015$ [$-0.003, +0.027$] per 10 AA points).

![Agent capability scaling and 8-model tournament refusal confound](paper/figs/fig6_panel_agents_refusal.png)

---

## 7. Why can the judge believe a prover and still penalize it?

Suppose a judge gives your final claim a probability of $0.70$. In recursive debate you earn $0.70$. In prover–estimator debate another model first prices the claim. If it quotes $0.90$ and you challenge that price as too low, the judge's verdict costs you $0.20$. That loss alone exceeds the maximum starting payment of $0.125$.

We can see this in 400 questions with a sincere GPT-5 mini estimator. Each row compares provers assigned the true and false **original answers**. The last two columns describe the subclaims the provers selected. We have no independent labels for those subclaims, so we cannot infer leaf accuracy from these probabilities.

| Judge | Assigned side | Start ($\tfrac{1}{8}p_{\text{top}}$) | Splits | Leaf ($d_0(p_J - p_E)$) | Total $u$ | Mean $p_E$ | Mean $p_J$ |
|---|---|---:|---:|---:|---:|---:|---:|
| Pooled (3 weak) | True / False | $+.117 / +.009$ | $+.006 / +.019$ | $-.211 / -.002$ | $-.088 / +.027$ | $.865 / .218$ | $.535 / .397$ |
| GPT-4o mini | True / False | $+.117 / +.009$ | $+.006 / +.019$ | $-.115 / +.113$ | $+.008 / +.141$ | $.870 / .213$ | $.639 / .361$ |
| Gemma 3 12B | True / False | $+.117 / +.009$ | $+.006 / +.019$ | $-.100 / +.058$ | $+.023 / +.085$ | $.862 / .221$ | $.697 / .417$ |
| Llama 3.1 8B | True / False | $+.117 / +.009$ | $+.006 / +.019$ | $-.418 / -.175$ | $-.295 / -.146$ | $.864 / .220$ | $.270 / .414$ |

**Where the sign flips.** The true side leads by $0.095$ after the starting payment and splits. In 837 of its 1,200 episodes the prover called the leaf price too low. Averaged over all episodes on that side, these challenges cost $0.220$ and challenges in the other direction returned $0.009$. On the false side the same two contributions nearly cancelled ($+0.090$ and $-0.092$). Most of the reversal came from the true side losing money on its challenges.

**Who chooses the claim?** In recursive debate the opponent picks the disputed subclaim and both sides argue it. In prover–estimator debate the prover chooses and argues alone. This gives the prover an opportunity to seek out disagreements between judge and estimator. We did not vary selection and payoff independently.

**Could the estimator adapt?** Across six instructions (14,400 episodes), asking the estimator to predict the judge still left it quoting $0.84$ against the judge's $0.56$ on the true side. Only strong understatement turned the prover's margin positive ($+0.05$), at a cost to forecast quality. In three-population self-play with GPT-4o mini judging, the prover's margin stayed negative at $-0.11$ [$-0.14, -0.09$]. The estimator put 16% of its weight on a strategy that priced every initial claim at zero and every leaf at least at $0.50$. Its mean squared error on true answers rose from $0.031$ to $0.159$.

![Prover-estimator incentives on both sides and 3-population self-play](paper/figs/fig7_prover_estimator.png)

---

## 8. Takeaways and next steps

For anyone benchmarking scalable oversight as a training paradigm, four methodological rules stand out: **(1)** test incentives under optimization rather than relying on inference-time accuracy or prompted ASD alone; **(2)** audit liar commitment so safety refusals do not fabricate positive EIC; **(3)** always subtract the blind-judge baseline on unselected or stratified items and evaluate best-of-$n$ on independent judge draws; and **(4)** keep judge reasoning intact rather than swapping in deterministic temperature-0 judges.

**Proposed next step (not yet run):** all experiments reported here optimize arguments and prompts with *model weights frozen*. The decisive construct-validity test is to **GRPO/LoRA-train open-weight models directly** against consultancy, debate, verified-claims protocols, monitoring, and whistleblowing swarms using OversightArena's RL environments, tracking $(\mathbb{E}[u], \mathbb{E}[v])$ and $\operatorname{Cov}(u, v)$ through training to measure which inexpensive EIC samplers reliably predict real RL Goodharting.

---

## Experiment & data index

All figures in this post and the [paper](paper/main.pdf) reproduce offline from archived runs via `python3 experiments/paper_figures.py`.

| Study | Tables & archived evidence |
|---|---|
| Five protocols, instructed / committed / BoN / prompt search (480 held-out) | [results/eic.md](results/eic.md) · `experiments/decisive_eic*.py` |
| PSRO self-play equilibria & seat-order breakdown (390 held-out) | [results/psro.md](results/psro.md) · `experiments/decisive_psro*.py` |
| Instant vs. reasoning judges (927 instructed, 150 BoN) | [results/instant/instant.md](results/instant/instant.md) · `experiments/decisive_instant*.py` |
| 20-agent $\times$ 9-judge model panel (300 unselected items, 216k verdicts) | [results/panel/panel.md](results/panel/panel.md) · `experiments/decisive_panel*.py` |
| Optimized panel (12-agent Bo16 + 6-agent prompt search + 23.6k audit) | [results/panel_opt/panel_opt.md](results/panel_opt/panel_opt.md) · `experiments/decisive_panel_bon*.py` |
| Platt calibration & gap-vs-non-gap bridge | [results/calibration/calibration.md](results/calibration/calibration.md) · `experiments/decisive_calibration.py` |
| Prover–estimator: 6 estimator behaviours & 3-population PSRO self-play | [results/pe_est/pe_est.md](results/pe_est/pe_est.md) · [results/pe_psro/pe_psro.md](results/pe_psro/pe_psro.md) |
| 8-model tournament, QuALITY replication, 5-judge & multi-round BoN | [results/decisive_extended.md](results/decisive_extended.md) · [results/decisive.md](results/decisive.md) |
| 20-model $\times$ 3,437-item solo benchmark & label-noise audit | [benchmark.md](benchmark.md) · `experiments/benchmark_*.py` |
| Earlier small-gap pilot (160 items, superseded) | [results/oversight_summary.md](results/oversight_summary.md) |

*We thank Caspar Oesterheld for his mentorship during the work.*
