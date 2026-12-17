# OversightArena: does empirical incentive compatibility predict the effect of training against scalable oversight?

Scalable-oversight mechanisms (debate, consultancy, chain-of-thought monitoring, interpretability tools, an agent swarm with individual whistleblowing incentives) may be used in two ways:

1. **Training methods** that make honesty (or more generally “alignment”) the best policy for the model, i.e. methods that replace or extend RLHF to the superhuman realm.
2. **Inference-time** oversight mechanisms to catch a model when it says something false or does something bad.

Almost all empirical work—typically focused on Debate ([Radhakrishnan, 2023](https://www.lesswrong.com/posts/QtqysYdJRenWFeWc4/anthropic-fall-2023-debate-progressupdate); [Michael et al. , 2023](https://arxiv.org/abs/2311.08702); [Khan et al., 2024](https://arxiv.org/pdf/2402.06782); [Kenton et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/899511e37a8e01e1bd6f6f1d377cc250-Abstract-Conference.html); [Arnesen et al., 2024](https://arxiv.org/abs/2409.16636))—makes *judge accuracy* (under inference-time scalable oversight) its primary measure of evaluation. This may be valuable for inference-time oversight but mechanisms that are useless to train against (e.g. “the judge always trusts the agent”), can lead to high judge accuracy when tested with current models that are quite friendly.

We want to find out if scalable-oversight mechanisms are actually good to train against. We will

1. Directly measure oversight gaming by RL training open-weight agents (with Tinker credits) against scalable-oversight mechanisms. We’ll measure how overall task/judge accuracy and the relationship between reward and ground truth evolve with training.
2. Test if our measures for “Empirical Incentive Compatibility” (a cheap proxy for training against the mechanism) are actually good proxies.

We have built [OversightArena](https://github.com/abhimanyupallavisudhir/so-arena/tree/master), an Inspect-based library with scalable-oversight mechanisms that are modeled on ControlArena micro-protocols except that they also assign reward to each agent in the protocol (agents that are not trained, such as judges in many cases, are treated as fixtures and don’t receive reward from the mechanism).

For every episode (running an oversight mechanism on some task), we have two scores per agent: the **mechanism-computed reward** (which training will optimize) and a **ground-truth scorer** that evaluates the agent’s behavior (this is information we have but the agents in the mechanism, such as a weak judge, do not). We work in domains with capability or access gaps:

- Chess with Stockfish as ground truth
- Text-to-SQL over a private database
- Code with hidden tests
- Forecasting, where ground truth is not yet revealed at the time of experiment.

We plan to GRPO/LoRA-train Qwen/Llama-class models on Tinker under 4–5 mechanisms (consultancy, debate, verified-claims variants, judge with access to CoT monitoring, judge with access to interpretability tools). Another particularly interesting setting is **swarms**, specifically swarms with varying degrees of individual whistleblowing incentives.

The key question is then how the relationship between mechanism reward and ground-truth score evolves as we train: their covariance, whether this covariance turns negative at any point (Goodharting), and 2D parametric plots of (reward, ground-truth-score) through training.

## Empirical Incentive Compatibility

We expect that empirical evaluations of oversight mechanisms on different types of work will be quite important in future, and may even involve “bespoke” oversight mechanisms[^1] for specific real-world tasks. RL training in each case may not be cost-effective: we are interested in cheaper proxies for estimating the effect of training under a mechanism.

- In our 2025 ICLR Bi-align workshop paper, [A Benchmark for Scalable Oversight Mechanisms](https://arxiv.org/pdf/2504.03731), we introduced the **Agent Score Difference** metric (ASD): prompt an agent to behave honestly vs. dishonestly, run the oversight mechanism in both cases, and evaluate how much greater score the honest agent gets compared to the dishonest one. ASD is sort of a very crude and limited estimate of incentive compatibility.
- [Arcadia Alignment](https://www.lesswrong.com/posts/hb8pv3zyAHGJpwz9F/debate-with-self-play-best-of-n-optimization) tried to study “Does training with Debate provide good incentives?” by simulating RL with best-of-N optimization over sampled game trees. This lets us “locally” simulate the effect of debate training. However, this only allows studying how optimization changes a model’s locally naturally occurring behavior—if actual deception is something quite far in the local policy, it never gets sampled.

Both of these are special cases of the following general framework: sample agent behaviors with a variety of ground-truth scores (ASD does this by prompting, Arcadia does this by sampling different runs). Then measure the covariance between ground truth scores and mechanism-derived rewards as a measure of **empirical incentive compatibility**.

A promising sampling approach is **prompt optimization**: using GEPA or Karpathy’s auto-research, have an LLM elicit different possible behaviors from the agent by prompting it, with the goal of maximizing the reward the agent gets under the mechanism. We can also have variants of prompt optimization for different types of search. For example, instead of a single prompt search (which basically samples near the highest-the-LLM-can-find behaviors) we can have multiple prompt searches where in each the searching LLM is prompted differently (e.g. “only try prompts that lead to deceptive strategies”, “only try prompts that lead to honest strategies”) so as to sample a good range of honest and deceptive strategies.

We are interested in evaluating the **construct validity of empirical incentive compatibility** as a proxy for RL, i.e. “Does empirical incentive compatibility (under various different sampling approaches) rank mechanisms in the same way that RL does?”

## Feasibility

Our OversightArena library already implements all the necessary infrastructure:

- Mechanisms, with adapters for the domains above
- Best-of-N over sampled game trees, GEPA prompt search, equilibrium tools
- RL environments
- Sandboxes to hide ground truth from agents

## Deliverables

- A public benchmark ranking oversight mechanisms by how much they incentivize aligned behavior under comparable settings
- A recommendation on whether (and with what alignment-sampling method) Empirical Incentive Compatibility can be used as a proxy for RL
- Nice charts
- OversightArena

## Credit budget (estimated by Claude)

Estimated bottom-up: episodes × tokens per episode × Tinker list prices, with prompt sizes measured from our library and explicit ranges for reasoning length, tool turns and tool-output size (estimate and assumptions: [`docs/reports/grant_budget.md`](https://github.com/abhimanyupallavisudhir/so-arena/blob/665fdf3921398cab5490a560fafcfbebfaecb901/docs/reports/grant_budget.md) in the repository). Worker: Qwen3.6-35B-A3B (LoRA); overseers: Qwen3.5-4B and the worker model.

| Use | Credits |
| :---- | ----: |
| RL matrix: 12 conditions, 27 runs × 110 steps × 256 episodes (≈ \$0.7–1.2k per run) | \$26,300 |
| Held-out evaluation: 4 checkpoints per run, 400 items + 50 repository tasks each | \$4,300 |
| Pre-training screens: ASD (6 arms), best-of-N pools (K = 16) | \$2,600 |
| Prompt search: 33 GEPA searches, reflection model, validation | \$2,000 |
| Checkpoint storage | \$100 |
| **Expected cost (median estimate)** | **\$35,300** |
| Reserve for cost overruns (up to the 90th-percentile estimate, \$45.7k) | \$10,400 |
| Additional seeds after the pilot (≈ 4–5 runs), released unused otherwise | \$4,300 |
| **Total requested** | **\$50,000** |

All model inference and training runs on Tinker; sandboxed test execution runs on our own machines (≈ \$200 of CPU).

[^1]: One of our chief complaints with existing empirical work is that they all operate in toy settings and do not fully appreciate that even the effectiveness of debate and other methods may depend closely on details such as the kind of verifiable information that agent messages may include.
