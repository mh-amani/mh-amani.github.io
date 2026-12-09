---
title: Rao-Blackwellizing set-level advantages
subtitle: Exact all-sets advantages for set-RL, worked out for Poly-EPO
layout: default
date: 2026-09-23
keywords: reinforcement learning, language models, variance reduction
render_with_liquid: false
published: true
---

instead of monte-carlo sampling groups of rollouts, we can compute exact all-sets advantages without listing any sets. we work this out end to end for the poly-epo objective ([Poly-EPO: Training Exploratory Reasoning Models](https://arxiv.org/html/2604.17654v3), Orney, Hamid et al., 2026; mainly sections 3–4 and eqs. (8), (10) and (11)).

set-rl methods, such as poly-epo and pass@k training, generate $N$ rollouts per prompt and score subsets of $n$ rollouts with a set-level score:

- **poly-epo** rewards sets whose answers are correct and use different strategies, to encourage exploration;
- **pass@k training** rewards sets with at least one correct answer.

there are $\binom Nn$ sets: 70 at $N=8$, $n=4$, but about 10 million at $N=32$, $n=8$. sampling sets avoids listing them, but adds noise to the advantages.

averaging over all $\binom Nn$ sets, with the rollouts fixed, is the rao–blackwellization of sampling sets, for any set score. when the score depends on a set only through counts, such as how many members use each strategy and how many are correct, this average has a closed form. poly-epo is the worked example; other scores follow the same recipe.

## the advantage

for one prompt, the model generates $N$ rollouts. a set $G$ is any $n$ of them, and a set-level score $f(G)$ rates it. the advantage of rollout $i$ is the average score of sets containing $i$, minus the average over all sets:

$$
A_i=\mu_i-b,\qquad \mu_i=\operatorname{avg}_{G\ni i}f(G),\qquad b=\operatorname{avg}_{G}f(G).
$$

in poly-epo, rollout $i$ has a binary reward $r_i$ and a judge-assigned strategy label $c_i$. junk answers share a label excluded from the diversity count. a set scores

$$
f(G)=\underbrace{\frac1n\sum_{j\in G}r_j}_{\text{average reward}}\times\underbrace{\frac{\#\{\text{strategies in }G\text{, junk excluded}\}}{n}}_{\text{diversity}}.
$$

## a closed form for poly-epo

the trick is to write poly-epo's score as a sum of per-strategy pieces. each piece then needs only the chance that a random set misses that strategy.

write $S_G=\sum_{j\in G}r_j$ and $c\in G$ when strategy $c$ appears in $G$. the diversity count is a sum of indicators, so

$$
b=\frac1{n^2}\sum_{c\text{ non-junk}}\mathbb E[S_G\mathbf1\{c\in G\}].
$$

for each strategy, take the total reward contribution and subtract the part from sets missing that strategy:

$$
\mathbb E[S_G\mathbf1\{c\in G\}]
=\mathbb E[S_G]-\Pr(c\notin G)\,\mathbb E[S_G\mid c\notin G].
$$

let $R$ be the total reward, $m_c$ the number of rollouts in strategy $c$, and $R_c$ their total reward. then

$$
b=\frac1{n^2}\sum_{c\text{ non-junk}}
\left[\frac{nR}{N}-\frac{\binom{N-m_c}{n}}{\binom Nn}\frac{n(R-R_c)}{N-m_c}\right].
$$

for $\mu_i$, fix rollout $i$ in the set. the expected reward sum is $B_i$; another strategy $c$ is missing with probability $q_{c\mid i}$:

$$
B_i=r_i+\frac{n-1}{N-1}(R-r_i),\qquad
q_{c\mid i}=\frac{\binom{N-m_c-1}{n-1}}{\binom{N-1}{n-1}}.
$$

$i$'s own strategy is always present. for the others, use the same subtraction:

$$
\mu_i=\frac1{n^2}\Big[\mathbf 1\{c_i\text{ non-junk}\}\,B_i+\sum_{\substack{c\text{ non-junk}\\c\neq c_i}}\Big(B_i-q_{c\mid i}\big(r_i+\tfrac{n-1}{N-m_c-1}(R-R_c-r_i)\big)\Big)\Big].
$$

then $A_i=\mu_i-b$, in $O(N\times\text{number of strategies})$ work. if a strategy cannot be missed, its subtraction term is zero. handle $n=1$ by scoring single rollouts, and $n=N$ by returning zero advantages. use log-binomials for large $N$.

against brute-force listing on 1,100 batches ($1\le n\le N\le10$), including one strategy, all distinct strategies, and all-zero or all-one rewards, the largest error was $4\times10^{-16}$.

## other set scores

the same counting gives closed forms for other scores. each formula below matches brute-force listing to float rounding.

- **mean reward**, $f(G)=\frac1n\sum_{j\in G}r_j$: $A_i=\frac{N-n}{n(N-1)}(r_i-\bar r)$, which is dr. grpo's advantage up to a constant, for every $n$.
- **pass@k**, where $f(G)=1$ if some member is correct.
  - **all sets:** with $c$ correct rollouts out of $N$, $b=1-\binom{N-c}{n}/\binom Nn$. this is the standard pass@k estimator ([Chen et al., 2021](https://arxiv.org/abs/2107.03374)).
  - **sets containing $i$:** $\mu_i=1$ if rollout $i$ is correct, and $\mu_i=1-\binom{N-1-c}{n-1}/\binom{N-1}{n-1}$ otherwise.
  - pass@k training already uses exact advantages like these ([Walder & Karkhanis, 2025](https://arxiv.org/abs/2505.15201); [Chen et al., 2025](https://arxiv.org/abs/2508.10751)).
- **best reward in the set**, with continuous rewards. sort them so that $r_{(1)}\le\dots\le r_{(N)}$. the $j$-th smallest is the set's best with probability $\binom{j-1}{n-1}/\binom Nn$, so $b=\sum_j r_{(j)}\binom{j-1}{n-1}/\binom Nn$. $\mu_i$ is the same sum over the other $N-1$ rollouts and sets of $n-1$, with each $r_{(j)}$ replaced by $\max(r_i,r_{(j)})$.
- **number of distinct strategies**: $b=\sum_c\big(1-\binom{N-m_c}{n}/\binom Nn\big)$, with $m_c$ rollouts in strategy $c$.
- **average pairwise similarity** $s(y_j,y_k)$ within a set.
  - **all sets:** $b$ is the average over all $\binom N2$ pairs.
  - **sets containing $i$:** $\mu_i=\big((n-1)\bar s_i+\binom{n-1}2\bar s_{-i}\big)/\binom n2$, where $\bar s_i$ averages $s(y_i,y_j)$ over $j\neq i$, and $\bar s_{-i}$ averages the pairs without $i$.
  - this takes $O(N^2)$ work.

this fails for scores without such structure, for example a judge that rates the whole set at once. sets must then be sampled, and the measurements below suggest how many.

## relation to sampling

this holds for any set score $f$. let $\hat A_i$ use $K$ uniformly sampled sets, with the same subtraction of averages. if no sampled set contains $i$, it is set to zero. for $n<N$, with independent draws or sampling without replacement,

$$
\mathbb E[\hat A_i\mid\text{rollouts, rewards and labels}]
=c_KA_i,\qquad
c_K=1-\frac{N}{N-n}\Pr(\text{no sampled set contains }i).
$$

so $c_KA_i$ is the rao–blackwellized sampled estimator. we use $A_i$, dropping the common scale factor. $c_K$ approaches 1 as the probability of missing a rollout goes to zero; rollout-sampling noise remains. in statistics terms, the all-sets average is a complete [U-statistic](https://en.wikipedia.org/wiki/U-statistic), and the sampled average an incomplete one.

for poly-epo on real rollouts, with 32 rollouts and 8 sampled sets of size 4, about 34% of rollouts are never selected and receive zero advantage. over repeated set draws, sampled advantages average 0.607 times their exact all-sets values, matching the prediction.

## policy gradient

for any set score that depends only on the set's own rollouts (in poly-epo: if each label depends only on its own response), averaging over rollout batches gives the poly-epo paper's proposition 3.1 with an explicit constant:

$$
\mathbb E\Big[\sum_i\nabla\log\pi(y_i)\,A_i\Big]=\frac{N-n}{n}\,\nabla\,\mathbb E[f(y_{1:n})].
$$

on a three-action toy policy with fixed labels ($N=6$, $n=4$), listing all 729 batches gives exactly $\frac12\nabla\mathbb E[f]$, within $5\times10^{-16}$.

## results

all experiments use poly-epo on the paper's math setup: Qwen3-4B-Base on POLARIS-53K, the same math-verify reward and clustering prompt, and a local Qwen3-4B-Instruct-2507 judge. the noise measurements use the starting model; the final section compares training runs.

we generate 32 rollouts for each of 256 random training prompts (temperature 1, up to 4,096 tokens). we compare updates $\sum_i\nabla\log\pi(y_i)\,A_i$, replacing $A_i$ with $\hat A_i$ for sampled sets.

- the judge labels the first 8, 16 and 32 rollouts in separate calls. 24 of 768 calls failed; each rollout was then assigned its own strategy, as in the authors' code.
- 15% of rollouts are correct. 30% of prompts have no correct rollout at 32 and hence zero advantage; excluding them leaves 177 prompts. the judge finds 3.2 strategies per prompt and labels 18% of rollouts as junk.
- gradients are random sketches of 262,144 numbers rather than 4 billion, with inner products accurate to about 0.4%. measuring noise on advantages alone gives the same picture within 25%.

### checking the formula

compare enumeration and the closed form on the same judged rollouts, with $n=4$ as in the released implementation. times cover advantage calculation for 256 prompts, excluding generation and judging:

| rollouts $N$ | largest advantage difference | enumeration | closed form |
| ------------ | ---------------------------------- | ---------- | ----------- |
| 8            | $5\times10^{-16}$                  | 0.09 s     | 0.11 s      |
| 16           | $2\times10^{-15}$                  | 1.8 s      | 0.07 s      |
| 32           | $2\times10^{-14}$                  | 21 s       | 0.07 s      |

both methods agree up to float64 rounding (largest advantage about 0.2). enumeration is already cheap at $N=8$ but the closed form clearly helps at larger $N$. other set sizes match brute-force enumeration to $2\times10^{-15}$.

at $N=64$, $n=16$ ($5\times10^{14}$ sets), the formula takes 0.03 s for 128 prompts on a CPU. a 10-step check inside the Poly-EPO trainer at $N=8$, $n=4$ also matched on every batch: 0.000 difference at log precision, largest advantage 0.125.

### changing the sampled sets

keep the rollouts and judge labels fixed. draw $K$ sets, compute the update, and repeat 64 times per prompt. compare the sampled and exact all-sets updates by cosine (1 = the same direction).

<img src="/assets/images/rao-blackwellizing-set-rl/agreement.png" width="618">

at 32 rollouts, the cosine with the exact update rises from about 0.8 with 70 sampled sets to 0.995 with 4,096 sets. sampling more sets approaches the update that the closed form computes directly.

### changing the rollouts

now generate new answers: 4 independent batches of 32 rollouts for each of the same 256 prompts, with the model unchanged. judge each batch and compute its exact update. variation across batches measures rollout noise, including rejudging. we compare this with the extra variance from sampling sets.

<img src="/assets/images/rao-blackwellizing-set-rl/step_noise.png" width="430">

the plot shows total update variance as a percentage of rollout variance. each curve has its own all-sets baseline at 100%; values above it are the extra variance from set sampling.

| rollouts, set size | added variance, 70 sets | set sampling's share of total variance |
| --- | --- | --- |
| 8, sets of 4 (paper) | none (70 is all sets) | 0% |
| 16, sets of 8 | +25% | 20% |
| 32, sets of 8 | +48% | 32% |

at 32 rollouts, if rollout variance is 100 units, sampling 70 sets adds 48: total variance becomes 148, of which 32% comes from set sampling. sampling 256 or 1,024 sets adds 13% or 3% instead. these are variance measurements, not training-speed gains.

### training with exact or sampled advantages

we train two models for 100 steps: exact advantages versus 70 sampled sets. both use the Poly-EPO trainer, 32 rollouts, sets of 8, 128 questions per step, and learning rate $10^{-6}$, with the same questions and other settings:

<img src="/assets/images/rao-blackwellizing-set-rl/training_accuracy.png" width="704">

held-out accuracy after 100 steps: the fraction of 16 attempts per question that are correct.

| held-out set | before training | all sets  | 70 sampled sets |
| ------------ | --------------- | --------- | --------------- |
| AIME25       | 3.3%            | **10.8%** | 6.7%            |
| BeyondAIME   | 1.2%            | **4.1%**  | 3.6%            |
| Minerva      | 16%             | **33.5%** | 32.8%           |

exact advantages are ahead on all three, but with one run each, and only 30 AIME25 questions, the gap is within noise.

## closing remarks

in short, for set scores built from counts, the formula removes set-sampling noise and, personally most gratifying to me, the need to choose $K$. for poly-epo at the paper's size, all 70 sets are cheap to enumerate; the benefit is computing exact advantages at larger $N$ and $n$. the judge cost is unchanged.

the training gain over 70 sampled sets is small over these few iterations, but it is consistent.

**the code** including closed-form implementation and tests live here: [mh-amani/polyepo, branch scaling-polyepo-to-many-groups](https://github.com/mh-amani/polyepo/tree/scaling-polyepo-to-many-groups).
