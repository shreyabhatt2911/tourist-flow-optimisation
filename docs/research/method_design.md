# Method design spec: crowd-aware recommendation for the Amsterdam City Card

Status: in progress. Sections are written in priority order (1 to 7); the executive summary comes last. A section marked "Pending" has not been researched yet.

Citation policy: a source appears under "References (opened)" only if its page, abstract, metadata record or PDF was read, and each entry says what was read (full text / abstract only / metadata only / secondary). Claims about a source that was not re-read are marked "(not re-checked)" and are listed under "Could not verify".

Notation used throughout: venue j, date d, hour h, user (card) i; organic = behaviour without recommendations.

## 0. Executive summary: recommended end-to-end design

_Pending (not yet researched)._

## 1. Allocation formulation

### 1.1 Recommendation

Replace the stacked penalties, the "drop top-10% popular" filter and the MMR rerank with ONE mechanism: a **capacity-priced logit allocation** (an entropy-regularised assignment with soft venue-hour capacities, solved in the dual). Every venue-hour carries one number, a *crowding price*; every user gets a *randomised* top-k list drawn from a softmax of (personal utility minus the crowding price). The same formula is the batch planner, the online policy, and the thing shown on the dashboard.

Why this one: (a) it is the entropic-OT / Sinkhorn solution, the LP dual-price solution and the online bid-price rule at the same time, so nothing is lost by not picking the others; (b) it is 30 lines of numpy and has two interpretable knobs; (c) randomisation is what removes herding (the audited system sends 57-59% of redirects to three venues because every user in the same state gets the same argmax); (d) it degrades gracefully when compliance is mis-estimated, because loads are fed back into prices.

### 1.2 Exact optimisation problem (batch form, one day d)

Inputs
- `I`: recommendation opportunities during the day (a card at venue `o_i` at time `t_i`), `J`: venues open that day.
- `u_ij`: systematic utility of venue j for opportunity i from the relevance/choice model of section 5 (already contains distance disutility; `-inf` if j is infeasible: closed, already visited by this card, beyond the travel cap).
- `p0_ij = softmax_j(u_ij)`: organic next-venue probabilities (what the user would do unprompted).
- `h_ij`: arrival hour at j if i goes there (`t_i` + remaining dwell at `o_i` + travel time).
- `w_j(k)`: occupancy kernel, the share of arrivals at j still inside k hours after arrival (section 2).
- `B_jh`: forecast organic occupancy of j at hour h (section 2); `C_j`: comfort capacity (section 2).
- `a`: planning compliance, the probability that a recommendation shown to i changes i's next venue to the one sampled for slot 1 (section 3).

Decision: `pi_ij >= 0`, `sum_j pi_ij = 1` for every i (a probability distribution over what i is steered to; `pi = p0` means "no steering").

Projected occupancy (linear in pi; note the removal credit for the organic choice):

```
L_jh(pi) = B_jh + a * sum_i ( pi_ij - p0_ij ) * w_j(h - h_ij)
```

Problem (P):

```
max_pi   sum_i sum_j pi_ij * u_ij                      (user utility)
       + eps * sum_i H(pi_i)                           (entropy: spread, H = -sum_j pi_ij log pi_ij)
       - lam * sum_{j,h} C_j * psi( L_jh(pi) / C_j )   (convex over-capacity penalty)
s.t.     pi_i in simplex over feasible j, for all i
```

with `psi(x) = 0.5 * max(0, x - theta)^2` (default `theta = 0.9`: start pricing at 90% of comfort capacity). (P) is a concave maximisation with a unique solution. First-order conditions give the closed form

```
pi_ij  =  softmax_j( ( u_ij - a * price_ij ) / eps )
price_ij = sum_k w_j(k) * mu_{j, h_ij + k}                    (price of the hours the visit would occupy)
mu_jh  = lam * max(0, L_jh(pi)/C_j - theta)                    (crowding price of venue-hour (j,h))
```

So the solution is "multinomial logit with a per-venue-hour price", and the prices are a fixed point. Solve by damped fixed-point iteration (method of successive averages), which is the standard algorithm for logit stochastic network loading:

```
mu = 0
for n in 1..N_iter (20-50 is plenty at 109 venues x ~14 hours):
    pi   = softmax((u - a * (W @ mu)[j, h_ij]) / eps)           # rows = opportunities
    L    = B + a * scatter_add((pi - p0) * w)                    # venue-hour occupancy
    mu_n = lam * np.maximum(0, L / C[:, None] - theta)
    mu   = mu + (mu_n - mu) / (n + 1)                             # MSA damping
```

Variants, all the same code path:
- Hard caps instead of soft ones: replace the explicit price function by dual ascent `mu_jh <- max(0, mu_jh + eta*(L_jh/C_j - 1))`; this is the unbalanced (inequality-constrained) Sinkhorn / dual of the capacitated transport LP. Not recommended as default: capacities here are statistical conventions, not fire limits (section 2), so a hard cap is false precision.
- `eps -> 0` recovers the LP / min-cost-flow vertex solution (deterministic, brittle, herds on ties). Keep this only as the **oracle upper bound** in evaluation.
- `eps = 1` with `mu = 0` reproduces organic behaviour exactly (`pi = p0`), which gives a built-in sanity test: with prices off, the policy must produce zero net redirection.

### 1.3 Online form (what the app runs)

State per day: projected occupancy `Lhat_jh`, initialised to the forecast `B_jh` (optionally warm-started with the batch solution's prices from the planning run on forecast demand).

```
on scan(card, venue j, time t):                    # ground truth arrives
    replace forecast by fact: Lhat[j, hour(t)+k] += w_j(k) * (1 - forecast_share_already_counted)
on recommendation_request(i):
    mu     = lam * max(0, Lhat / C - theta)                          # recompute, stateless
    score  = (u_i - a * price_i(mu)) / eps
    list_i = gumbel_top_k(score, k)                                   # Plackett-Luce sample w/o replacement
    for r, j in enumerate(list_i):                                    # commit expected induced load
        Lhat[j, h_ij + k] += a * e_r * w_j(k)       for k in 0..K
        Lhat[j', ...]     -= a * e_r * p0_ij' * w_j'(k)               # removal credit, all j'
    log(i, list_i, propensities, mu snapshot)                         # enables later off-policy evaluation
```

- `gumbel_top_k`: add i.i.d. Gumbel(0,1) noise to each score and take the k largest; this is an exact sample without replacement from the Plackett-Luce distribution with those scores (Kool, van Hoof & Welling 2019).
- `e_r`: share of followed recommendations that go to slot r. No tourism-specific estimate was found; default geometric `e_r proportional to 0.6^(r-1)` (k=3: 0.51, 0.31, 0.18), sensitivity 0.4-0.8, flagged as an assumption. Singh & Joachims (2018) use the DCG discount `1/log2(1+r)` as position bias, which is flatter (k=3: 0.47, 0.30, 0.23 after normalisation).
- This is the "bid-price" control of revenue management and the dual-descent rule of online allocation: accept the option maximising value minus the current resource price, then update the price from consumption. Balseiro, Lu & Mirrokni show that the dual-update version has O(sqrt(T)) regret under i.i.d. arrivals, stays near-optimal under periodic/ergodic arrivals and degrades gracefully under corruption, without needing a demand forecast. The explicit price function above is the penalty-method analogue and has no step size to tune.

### 1.4 From solution to a top-k list per user

1. Scores `s_ij = (u_ij - a*price_ij)/eps` over feasible venues.
2. Sample k venues without replacement by Gumbel-top-k. Show them in sampled order.
3. Optional product rule, applied after sampling and logged: at most 2 of k from the same category (replaces MMR; the randomisation already diversifies across users, MMR only diversifies within one list).
4. Deterministic mode for the demo/dashboard ("show me the list for this persona"): show the top-k by `s_ij` and the sampling probabilities next to them, with a banner that live users receive draws from these probabilities.

Exact exposure control (an LP over doubly-stochastic rank matrices followed by a Birkhoff-von Neumann decomposition, as in Singh & Joachims 2018) is not needed at k <= 5: the Plackett-Luce sample hits the target slot-1 marginals exactly and lower slots approximately; the load accounting uses the realised list, so the approximation error does not accumulate.

### 1.5 How compliance uncertainty is handled

1. **In the plan**: `a` scales induced load. Asymmetry matters: if true compliance is *higher* than planned, recommended venues overshoot (herding); if *lower*, relief is merely smaller. Therefore plan with the optimistic (high) scenario value of `a` from section 3 and report outcomes under all three scenarios. This is the opposite of the intuitive "be conservative, assume few comply".
2. **In the loop**: scans are ground truth. Because the recommended venue's price is recomputed from `Lhat`, which is overwritten by actual scans, a wrong `a` produces a transient error of at most one travel-time lag, not a persistent one. This is the property the audited system lacked (its load counters were never active).
3. **Headroom guard**: cap planned induced arrivals at any venue-hour to a fraction `kappa` of forecast headroom, `a * sum_i pi_ij <= kappa * max(0, theta*C_j - B_jh)`, default `kappa = 0.5`. Implement as a price floor that goes to +inf when the guard binds. It makes "never make a quiet venue crowded" a hard promise that can be shown to partners.
4. **Learned online**: if the app is linked to the card id, compliance is directly observable (a scan at a recommended venue within, say, 3 hours of display). Estimate `a` with a Beta-Binomial posterior per month and plug the posterior 80th percentile into the plan. Because the policy is randomised and propensities are logged, this also yields the first dataset on which genuine off-policy evaluation is possible (section 4).

Monotonicity requirement (acceptance test): net over-capacity reduction must be non-decreasing in adoption over 5%-50%. The audited heuristic fails this; a priced allocation passes by construction in the model, because the marginal redirect faces the load created by all previous ones.

### 1.6 Defaults and ranges

| Parameter | Meaning | Default | Range to sweep | Basis |
|---|---|---|---|---|
| `eps` | temperature (in units of logit utility) | 1.0 | 0.3-2.0 | 1.0 = probability matching to organic choice; <0.3 approaches the herding LP solution |
| `lam` | steering strength (utility units per 100% overload) | set by Pareto sweep (section 6); start 2.0 | 0-10 | with `a = 0.2`, `lam = 2` means a venue 50% over threshold loses 0.2 logit units, roughly an 18% drop in odds |
| `theta` | price starts at this load/capacity | 0.9 | 0.7-1.0 | design choice |
| `a` (plan) | compliance used in load projection | 0.20 | 0.05 / 0.10 / 0.20 scenarios | section 3 |
| `kappa` | max share of headroom the plan may fill | 0.5 | 0.25-1.0 | design choice |
| `k` | list length | 3 | 3-5 | UI |
| `e_r` | slot shares | 0.6^(r-1), normalised | 0.4-0.8 | assumption |

### 1.7 Evidence

- **Recommendation-induced congestion is real and has been measured in the field.** Chiang et al. (2026) formalise it for the NYC high-school match, show that naive recommendations sharply reduce acceptance rates at recommended programmes, and allocate recommendations with a congestion-aware bilevel "optimise and simulate" procedure; in their RCT 16.4% of treated applicants ranked a recommended programme vs 10.5% of controls (p = 0.011), and no treated applicant was rejected from a recommended programme. Their conclusion, that recommenders in capacity-constrained settings must be designed as market-shaping interventions, is exactly the audit finding here. (Abstract opened; the optimisation details were not on the page.)
- **Entropic OT for congestion in recommendation.** ReCon (Mashayekhi et al. 2023) adds an entropic-OT term solved by Sinkhorn to a job recommender's objective and reports Pareto improvements in congestion at near-constant NDCG/recall; SiMCa (Daoud et al. 2022) uses the plan `pi_ij = a_i * exp(M_ij/eps) * b_j` with item capacities as column marginals and motivates it with hospital and route recommendation. Both confirm the functional form used above; both fix column marginals to capacity, which is wrong here (we do not want to fill venues), hence the inequality/penalty version.
- **Capacity in the training loss is the weaker option.** Christakopoulou, Kawale & Banerjee (2017) add a surrogate capacity loss on expected usage `sum_i p_i * sigma(r_ij)` to PMF/BPR/GeoMF with a trade-off `alpha`; capacity loss falls but rating error rises (e.g. RMSE 0.38 to 0.71 on MovieLens-100K at `alpha = 0.2`), and capacities are static. Note that their expected-usage definition already contains a per-user "propensity to listen" `p_i`: the compliance term `a` above has precedent.
- **Online dual prices.** Balseiro, Lu & Mirrokni (Operations Research; arXiv 2011.10124): decision `argmax_x f_t(x) - mu_t' b_t(x)`, update `mu_{t+1} = Proj_{>=0}(mu_t - eta*(rho - b_t(x_t)))`, regret O(sqrt(T)) i.i.d., O(sqrt(T) + delta) under non-stationarity, O(sqrt(qT)) for periodic input. Agrawal, Wang & Ye (2014) is the earlier learn-prices-then-threshold version.
- **Exposure-constrained ranking.** Singh & Joachims (2018): `max u'Pv` over doubly stochastic `P`, exposure of item i = `sum_j P_ij v_j`, sampled via Birkhoff-von Neumann. Establishes that the right object under exposure constraints is a *distribution* over rankings, not a ranking.
- **Central allocation beats selfish choice under queues.** Liu, Wood & Lim (2020, SCAIR) allocate theme-park itineraries centrally and report 79-93% lower queue-time ratio than popularity/distance baselines in simulation, but with constant capacities and no validation against observed crowding. Useful as precedent, weak as evidence.
- **Welfare framing.** Mladenov et al. (2020) show that myopically matching every user to their best item is poor for long-run social welfare and that the optimum is a constrained matching; same structure, different constraint (provider viability instead of venue capacity).
- **Crowd-aware tourism recommenders in simulation.** Merinov & Ricci (RecSys 2024; Applied Soft Computing 2026) use the linear scalarisation `argmax sum_j x_j((1-lambda) u_nj + lambda v_j)` with `v_j > 0` for non-overcrowded POIs and find a range of `lambda` with positive uplift for both tourist and destination, and harm to both when `lambda` is over- or under-set. Their destination utility `v_j` is static; the price `mu_jh` above is its load-responsive generalisation.

### 1.8 Alternatives rejected

| Formulation | Verdict | Why |
|---|---|---|
| Per-hour LP / min-cost flow | Keep as oracle only | Needs the whole batch in advance; vertex solutions are deterministic and identical for identical users, so partial or excess compliance turns into herding; no natural top-k; no stochastic logging |
| Balanced Sinkhorn (fixed venue marginals) | Rejected | Forces venues to be filled to a target; needs demand = supply; the inequality version collapses to the recommended method |
| Congestion prices / dual prices | **Adopted** (this is the recommended method seen from the dual) | |
| Exposure-constrained ranking LP + BvN | Rejected for now (size L) | Exact but heavy; at k <= 5 Gumbel-top-k with realised-list accounting is sufficient |
| Online matching / bid-price control | **Adopted as the online form** | Same prices, updated from realised load |
| Capacity loss inside model training (Cap-PMF/BPR) | Rejected | Static capacities, hurts accuracy, entangles relevance and policy so neither can be evaluated separately |
| Bilevel optimise-and-simulate (Chiang et al.) | Use the idea in evaluation, not in serving | Right when responses are strategic and one-shot (school match); here feedback from scans makes a simple closed loop adequate |
| Current stacked penalties + MMR | Rejected | Audit: worse than random redirection on net overflow, worsens with adoption |

### 1.9 Implementation sketch

- **S (1-2 days)**: `allocate(u, p0, h, B, C, w, a, eps, lam, theta)` returning `pi` and `mu` (fixed-point loop above); `gumbel_top_k`; unit tests: (i) `lam = 0, eps = 1` gives `pi == p0`; (ii) total probability preserved; (iii) no venue-hour with `B < theta*C` ends above `theta*C + tolerance` when the headroom guard is on; (iv) overflow reduction non-decreasing in adoption.
- **M (3-5 days)**: online event loop with `Lhat` overwrite from scans and propensity logging; day-level replay harness wiring (section 4); dashboard panel: venue-hour price heatmap, "why was this recommended" = utility bar minus price bar.
- **L (optional)**: integral dual updates with hard caps; exact exposure LP; multi-step (itinerary) version where the price of later hours enters a short-horizon plan.

## 2. Capacity and crowding proxy

### 2.1 Recommendation

Call the quantity what it is: **card-holder occupancy relative to the venue's own historical busy level**. It is a relative, per-venue, scale-free index, not a headcount and not a safety capacity. It is defensible for *comparing policies on the same data*, and not defensible for statements like "the Rijksmuseum is 12% over capacity".

**Load** (card-holders present), per venue j, date d, hour h:

```
A_jdh  = number of scans at j on date d with timestamp in [h, h+1)                    (arrivals)
L_jdh  = sum_{k=0..K}  A_{j,d,h-k} * S_j(k)                                            (occupancy)
S_j(k) = P(dwell_j > k + 0.5 hours), truncated to 0 after closing time                 (survival kernel; S_j(0) ~ 1)
```

This is the mean of an infinite-server queue with time-varying arrivals: expected number present = arrivals convolved with the dwell-time survival function (Eick, Massey & Whitt 1993). Two consequences from that paper matter here: occupancy peaks *later* than arrivals, and the result depends on the dwell distribution beyond its mean, so use a distribution, not a constant.

**Dwell time** `dwell_j ~ LogNormal(log m_j, sigma)`, with `sigma = 0.5` (range 0.35-0.7) and median `m_j` estimated in this order of preference:
1. *From the scans themselves (upper-bound method)*: for every same-day consecutive pair (j then j') of one card, `gap = t' - t = dwell_j + travel(j,j') + slack`. Restrict to pairs where j' is within 1 km (travel and slack small), `gap <= 5 h`, subtract walking time at 4.8 km/h on 1.3 x haversine distance, and take a **low quantile** of the remainder, default the 30th percentile (sensitivity: 20th-50th), as `m_j`. The median over-estimates because of lunch and wandering; the minimum is noise. Require >= 200 pairs, otherwise fall back.
2. *Category prior* (hierarchical shrinkage): `m_j = (n_j * m_j_hat + n0 * m_cat) / (n_j + n0)`, `n0 = 200`, with category medians estimated the same way. Sensible sanity range: canal cruise 1.0-1.25 h (fixed by the product), large museum 2-3 h, small museum 0.75-1.25 h, zoo/park attraction 3-4 h.
3. *External anchor*: venue websites' "recommended visit time" or Google "people typically spend" (manual, 109 rows). Use to validate (rank correlation with method 1), not to replace.

Known bias of method 1: cards with two same-day scans close together are "collectors" with shorter visits, so `m_j` is biased low. Therefore every headline number must be reported for dwell multipliers {0.5, 1.0, 1.5}, and the acceptance criterion is that the *ranking of policies* does not change across them.

**Capacity** ("comfort threshold"), fitted on the training period only:

```
C_j = Quantile_q { L_jdh : d in train, h in opening hours of j, A-data available },   q = 0.90   (sweep 0.80, 0.85, 0.90, 0.95)
C_j = max(C_j, C_min),   C_min = 10 card-holders present        (stops tiny venues from being "crowded" at 3 people)
```

Recompute per catalogue epoch (section 5) because the card's venue mix, and therefore each venue's card share, changes. The Amsterdam municipal Druktebeeld app used the same convention: per-location thresholds mapping counts to "niet druk / druk / te druk". If Amsterdam & Partners can supply even rough absolute comfortable capacities or timeslot quotas for the 10-15 pressure venues, use those instead for those venues; that single input would upgrade the KPI from relative to absolute.

### 2.2 Primary KPI: net over-threshold visitor-hours reduction (NOR)

```
OV(policy) = sum over test days d, venues j, open hours h of   max(0, L_jdh(policy) - C_j)          [card-holder-hours above threshold]
NOR        = 1 - OV(policy) / OV(organic)
```

"Net" because overflow created at receiving venues is counted against the policy. Always decompose it:

```
relief_jdh = max(0, ov_org - ov_pol),   harm_jdh = max(0, ov_pol - ov_org),   ov = max(0, L - C)
NOR = ( sum relief - sum harm ) / OV(organic)            report sum relief and sum harm separately
```

Because OV is in absolute card-holder-hours, large venues dominate and tiny ones barely register, which is the intended weighting. Report NOR with a day-block bootstrap CI (section 4) and against three reference policies: organic (0 by definition), uniform-random redirection among feasible venues, and the hindsight LP oracle; quote the **share of the oracle gap closed**, `(NOR_policy - NOR_random) / (NOR_oracle - NOR_random)`.

### 2.3 Secondary KPIs

| KPI | Formula | Why |
|---|---|---|
| Harm share | `sum harm / sum relief` | A partner-facing promise: "for every 10 visitor-hours relieved, at most x are created elsewhere" |
| Newly over-threshold venue-hours | count of (j,d,h) with `L_org <= C_j < L_pol` | Did we make any quiet place busy? Should be ~0 with the headroom guard |
| Peak ratio | per venue-day `max_h L/C`; report mean and p95 over venue-days, for the top-15 venues | What a visitor experiences at the worst hour |
| Over-threshold exposure | share of *visits* (not venue-hours) that arrive when `L/C > 1` | Visitor-weighted crowding, the quantity that links to experience |
| Herding index | share of redirects received by the top-3 receiving venues; and effective number of receivers `1 / sum_j s_j^2` | The failure found by the audit (57-59% to three venues); target: top-3 share below 25% |
| Efficiency | over-threshold visitor-hours removed per 100 accepted redirects | Separates "good targeting" from "more nudging" |
| Spatial spread | share of visits outside Centrum; Gini of daily visits across venues | The policy goal Amsterdam & Partners states for the card (spreading to lesser-known venues) |
| Monotonicity in adoption | NOR at adoption 5/10/20/35/50% | Must be non-decreasing |

### 2.4 User-cost metrics

| Metric | Formula | Notes |
|---|---|---|
| Expected utility change | `dU = mean_i [ sum_j q_ij u_ij - sum_j p0_ij u_ij ]`, `q` = choice probabilities under the policy (section 3) | In logit units; also convert to "equivalent walking minutes" by dividing by the distance coefficient |
| Consumer-surplus change (logsum) | `dCS_i = log sum_j exp(v_ij + delta*1[j recommended]) - log sum_j exp(v_ij)` evaluated with and without the salience term counted as real utility | Report both: salience is attention, arguably not welfare |
| Relevance displacement | organic rank of the accepted venue; share of shown items inside the user's organic top-10 | Simple, model-light |
| Extra travel | mean and p90 additional metres per accepted redirect vs the organic choice | Directly explainable |
| Card value realised | sum of gate prices of venues visited per card-day, policy vs organic | The tourist's own value-for-money metric for a pass product |
| Visits per card-day | must not fall | Guards against recommendations that waste the day in transit |

### 2.5 Is a relative overload metric defensible? What to claim

Defensible:
- Within-venue comparisons over time and between policies: a quantile-of-own-history threshold is invariant to the unknown card share `s_j = card visitors / all visitors`, provided `s_j` is stable within an epoch.
- Moving one card-holder moves one real person: absolute relief at the origin and absolute burden at the destination are real, whatever `s_j` is.

Not defensible, and to be stated in the README:
- Whether the destination was *actually* comfortable. A venue with a small card share can be full of non-card visitors while its card load looks quiet. Card data are a selected sample with price-distorted behaviour (Dalle Nogare & Scuderi 2024 list strong sample selection, price distortion and limited personal data as standard problems of destination-card data).
- That measured density equals experienced crowding: Sanz-Blas, Buzova & Garrigos-Simon (2024, n = 537) report only a weak association between objective and perceived human crowding.
- Venues with mandatory timeslot booking: their load is capped by the venue, so scans there reflect quota, not demand (from memory, not re-verified for each venue: several large Amsterdam museums require City Card holders to reserve a start time). Flag these venues and report KPIs with and without them.

Cheap validation that turns the proxy from asserted to checked (size M): (i) collect published annual visitor totals for the top-30 venues and compute `s_j`; show KPIs are stable when venues with `s_j < 5%` are excluded; (ii) correlate the mean hour-of-week profile of `L_jdh/C_j` with Google Popular Times for the same venues (the TU Delft thesis listed in section 7 builds a tourist-pressure measure from Popular Times and review counts); (iii) for outdoor/area crowding, compare Centrum-district totals with the municipal CMSA pedestrian counts (public API listed in the Druktebeeld register entry).

### 2.6 Alternatives rejected

- *Arrivals per hour as load* (current code): ignores dwell, so a zoo and a 20-minute exhibit with the same scans look equally crowded, and the peak is placed one to two hours too early.
- *Pooled hour-of-day loads* (current evaluation): averages away the days on which overload happens; the audit already rejected it.
- *One global quantile across venues* (the current `should_intervene` takes a quantile across venues within an hour): flags the same big venues always, regardless of their own normal level.
- *Fixed dwell of 1 or 2 hours for all venues*: acceptable only as a sensitivity arm.
- *Physical capacity from floor area*: no data, and safety capacity is far above comfort capacity.

### 2.7 Implementation sketch

- **S**: `occupancy(arrivals[j,d,h], kernel[j,k])` by convolution; `capacity(train_occupancy, q, C_min)`; `overflow`, `NOR`, relief/harm decomposition; unit test with a hand-built two-venue example.
- **M**: dwell estimation from consecutive scans with shrinkage and a table of `m_j` checked against external anchors; opening-hours table; epoch-specific capacities; the sensitivity grid (q x dwell multiplier).
- **L**: card-share calibration with public visitor counts; Popular Times / CMSA validation.

### 2.8 Evidence and its limits

Opened: Eick, Massey & Whitt 1993 (abstract) for the occupancy formula; Dalle Nogare & Scuderi 2024 (abstract) for card-data limitations; Sanz-Blas et al. 2024 (abstract) on objective vs perceived crowding; Druktebeeld register entry for per-location thresholds and for the CMSA endpoint; Yoshimura, Krebs & Ratti 2017 (abstract only) as the reference design for measuring museum length of stay with check-in and check-out sensors, which is exactly what entry-only scans lack. I found no published method for estimating attraction dwell time from entry-only pass scans; the consecutive-scan upper-bound estimator above is my own proposal by analogy with trip-chaining in entry-only transit smart-card data and must be presented as an assumption with sensitivity analysis, not as an established method. How the VeronaCard papers (Migliorini et al.; ARTEMIS) derive occupancy from swipes could not be checked: all full texts returned HTTP 403.

## 3. Tourist choice / acceptance model

_Pending (not yet researched)._

## 4. Evaluating with no logged recommendations

_Pending (not yet researched)._

## 5. Relevance model at this scale

_Pending (not yet researched)._

## 6. Weight tuning

_Pending (not yet researched)._

## 7. Prior art

_Pending (not yet researched)._

## References (opened)

_Pending (not yet researched)._

## Could not verify

_Pending (not yet researched)._
