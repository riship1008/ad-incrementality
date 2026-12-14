# Interview prep: Ad Incrementality & Targeting

Every number here is in `reports/metrics.json`, written by the notebook cell that computed it.

## Resume bullets (XYZ)

**Ad Incrementality & Targeting Analysis**, Personal Project · BigQuery SQL, Python, scikit-learn, Tableau

- Measured a **59% lift in conversions** (95% CI 54–65%) from advertising across **14M users** in a randomized experiment by running
  significance tests, sample-ratio-mismatch checks, CUPED variance reduction, and IV exposure analysis in BigQuery SQL and Python
- Found that targeting the **top 10% of users captured 71% of incremental conversions** by benchmarking T-/S-learner uplift models
  against a response model on 4.2M held-out users in scikit-learn, and showed the response model won because the ad effect was multiplicative
- Recommended targeting the **top 40% of users**, projected to keep **95% of incremental conversions at 40% of spend** (simulated) by
  modeling budget scenarios with bootstrap confidence intervals and presenting them in a Tableau Public dashboard

*Swap-in alternatives:* "…showed the naive exposed-vs-unexposed comparison overstated the ad effect by **1.64×**…" ·
"…cut visit-metric confidence intervals **17%** with CUPED…"

## 2-minute walkthrough

1. **Question (15s):** Criteo ran a holdout test: 85% of 14M users could see ads and 15% couldn't. Did ads *cause* conversions, and if
   budget is cut, who should we keep paying to reach?
2. **Trust first (15s):** I checked data quality and sample ratio mismatch before looking at any lift. The split is exactly 85/15 and
   no control user was ever exposed. I also found the raw file is sorted by arm, which would silently break naive sampling.
3. **Readout (25s):** Conversion rose from 0.194% to 0.309%, a 59% relative lift with a 95% CI of 54–65%, and visits rose 27%. Only 3.6% of
   treated users actually saw an ad, so I used an IV estimator: for users who saw one, ads added 3.2 points of conversion. The
   naive exposed-vs-unexposed comparison overstates that by 1.64×, because the ad auction picks high-intent users.
4. **Targeting (35s):** I built T- and S-learner uplift models and compared them with a plain response model on held-out data using
   uplift curves. The surprise was that the response model won. I tested why: relative lift is about +45% in every segment, so ads
   scale everyone's odds proportionally, which makes the likeliest converters also the most persuadable in absolute terms. The
   uplift models were just noisier, because the control model learns from only ~2,400 conversions.
5. **Decision (20s):** Ranking by that model, the top four deciles in a row each have statistically positive lift, the fifth doesn't, and every decile after that adds less than 0.1 incremental conversions per 1,000 users. Targeting
   the top 40% keeps 95% of incremental conversions for 40% of spend, 2.4× more efficient. That's simulated on held-out data, with costs as an assumption.
6. **Limits (10s):** It's one campaign, auction prices would likely narrow the efficiency gain, and the economics are simulated.

## Expected questions

**Why can't you just compare people who saw the ad with people who didn't?**
Who sees an ad isn't random. The auction shows ads to active, in-market users who would convert more anyway. In this data, treated
users who *weren't* shown an ad convert *less* than the control group (0.119% vs. 0.194%), which is direct evidence of selection.
The naive gap (+5.25 pp) is 1.64× the causal effect (+3.20 pp). Randomization fixes this because a coin flip, not user intent,
decides who is eligible, so both groups have the same mix of intent and any difference is caused by the ads.

**Why was the split 85/15, and is that a problem?**
Every held-out user is a user you don't advertise to, which is lost revenue, so businesses keep holdouts small. Imbalance doesn't bias
the estimate, since randomization still makes the groups comparable. It only costs precision, because variance is dominated by the smaller arm.
With 2.1M control users that's fine: the test can detect a 4.8% relative conversion lift. The thing to check is that the split *matches the
design*, which is the SRM test.

**What's the difference between "likely to convert" and "persuadable"?**
Likely to convert = high P(convert | ad). Persuadable = high P(convert | ad) − P(convert | no ad). In the top decile of likely converters,
69% of conversions would have happened without ads, so per user they're mostly "sure things". But here the ad effect is
multiplicative (+45% everywhere), so the absolute gain is still biggest for them. That's why the response model ranked best. I'd still
evaluate with uplift curves, because on a campaign where ads change *who* converts, the ranking would differ.

**What do the p-value and confidence interval mean, in plain words?**
p-value: *if ads did nothing*, the chance that random assignment alone would produce a gap at least this big. Here it's essentially zero. It is **not** the
probability that ads work. 95% CI: the range of lifts consistent with the data. Built this way across many repeated experiments, 95%
of intervals would contain the true lift. Ours is +54% to +65%, so even the pessimistic end is a large effect.

**What's CUPED and why did it help visits but barely help conversions?**
It subtracts the part of each user's outcome predictable from pre-experiment data, which leaves the effect unbiased but reduces noise by about ρ².
The covariate correlates 0.58 with visit (17% narrower CI) but only 0.28 with conversion (4%), because rare outcomes are hard to predict.

**What's the IV / CACE estimate?**
Random assignment is an instrument for exposure: it changes exposure but only affects conversion *through* exposure. CACE =
ITT ÷ (exposure rate in treatment − in control) = 0.115 pp ÷ 3.6% = 3.2 pp. It's the effect on users the auction would actually reach.

**How did you avoid overfitting the model choice?**
I split the data 60/10/30, chose the policy on validation AUUC, and only then scored the untouched test set. Bootstrap CIs on AUUC show the ranking among the
top models is close, so I didn't oversell the response model's margin.

**What would you do next?**
Run a follow-up test that actually holds out the bottom 60% to confirm the simulated savings. Use exposure-cost data to replace the cost
assumption. Try an X-learner, which handles imbalanced arms better. Investigate the bottom-decile cluster that every model mis-ranks.
