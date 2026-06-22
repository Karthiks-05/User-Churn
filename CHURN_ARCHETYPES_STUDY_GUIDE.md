# Seekho Churn-Archetype Project — Study Guide

> A plain-English deep-dive to fully understand the project *before* building it.
> Companion to `CHURN_ARCHETYPE_RESEARCH_SYNTHESIS.md` (the plan) and built from
> `Imp Research papers for churning.pdf` (9 papers).
>
> **Contents:** (1) The problem · (2) Every concept explained + source paper ·
> (3) Step-by-step solution with a worked example · (4) Business insights & impact.

---

## The running example (used throughout)

Five Seekho users who all cancelled. Their **watch-minutes per week** for the 6 weeks
before they lapsed:

```
            W1    W2    W3    W4    W5    W6
Ravi       120 → 100 →  80 →  50 →  20 →   5      (slowly trailing off)
Priya      130 → 140 → 135 → 135 →   0 →   0      (great, then vanished)
Anita       90 →  95 → 100 → 110 → 120 →   0      (climbing, finished, gone)
Sameer     110 → 105 → 100 →  60 →  30 →   5      (fine, then dropped)
Karan       10 →   5 →   8 →   3 →   0 →   0      (barely used from day 1)
```

---

# PART 1 — The problem we're solving (easy terms)

**The business pain:** Seekho is a paid subscription app. Every month some paying users
cancel or don't renew = lost revenue. The company wants to keep more of them
("retention").

**The naive approach most companies use:** a model that scores each user
*"73% likely to churn."* The problem: **a number tells you nothing about what to do.**
Discount? Email? Bug fix? You're guessing.

**Our approach:** Don't ask *"will they leave?"* Ask **"*how* do they leave?"** — because
users leave in a handful of distinct *patterns*, each with a different cause and a
different fix.

Look at the cast:
- **Ravi** slowly faded → probably ran out of content he liked.
- **Priya** was thriving, then dropped to zero overnight → a *shock* (failed payment, bug, life event), not boredom.
- **Anita** kept climbing, then left → likely *finished what she came for*, satisfied.
- **Karan** barely used the app even though he paid → *onboarding failed* him.

With only a churn *score*, all four look like "high risk" and get treated the same — and
you'd **be wrong about three of them.** A discount won't help Priya (card failed) or
Anita (happy, just done).

> **The problem we're solving:** automatically discover the distinct "ways users leave,"
> name them, count them, attach a money value, and recommend the right fix for each — so
> retention is *targeted* instead of one-size-fits-all.

---

# PART 2 — Every concept explained (easy terms + example + source paper)

### 1. Time-series, not aggregates — *Twitter paper, RecSys'25, Bricker 2018*
"Aggregate" = one summary number (total watch-time). "Time-series" = the value
*week by week*.
**Example:** Ravi and Anita watched similar *totals*, but Ravi trends **down** and Anita
**up then ends**. The total hides that; only the sequence shows the story.
→ *We cluster on the weekly sequence, never the sum.*

### 2. Shape over magnitude (and "DTW") — *Twitter paper*
Two users can have different *volumes* but the same *shape*.
**Example:** "Mini-Ravi" = `12 → 10 → 8 → 5 → 2 → 1` is Ravi's exact downward shape at a
smaller scale — **same story, same fix.** **DTW (Dynamic Time Warping)** measures
"are these two curves the same shape?" while ignoring scale. (V1 approximates this with
simple shape features like *slope*; full DTW comes in V2.)

### 3. Cluster-first, then predict churn — *ClusChurn (Snapchat, KDD 2018)*
Snapchat found users fall into *types* that each churn at very different rates. Find the
*types first*; churn becomes easy to explain.
**Example:** "Ravi = **Slow Fade**" is actionable; "Ravi = 73%" is not.

### 4. Weekly feature vector + K-Means — *Alzahrani 2025 (MVP template)*
A "feature vector" = a row of numbers describing one user, e.g. Ravi =
`[120, 100, 80, 50, 20, 5, ...likes, opens]`.
**K-Means** = a grouping algorithm: pick K groups, drop K "flags," each user joins the
nearest flag, flags move to their members' center, repeat until stable. Similar rows end
up together. *(Already used in the CF notifications pipeline.)*

### 5. Standardization — *Alzahrani 2025*
Features have different scales (minutes in the hundreds, likes 0–5). K-Means measures
distance, so big numbers dominate unfairly. **Standardizing** rescales every feature to a
common footing so each gets a fair vote.
**Example:** without it, the algorithm basically ignores likes/opens.

### 6. HDBSCAN (smarter alternative) — *trajectory papers*
K-Means *forces* every user into a group. **HDBSCAN** finds natural dense groups and can
say *"this user fits no pattern — mark as noise,"* so oddballs don't distort a clean
archetype. We'll try both and keep the cleaner result.

### 7. Engagement Index (composite score) — *Behavioral Segmentation paper*
Blend many signals into one weekly "health number":
`Index = 0.3×sessions + 0.3×watch + 0.2×completion + 0.2×opens`.
**Example:** Ravi's index ≈ `0.9 → 0.75 → 0.6 → 0.4 → 0.15 → 0.05` — one sliding line that
*is* his decline; easy to cluster and to chart.

### 8. RFM, adapted — *Behavioral Segmentation paper*
Classic lens: **R**ecency, **F**requency, **M**onetary. We swap Monetary for
**learning value** (watch-minutes, completions, streaks).
- R = days since last session · F = sessions/30d · M = real learning done.

### 9. Shape features & "sigmoid 4-parameter" — *ClusChurn (Snapchat)*
Summarize the *curve* into a few meaningful numbers instead of raw weeks. ClusChurn fit
an S-curve and stored 4: average level, burstiness (steady vs spiky), growth/decline
speed, and *when* the turning point happened.
**Example:** Priya's key feature is **"cliff at W5"** — more useful than her raw row.
(V1 uses simple versions: slope, biggest weekly drop, drop week. V2 uses the full 4-param fit.)

### 10. Learned embedding (GRU/LSTM) + multi-task + attention — *Universal Behavioral Profiles, RecSys'25*
- **Embedding** = a *learned* fingerprint: a network reads the full behavior sequence and
  outputs ~128 numbers capturing "who this user is." (The **"churn embedding"** the project is named for.)
- **GRU/LSTM** = model types good at reading *sequences* (they remember earlier weeks).
- **Multi-task** = train one fingerprint to predict several things at once
  (churn, renewal, content taste) → richer than churn-only.
- **Attention** = the model reveals *which weeks mattered most*, answering
  *"why is Ravi Slow Fade? → W4 watch collapsed, W5 notifications ignored."* (explainability.)
This is the most powerful but heaviest → **V3**.

### 11. States → sequences → HMM, and survival curves — *Saqr & Lopez-Pernas 2021*
- Label each week as a **state** (`Active / At-risk / Dormant`), then study the *sequence*
  and the **transition probabilities** ("Active→At-risk = 30%").
- **HMM (Hidden Markov Model)** = a fancier way to cluster state-sequences (V3-ish).
- **Survival curve** = a chart of how fast each archetype loses users over time
  (borrowed from medical research) — shows which pattern bleeds users fastest.

### 12. Leakage guard + external validation — *Alzahrani 2025*
**Never** let the algorithm see the answer (cancellation reason, churn label) while
forming clusters, or it just parrots it back. Hold those facts aside and use them
*afterward* to *check* the clusters are real.

### 13. Opportunity sizing + interpretable labels — *Twitter paper + all papers*
- **Opportunity sizing** = attach money to each group: `users × sub value × recoverable %`.
- **Interpretable labels** = "Slow Fade," not "Cluster 4," so teams can act.

---

# PART 3 — How we use these, step by step (worked example)

The full pipeline applied to the 5 users (tiny numbers so you can follow by eye).

### Step 1 — Define churn & anchor the timeline
Churn = **subscription lapse**. Set **t=0 at the lapse date**, look back 8 weeks (6 here).
Every trajectory ends at the moment they left. *(Time-series.)*

### Step 2 — Build weekly feature vectors
Pull weekly numbers from BigQuery — watch-minutes plus notification open-rate:

```
            W1    W2    W3    W4    W5    W6   | notif open-rate trend
Ravi       120   100    80    50    20     5   | 45 → 40 → 38 → 35 → 30%  (steady)
Priya      130   140   135   135     0     0   | 50 → 48 → 47 → 46%       (fine, then gone)
Anita       90    95   100   110   120     0   | 40 → 42 → 41 → 40%       (fine)
Sameer     110   105   100    60    30     5   | 45 → 20 →  8 →  2 → 0%   (collapsing!)
Karan       10     5     8     3     0     0   | 30 → 10 → 5%             (low throughout)
```
*(Weekly feature vector.)*

### Step 3 — Add composite & shape features
Compute per user: **Engagement Index** (Concept 7), **RFM** (Concept 8), **shape features**
— `slope`, `biggest_weekly_drop`, `drop_week`, `final_week_activity` (Concept 9).

```
            slope      biggest drop    drop week    notif-collapsed-before-watch?
Ravi        steep ↓    small/gradual   W4 (gentle)  no
Priya       flat→cliff huge (135→0)    W5 (sudden)  no
Anita       ↑ then 0   huge (120→0)    W6 (sudden)  no — but completion was HIGH
Sameer      ↓ later    medium          W4           YES (opens died W2–3, watch W4)
Karan       flat-low   small           never high   no — never active
```

### Step 4 — Standardize
Rescale features so minutes don't bully likes/opens. *(Standardization.)*

### Step 5 — Cluster (K-Means / HDBSCAN)
Feed standardized vectors in; the algorithm separates by *shape*:

```
Ravi    → gradual decline            → cluster A
Priya   → high then cliff            → cluster B
Anita   → climb then stop, high comp → cluster C
Sameer  → opens die before watch     → cluster D
Karan   → flat & low from start      → cluster E
```
*(Cluster-first, K-Means, shape-over-magnitude.)* — "Mini-Ravi" would join cluster A
with Ravi: same shape, different scale.

### Step 6 — Profile & validate against *outcomes* (truth check)
Now bring in the facts we hid: **stated cancellation reasons** (`MandateCancelFeedback`),
payment logs, completion. Check each cluster's dominant reason:

```
Cluster A (Ravi)   → "NOT_LIKE_CONTENT"        ✅ → SLOW FADE
Cluster B (Priya)  → payment-failed at W5       ✅ → CLIFF DROP (payment)
Cluster C (Anita)  → high completion/"JUST_TRYING" ✅ → CONTENT EXHAUSTION
Cluster D (Sameer) → opens collapsed first       ✅ → NOTIFICATION FATIGUE
Cluster E (Karan)  → ~no watch post-purchase     ✅ → NEVER ACTIVATED
```
Behavior agreeing with stated reasons ⇒ the archetype is **real**, not a fluke.
*(Leakage guard + external validation.)*

### Step 7 — Name, size, assign interventions
```
SLOW FADE            → fresh content / re-rank
CLIFF DROP           → payment retry + winback
CONTENT EXHAUSTION   → suggest next track (NOT a discount)
NOTIFICATION FATIGUE → cap notification frequency
NEVER ACTIVATED      → fix onboarding / first session
```
*(Interpretable labels.)*

### Step 8 — Apply to *active* users for early warning (later versions)
Watch current subscribers; if someone starts tracing Ravi's curve, flag
**"becoming Slow Fade"** and intervene *before* they cancel. *(ClusChurn early-signal.)*

> **Pipeline in one line:** timeline → features → standardize → cluster → validate with
> real reasons → label + fix → watch live users.

---

# PART 4 — Business insights & impact on retention/growth

Run on Seekho's real churned users (thousands), this produces:

### Insight 1 — A labeled breakdown of *why* people leave
Instead of "we lost 20,000 subscribers":
```
Slow Fade ............ 8,000  (40%)   → content problem
Renewal Shock ........ 4,000  (20%)   → pricing/value problem
Cliff Drop ........... 3,000  (15%)   → payment/tech problem
Notification Fatigue . 2,500  (12%)   → marketing problem
Content Exhaustion ... 1,500   (8%)   → product roadmap opportunity
Never Activated ...... 1,000   (5%)   → onboarding problem
```
Tells *each team* exactly which churn they own.

### Insight 2 — A Revenue-Leakage number per archetype
```
Archetype          Users   × Sub value × Recoverable %  =  Recoverable ₹/mo
Slow Fade          8,000       ₹X            ~8%            ₹___
Renewal Shock      4,000       ₹X           ~15%            ₹___
Cliff Drop         3,000       ₹X           ~30% (retry!)   ₹___
```
Retention becomes a **prioritized list of recoverable money**, biggest-and-cheapest first.

### Insight 3 — The right fix to the right user
Content team → Slow Fade · Payments → Cliff Drop · Growth → Notification Fatigue ·
Product → Content Exhaustion. No wasted discounts, no blanket blasts.

### Insight 4 — Early warning → prevention (the growth flywheel)
Spot a user *becoming* Slow Fade weeks before they cancel and intervene while they're
still here. Preventing churn is far cheaper than winning users back, and every retained
subscriber compounds (keeps paying, refers others).

### Insight 5 — Proof, not guesswork (closing the loop)
Use **Eppo A/B hold-outs**: give a fix to half an archetype, hold out the rest, compare
retention. You learn which interventions truly work — retention becomes a repeatable,
evidence-backed engine.

**Net effect:** less revenue leaks (retention ↑), plugged by the *right* team with the
*right* fix (efficiency ↑), caught early (prevention ↑), proven before scaling (trust ↑).
That's the difference between a churn *number* and a churn *strategy*.

---

### Source papers
1. Saqr & Lopez-Pernas (2021), *Computers & Education*.
2. Alzahrani et al. (2025), *Electronics* — MVP template.
3. Bricker et al. (2018), *JMIR*.
4. Twitter time-series user segmentation.
5. Behavioral Segmentation with Unsupervised Learning.
6. ClusChurn (Snap, KDD 2018).
7. Universal Behavioral Profiles (RecSys Challenge 2025).
