# Phase 4 retry: label check and one DAgger round (Kev 0.8B)

Date: 2026-11-30. Follows the Run 2 Gate 4 report (`reports/run2/phase-4.md`), whose options 1 and 3 Brad approved: check the labels on the laptop, then run one DAgger round at 0.8B.
**Gate 4: still FAIL, but DAgger works.** One round roughly doubled survival and quadrupled evasion. The model is still far from the oracle.

## Step 1: the label check (laptop, $0)

Run 2's report guessed that the oracle reacts to things the model can't see. **The data says mostly not.**

| On the oracle's own training data (125k states) | Result |
|---|---|
| States where the oracle does something other than fire-right | 48.5% (calm 38%, bolt 60%, near 55%, threat 95%) |
| When it moves, how much better its choice is than fire-right (median value) | calm 2.8 · bolt 4.3 · threat 47. Under 7% are near-ties (< 0.5). |
| Calm states where the oracle moves and fire-right is fatal in every simulated future | 91% have fire-right below 0, and 6,427 have it below −20 (certain death) |
| Of those certain-death calm states: a visible hazard (enemy ship, meteor, turret; clouds excluded) within 4 / 6 / 8 units | 52% / 78% / **93%** |

- **Labels are mostly learnable from the screen.** The oracle's "calm" moves are mostly dodges of visible enemy ships, meteors and turrets, which kill on contact. "Calm" only means no bolt.
- **The problem is learning, not hidden information.** The model must extrapolate collisions with every moving object, not just bolts.
- **No relabelling was needed.** The one target change kept is `--tie_spread`: when several moves are exactly tied as best, the hard part of the target is shared among them instead of following the oracle's arbitrary move order. Fire-right and stay keep the oracle's tie-break.

## Step 2: one DAgger round

1. **Play (laptop, $0):** the Run 1 0.8B model played training levels 100–474 (16,739 decisions). Its Gate 4 games on levels 0–99 added 4,301 more.
2. **Label (laptop CPU, ≈ 3 min):** `oracle/label_states.py` replays each game from its level seed with the model's actions. It checks every replayed state against the logged state text, then runs the oracle's search there.
   - **Replay check:** 21,040 states, 0 mismatches.
   - **What the oracle found:** the oracle agreed with the model on 61% of states. On levels 0–99 the model took a **fatal action while an escape existed on 14.4 of every 100 decisions** (6.2 per level).
3. **Data (`train/build_bc.py --dagger … --critical_dup 2 --tie_spread`):** 63,586 records in total.
   - The original 40,000 oracle records.
   - 23,586 DAgger rows: 225 hopeless states dropped (every action fatal), and the 2,771 critical states included twice.
   - DAgger categories: calm 17,536, bolt 1,846, threat 1,196, near 237.
   - Dev levels 475–499 were kept out.
4. **Training (A40):** warm start from Run 1's adapter (`--init_from runs/run1/bc-kev0.8b`), 1 epoch, lr 5e-5, batch 8, 7,949 steps.
   - **Result:** 2.31 h at 0.128 s/record, rc 0. Loss went from 2.12 to about 1.85.
5. **Merge:** `checkpoints/dagger1/kev0.8b-starpilot-dagger1`, weights_sha256 `b24fe090819951f8…`.
   - **Parity vs the adapter (256 states):** max |Δp| 0.010, argmax agreement 0.996 (one state of 256 flips between near-tied actions).
6. **Evaluation:** the same protocol as Gate 4 — 100 held-out levels, 100 training levels, k = 2, greedy.

## Results

| | Oracle | Run 1 BC (0.8B) | **DAgger 1 (0.8B)** | Run 2 BC (9B) |
|---|---|---|---|---|
| Held-out mean score | 16.77 | 1.12 ± 0.19 | **1.79 ± 0.26** | 1.02 |
| Training-level score | | 0.71 | **1.32** | 0.67 |
| Steps survived (held-out) | 501 | 90 | **168** | 82 |
| Evasion when threatened (gate ≥ 0.6) | 0.87 | 0.089 | **0.357** | 0.055 |
| Evasion when merely near (gate ≤ 0.4) | | 0.128 | **0.197** ✅ | 0.36 |
| Bolt deaths per 1,000 steps | 0.0 | 8.5 | **4.2** | 10.2 |
| Fire-right share of actions | 53% | 93% | **74%** | 96% |
| Fatal choice with an escape available, per 100 decisions (training levels, oracle-checked) | 0 | 14.4 | **8.9** | |
| …in threat states | | 60% | **46%** | |
| …in calm states | | 10.2% | **6.3%** | |

**Gate 4 vs the criteria:**
- **Score:** 1.79 vs ≥ 11.7. ❌
- **Evasion when threatened:** 0.357 vs ≥ 0.6. ❌
- **Evasion when near:** 0.197 vs ≤ 0.4. ✅
- **The split now exists:** the model dodges threatening bolts almost twice as often as bolts that are merely close (0.36 vs 0.20). Before DAgger both were near zero.

**Dev diagnostic (`runs/dagger1/devacc.txt`), 600 oracle-distribution dev states:**
- **Results:** argmax = oracle 0.567 (Run 1: 0.62), threat 0.36 (Run 1: 0.55), cross-entropy 1.93 (Run 1: 1.91).
- **Caveat:** these accuracies aren't directly comparable. `--tie_spread` deliberately makes the choice among exactly tied moves arbitrary, so an exact-label match undercounts.
- **Still, it is a warning sign:** on the oracle's own threat states the model got a little worse, while on its own states it got better.

## What this says

- **DAgger moves the right number.** Fatal choices on the model's own states fell 38% in one round (14.4 → 8.9 per 100), and survival nearly doubled.
- **The distance left is large.** Surviving an oracle-length level (≈ 250 decisions at k = 2) needs fewer than about 0.4 fatal choices per 100 decisions, about 20× better than now. Each DAgger round so far gives about 1.6×.
- **Threat states are the weak spot:** the model still makes a fatal choice in 46% of them. They are also the scarcest data (1,196 DAgger threat rows against 17,536 calm).

## Cost

| | GPU h | $ |
|---|---|---|
| Label check, DAgger play and labelling (laptop) | 0 | 0 |
| Pod `zuqwx5ytz2pum7` (setup 0.3 h, training 2.3 h, merge and evaluation 0.2 h) | 2.85 (uptime) | **1.12 billed so far**; ≈ 1.68 expected (2.85 h × $0.59) |
| Forecast given to Brad | ≈ 2.8 | ≈ 1.65 |

- **Project to date:** ≈ $13.40 including billing lag. Balance $127.28.
- **Pods:**
  - `zuqwx5ytz2pum7` (starchaser-dagger1, 60 GB): **stopped**. Everything on it is also on the laptop, so it can be terminated.
  - `7gdk0di5otit53` (starchaser-run2-bc, 100 GB): **stopped**, holds the 9B merged checkpoint. Its host had no free GPU today.

## Options for Brad

1. **More DAgger rounds at 0.8B (≈ $1.70 and about 3.5 h per round, mostly laptop).** Each round plays the newest model, labels its states and retrains. Weight threat states more heavily: give critical threat states extra copies, and play extra episodes so more threats appear. Stop when the gains flatten.
2. **Make the threat geometry easier to learn, within CLAUDE.md rule 5 (raw fields only).** For example, list each object's position relative to the ship as well as its absolute position. That is a change of coordinates, not a derived feature like time-to-impact, but it needs your ruling. It would cost one data rebuild and retrain (≈ $1.70).
3. **Rethink Gate 4's bar for the talk.** The interpretability phases need a model with a real fear/threat split, which now exists (0.36 vs 0.20) and would get sharper with option 1. Matching 70% of an oracle that searches the simulator may not be necessary for that.

**My recommendation:** two more DAgger rounds with threat states weighted more (option 1, ≈ $3.50), then decide on option 2 or 3 from where evasion lands.
