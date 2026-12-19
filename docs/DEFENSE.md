# Defense Pack — Titanic Survival

> Study notes so you can defend this project cold in an interview. Not marketing.
> When you've read and can explain all of this, the project is ready to ship.

## 1. The one-paragraph story

Binary classification on the 891 labeled passengers in Kaggle's Titanic training
file: did the passenger survive. The dataset is tiny and everyone has seen it, so
the point is the workflow (EDA, baselines, leak-safe CV) more than the score. I did EDA first, set two
reference points (predict "died" for everyone: 0.616 accuracy; "women survive,
men don't": 0.787), then fit a logistic regression baseline (0.791 acc / 0.851
AUC). The EDA showed passengers on the same ticket tend to share an outcome, so
all scores use 5-fold CV grouped by ticket, repeated over 5 seeds. Adding a title
extracted from the name was the one clear gain (+0.029 accuracy), more than half
of it from boys ("Master"). Family band, per-person fare and a cabin flag added a
little more, within noise. Final: logistic regression at 0.829 accuracy / 0.872
AUC. A gradient-boosted model on the same columns scored slightly lower (0.823 /
0.863). Tests pin the baseline and final scores, and a clean clone regenerates `reports/`
byte-for-byte.

## 2. Key decisions and why

**Metrics: accuracy and ROC AUC, both.** Accuracy is what Kaggle scores and is
easy to read against the 0.616 majority rate. Classes are 38/62, not badly
imbalanced, so accuracy isn't misleading here. AUC is there because accuracy hid
something: the baseline beats the sex rule by only 0.004 accuracy, but ranks
passengers much better (0.851 vs 0.767), since the rule gives every woman the same
score. Without AUC the baseline looks like it learned nothing beyond sex.

**Validation: `StratifiedGroupKFold` by ticket, 5 folds x 5 seeds.** 344 passengers
share a ticket, and within multi-passenger tickets 63% of groups all lived or all
died, against about 53% by chance. If a ticket group sits on both sides of a split,
a model that can recognise the group gets credit for memorising it. Grouping keeps
each ticket inside one fold. I also ran plain stratified CV on the same models to
measure the difference. For logistic regression it was small (+0.003), for boosted
trees bigger (+0.008 acc, +0.012 AUC). That was enough to flip the model ranking:
under plain CV boosted trees score 0.831 / 0.875 against 0.828 / 0.872 for the final
LR, so plain CV would have picked boosting. Both gaps are inside fold noise, but the
direction of the flip is what you'd expect if trees pick up ticket groups.

The raw 63% concordance doesn't by itself prove leakage, since people on a ticket
also share class, fare and often sex mix, which the features already carry. What
matters is the group effect left over after the features, and the plain-vs-grouped
gap measures that directly. Five repeats because one 5-fold run moves by
about a point between seeds, which is bigger than the differences I was measuring.

**Everything fitted lives in the Pipeline.** Imputers, scaler and one-hot encoder
are inside one sklearn `Pipeline`, so each fold fits them on its training rows only.
On 891 rows a median imputed from all of them barely leaks anything, but putting it
in the Pipeline costs nothing, and on real data with more missing values the leak
would be bigger.

**Two dumb baselines before any model.** Majority class and the sex rule show what
"learned something" means here. The sex rule is the real bar: 0.787 for free.

**Model: logistic regression kept over gradient boosting.** On the same columns,
`HistGradientBoostingClassifier` (max_depth 3, lr 0.05, 200 iterations, min leaf
20, set up front and not tuned) was -0.006 accuracy and -0.008 AUC, worse on 14 of
25 folds, and had the biggest plain-vs-grouped gap. With ~700 training rows per
fold and a handful of strong, mostly categorical features, there isn't much
nonlinearity left for trees to find once the features are built. Really it's a
tie (paired std of the accuracy difference is 0.021), and on a tie I take the
simpler model. I'm not claiming LR beats trees in general, only that config.
I haven't reported the coefficients, and they wouldn't read cleanly anyway:
Title and Sex one-hots are close to collinear (Mr/Master imply male, Miss/Mrs
female), and L2 at C=1 spreads weight across them.

**Features, and why each one:**
- *Title* (Mr/Mrs/Miss/Master/Rare from the Name). The big one. Accuracy on the 40
  "Master" passengers went from 0.53 to 0.95 (out-of-fold, seed 0). Without it the model treats boys as
  men: Age enters linearly, so being 5 instead of 30 doesn't outweigh being male,
  and 4 of the 40 boys have no age at all. Rare titles (Dr, Rev, Col... 1-7 people
  each) are pooled so one-hot columns aren't estimated from two people.
- *Family band* (alone / 2-4 / 5+). Survival goes up then down with family size
  (30% alone, 55-72% for 2-4, 0-33% for 5+). A linear model can't fit that from the
  raw SibSp + Parch count, so I banded it.
- *Per-person fare* (Fare / passengers on the ticket). The EDA showed `Fare` is the
  price of the whole ticket repeated on each row. Then log1p and scale.
- *Cabin recorded flag*. Cabin is missing for 77% of rows, so I don't parse deck,
  just whether a cabin exists. Mostly a proxy for 1st class; small effect.
- *Age missing indicator*. Passengers with no recorded age survived less (29% vs
  41%). Median imputation alone would erase that, so the imputer adds a flag.
- *Pclass one-hot*, not numeric, so the model doesn't assume 1st->2nd equals
  2nd->3rd.

**Keeping weak features on purpose.** Family band/fare (+0.005, 14 better / 7
worse folds) and cabin flag (+0.004) are within noise. I kept them because they
fix specific problems the EDA found, not because the score proved they help. The
README says the evidence for them is weak.

**`TicketSize` counted over the full table.** This is the one place I changed a
plan from the EDA report, which said I'd compute it on the training fold only.
Under grouped CV a validation passenger's ticket never appears in training, so a
fold-only count would be 1 for every validation row, which is useless and doesn't
match deployment either. The passenger list (who boarded on which ticket) is known
before anyone knows who survived, and the count uses no labels. So counting over
the full list matches what you'd have at prediction time. It's documented in the
`features.py` docstring.

**Analysis lives in scripts that write reports, not notebooks.** `python -m
titanic.eda / baseline / iterate` regenerate `reports/`. That makes the numbers
testable: `tests/test_reproduce.py` checks that the README scores still come out of
the code to within 0.002, and CI runs it on every push.

## 3. Known weaknesses (say these before they ask)

- **No held-out set.** All numbers are CV on the same 891 rows I used for EDA and
  for picking features. That's selection on the validation folds, so 0.829 is
  likely a bit optimistic. I didn't submit to Kaggle.
- **Most differences are inside the noise.** Fold std of accuracy is ~0.02; one
  passenger is ~0.5 points of a fold. Only the title gain clearly clears it.
- **Fold counts overstate the evidence.** "22 of 25 folds better" comes from
  reshuffling the same rows 5 times, so they're not 25 independent tests. I use
  them as a rough guide only, no p-values.
- **No tuning.** LR at default C=1.0 and a 0.5 threshold; boosting at one fixed
  config. No calibration check.
- **`TicketSize` undercounts.** It only sees the training file; some Kaggle test
  passengers share those tickets. Fare covers the whole ticket, so for those
  tickets per-person fare comes out too high.
- **Additive model, no interactions.** 3rd-class women survived at 50% against
  92-97% for 1st and 2nd class. A plain LR can't represent Sex x Pclass, and I
  didn't try it. I also haven't done error analysis on the final model.
- **"Rare" title is a mixed bag.** It pools Lady and Countess with Rev, Col and
  Major. Sex does the work for that group; its accuracy didn't change with the
  title (0.739 both ways).
- **Group structure only gets in indirectly.** Families lived or died together, and
  the model sees that only through title, family band and fare.
- **No real-world use.** 891 people, one sinking. It's an exercise.

## 4. Likely interview questions + honest answers

1. **Q: Why group by ticket and not by surname or family?**
   **A:** Ticket is a clean ID that's already in the data, and it covers groups that
   surname misses (servants, friends travelling together) without the noise of
   common surnames like Andersson that span unrelated families. Surname grouping
   would catch some relatives on separate tickets, so it's a possible extra check,
   but I didn't run it.

2. **Q: The leak gap was only 0.003. Was grouping worth it?**
   **A:** For LR alone the number barely moved. But the gap grew to +0.008 acc /
   +0.012 AUC for boosted trees, and that changed the decision: under plain CV
   boosting scores 0.831 / 0.875 and beats the final LR (0.828 / 0.872); under
   grouped CV it loses. Both differences are inside noise, so I wouldn't call
   either model the winner from plain CV, but it would have pointed me at the
   wrong one, and grouping cost nothing.

3. **Q: Your final model is +0.004 accuracy over the sex rule at baseline and
   +0.042 at the end. What did the model actually learn?**
   **A:** At baseline, mostly sex plus a better ranking within sex (AUC 0.85 vs
   0.77); the two agreed on 92% of predictions. The final model's real extra is
   boys: the Master title lets it predict young males survive, which the sex rule
   and the baseline both got wrong. That's more than half of the title gain; the
   rest is spread over Miss and Mr.

4. **Q: Why not tune the boosted trees? Maybe they'd win.**
   **A:** They might; on these numbers it's already a tie (-0.006 accuracy, paired
   std 0.021), and I chose the simpler model. I picked one small config up front so that the comparison
   wasn't me searching until something won on the same folds I report. A fair
   comparison would tune both with nested CV. With 891 rows I'd expect the
   difference to stay inside fold noise either way.

5. **Q: Isn't computing TicketSize on the full table leakage?**
   **A:** It uses no labels, only the passenger manifest, which you'd have at
   prediction time. A fold-only count would actually be wrong under grouped CV,
   since validation tickets never appear in training, so every validation
   passenger would get 1. The real downside is it depends on which rows are in the
   frame, so it has to be computed once on the full table, and it undercounts
   relative to the full manifest.

6. **Q: You kept features that didn't significantly help. Why?**
   **A:** Their effect was within noise, so the score couldn't say keep or drop. I
   kept them for reasons outside the score: per-person fare fixes a column that's
   wrong as recorded, and the band fits a non-monotone shape a linear model can't
   get otherwise. I'd drop them if they cost anything, but they didn't, and the
   README states the evidence is weak.

7. **Q: How do you know 0.829 isn't overfit to your CV?**
   **A:** I don't fully. I chose features after seeing these folds, so there's some
   selection bias. It's limited: about four keep/drop decisions, and apart from
   title each was worth 0.005 or less, so the optimism is probably well under a
   point. Paired comparisons don't help here; they cut variance, not this bias.
   The rigorous fix is nested CV: rerun the whole selection inside an outer grouped
   CV. A Kaggle submission would be another check but a noisy one (418 rows, about
   half on the public board). Neither was done.

8. **Q: Why accuracy and AUC and not F1 or log loss?**
   **A:** Accuracy matches the Kaggle metric and the classes are 38/62, so it's not
   distorted much. AUC shows ranking quality independent of the 0.5 cutoff, which
   is where the baseline beat the sex rule. Log loss would be the next one to add,
   alongside a calibration check, if the probabilities themselves mattered.

9. **Q: How would you handle a passenger with a title you've never seen?**
   **A:** `title()` maps anything not Mr/Mrs/Miss/Master (after Mlle/Ms/Mme
   aliases), including a name the regex can't parse, to "Rare", so the encoder
   never sees a new title. Rare itself mixes noblewomen and male officers/clergy,
   so in practice the Sex column decides those passengers. It's a known
   approximation; with 23 people there isn't enough to split it further.

10. **Q: Walk me through how you'd know someone else can reproduce this.**
    **A:** Pinned versions in `requirements-lock.txt`, fixed seeds, data from a
    public mirror downloaded by the code. I cloned into an empty directory, made a
    new venv, reran the three scripts and the reports came out byte-identical.
    Tests pin the baseline and final scores within 0.002 (the boosted model is
    only checked for determinism), and CI runs them on Ubuntu each push.

11. **Q: Did you try interactions? Who does the final model still get wrong?**
    **A:** No. The obvious one is Sex x Pclass: 3rd-class women survived at 50%,
    1st/2nd at 92-97%, and an additive LR can't fit that. I haven't done error
    analysis on the final model's out-of-fold predictions either. Both are the
    first things I'd do next.

12. **Q: Ticket group size is non-monotone in survival. Why not use it directly?**
    **A:** I only used it as the divisor for per-person fare. FamilySize (from
    SibSp/Parch) carries most of the same signal and I banded that instead. The
    two disagree for non-family groups, so TicketSize as its own banded feature is
    worth a test I didn't run.

## 5. If I had more time

- Nested grouped CV around the whole feature-selection procedure, to get a number
  not touched by my choices. A Kaggle submission as a second, noisier check.
- Error analysis of the final model's out-of-fold mistakes, and a Sex x Pclass
  interaction.
- Tune LR's C and the boosted model with nested grouped CV, so model choice and
  hyperparameters are judged fairly.
- Check calibration and log loss, and pick the threshold on purpose instead of 0.5.
- Try a feature that uses group membership without leaking outcomes, e.g. whether
  the group contains women or children, computed from the manifest.
- Compare grouping by ticket with grouping by surname + fare to see if the leak
  estimate changes.

---
*Companion article:* (none yet)
