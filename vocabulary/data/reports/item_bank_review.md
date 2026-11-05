# Vocabulary Item Bank Review — 2026-10-05

Scope: the 30 items served in pilot attempt 1 (form seed 681611414), which
includes all 7 suspected weak items (A1-10, B2-07, B1-09, B2-08, A2-11,
A1-09, A1-12). Item IDs and CEFR levels unchanged. Scoring/Rasch/model code
untouched. The bank holds 72 items (12/band); each quiz draws 30 (5/band) —
the remaining 42 items were not in scope.

**Outcome: 13 KEEP · 6 REVISE · 11 REPLACE** (applied to
`data/processed/item_bank.json`; model metadata recomputed for the 14 items
whose question/context changed; bank model agreement 0.6389 → 0.6528).

## KEEP (13)

| item_id | answer | reason |
|---|---|---|
| B2-12 | reasonably | "reasonably priced" collocation; contrast cue excludes others |
| C2-12 | ostensibly | only fit; note: adult content, "right" dialect intensifier |
| C2-10 | reverberate | sound-through-woods context; distractors ungrammatical |
| A2-03 | dizzy | "too dizzy to walk straight" — unambiguous |
| B1-03 | confusing | parallel with "overcomplicated"; distractors unfit |
| C2-02 | hypothesize | "Scientists hypothesize that…" — one fit |
| C1-04 | cleanly | manner adverb fits the "trick" question |
| C1-02 | profess | "profess one's love" fixed collocation |
| B2-11 | remaining | "filling the remaining space" — others fail |
| A2-01 | astronaut | escape-pod context; only "dude" weakly plausible |
| A2-02 | apologise | only verb fitting "unless you ___ sincerely" |
| C2-07 | calorific | "even though" forces the negative attribute |
| C1-06 | terrain | surface-features list forces "terrain" |

## REVISE (6) — answer/ID kept; question and/or distractors fixed

| item_id | problem | change | answer |
|---|---|---|---|
| A1-01 | "playground" is a genuine 2nd answer ("went to the playground and played games") | distractor playground→airport | beach |
| C2-11 | "strange eating habits…depleted" weakly defensible | distractor strange→delicious | haphazard |
| B1-02 | all 3 distractors were verbs (POS giveaway); any noun fits "was unsatisfactory" | Q→"The new medicine did not have the desired _______."; options→budget, patience, procedure, result | result |
| B1-04 | no vehicle anchor; "go farthest" defensible | Q→"Did you see her go _______ the ship?" | aboard |
| B2-10 | tested the A1/A2 noun sense of *object* in a B2 slot | Q→"Several members chose to _______ to the new policy during the meeting." (verb *object to*) | object |
| C1-03 | "doubtful truths" is a weak 2nd reading | distractor doubtful→ruthless (C1) | intuitive |

## REPLACE (11) — new sentences, one defensible answer, gold-label verified

| item_id | old item (reason) | new question (options; correct_index) | answer | CEFR justification |
|---|---|---|---|---|
| A1-09 | *were* — pure grammar (be-forms) | We arrived at the _______ two hours before the flight. (factory, **airport**, farm, library; idx 1) | airport | airport/factory/farm/library all A1 nouns; "flight" forces airport |
| A1-10 | *should* — modal grammar; should/might/could defensible | I never skip _______ because it gives me energy for the morning. (lunch, dinner, **breakfast**, supper; idx 2) | breakfast | breakfast/lunch/dinner A1, supper A2 (±1); "morning" excludes others |
| A1-11 | *doing* — inflection discrimination, not vocab | A lion is a large wild _______ that lives in Africa. (**animal**, vegetable, machine, colour; idx 0) | animal | all A1 nouns; category knowledge |
| A1-12 | *thirty* — nineteen/eighty equally fit "almost ___ years" | A day has twenty-four _______. (minutes, days, weeks, **hours**; idx 3) | hours | all A1 time nouns; fact forces one answer (inflected form documented in meta) |
| A2-09 | *been* — perfect-progressives grammar | If you work hard enough, you can _______ any goal you set. (prevent, delay, **achieve**, rent; idx 2) | achieve | achieve A2, prevent A2, delay A2/B1, rent A2 (±1); "work hard + goal" forces achieve |
| A2-11 | *hey* — interjection, not vocab | We like to _______ through the old town without any particular plan. (arrive, **wander**, rent, deliver; idx 1) | wander | wander A2, arrive A1, rent A2, deliver B1 (±1); "without a plan" forces aimless motion |
| B1-07 | *little* — A1 word/sense in a B1 slot | Sales have fallen, so the store had to _______ its prices by ten percent. (**reduce**, raise, increase, announce; idx 0) | reduce | reduce/announce B1, raise/increase A2 (±1); "sales fallen" makes raise/increase contradictory |
| B1-09 | *gee* — interjection + incoherent sentence | The university will _______ the winner of the scholarship on Friday. (abandon, **announce**, purchase, postpone; idx 1) | announce | announce B1, purchase/postpone B2 (±1); only announcement fits "winner…Friday" |
| B2-07 | *now* — conjunction (grammar); "provided that" also fits | He was _______ to answer any questions about the scandal. (willing, eager, keen, **reluctant**; idx 3) | reluctant | reluctant/willing/keen B2, eager B1; scandal context forces unwillingness |
| B2-08 | *damn* — idiom/interjection | The school will _______ a new uniform policy from September. (postpone, **implement**, purchase, withdraw; idx 1) | implement | all B2 verbs; "new + from September" = introduction (others contradict) |
| C1-05 | *whilst* — conjunction (grammar); when/whereas nearby | In his essay, he failed to _______ a single academic source. (comply, circulate, **cite**, provoke; idx 2) | cite | all C1 verbs; essay context + direct object forces *cite*; *comply* ungrammatical here |

## Notes

- Corpus field set to `manual` for the 14 items with edited sentences;
  distractor-only edits (A1-01, C2-11, C1-03) keep original corpus/metadata.
- `model_pred_band` / `model_agrees` recomputed with the build recipe
  (text_a `lemma (pos)`, text_pair quoted-target context, argmax) for all
  14 question/context-changed items. Disagreements kept as-is (agreement is
  metadata only): A1-09→B1, A1-11→A2, B1-04→C1, B1-07→A2.
- C2-11 distractor `delicious` (A1) on a C2 item mirrors the original
  pattern (`strange`, also A1).
- Pre-existing, untouched: A1-08 and B1-05 contexts capitalize the
  sentence-initial answer (case-only; consistent with build convention).
- Distractor positions were randomized within options (answer index varies
  per item); option sets match the approved proposal exactly.
