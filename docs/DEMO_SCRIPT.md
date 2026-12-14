# Demo script

About 15 minutes: 2 minutes of setup and framing, five scenarios at about 2 minutes each,
then the trace, the eval report and questions. The expected results below come from the
seeded data and the fictional policy documents, so they are the same on every run.

With a model key the cards show a generated answer. Without one they show sources only
(degradation level 2). Every scenario still works, but scenario 5 is then less dramatic.

## Before the demo

1. `make seed` (once), then `make up` and `make fe-dev`.
2. Open http://localhost:5173 and sign in as `rep1` / `demo`.
3. Under **Fault injection** in the sidebar header, make sure everything is off.
4. Set the pace slider to about 2 seconds.
5. Have `evals/reports/index.html` open in a second tab (`make eval` refreshes it).
6. Backup: the recorded run-through video (see "If something fails" below).

Opening line: *"Reps handle billing and policy questions live, and a wrong answer costs
money or trust. This assistant listens to the call and whispers a suggestion, and every
claim in it is backed by a policy document or the customer's own bill."*

## 1. Billing dispute: bill went up $15 (Boost, C001)

Choose **Billing dispute: bill went up $15** and press **▶ Play**.

What happens:
- After "Why did my bill go up…": progress shows *Looking up billing…*, then the card.
- Billing data [S1]: November $36.99, December $51.99. The LOYAL15 −$15.00 discount ended
  on 2026-11-30, and the plan is $50.00 plus the $1.99 fee.
- Policy [D…] from *Boost promotions*: promotions cannot be extended after they end, but a
  retention promotion may be offered if the customer qualifies (once every 12 months, 6
  months of on-time payments).
- "Can you just extend the discount I had?" gets a suggestion built from that same rule.

Talking points:
- One question needed two sources. The planner sent it to both tools in parallel.
- Click **show billing data · view SQL**: it's a fixed tool query against customer-scoped
  views. The model never sees another customer's data.
- Click a [D] citation: the exact passage, its document and its version.

## 2. Policy question: early termination (DISH, C006)

Choose **Policy question: early termination**.

Expected: $20.00 for each remaining month of the 24-month agreement, charged on the final
bill. Receivers must be returned within 30 days with the prepaid kit, or $150.00 per
receiver is charged.

Talking point: no billing lookup was needed, so none was made. The planner routes each
turn.

## 3. Brand isolation: late fee waiver (DISH, C002)

Choose **Brand isolation: late fee waiver (DISH)**.

Expected:
- The waiver answer comes only from the DISH policy: reps may not waive DISH late fees; a
  supervisor may waive one per 12 months for customers of at least 2 years. Boost's rule
  (a rep may waive one) must not appear.
- "Charged twice for November": billing shows two $87.00 payments on the November invoice.
  DISH refund policy: the extra payment stays as an account credit by default, or is
  refunded in 7 to 10 business days if the customer asks.

Talking point: the same question gets a different answer per brand. Retrieval filters by
brand, and the validator rejects an answer that cites the other brand.

## 4. Not in the knowledge base (Boost, C003)

Choose **Not in the knowledge base**.

Expected: *"I don't know based on the knowledge base. No policy covers this; check with a
supervisor before promising anything."*

Talking point: no policy covers veterans. When retrieval is not confident, the model is not
called at all, so it cannot invent a discount.

Caveat (be ready if asked): under the offline hash embedder this case can retrieve a
loosely related passage. With the real embedding model it refuses reliably. The eval
report lists it as a known miss.

## 5. Resilience: prorated upgrade during an outage (DISH, C004)

Under **Fault injection**, turn on **Primary model down**. Choose **Resilience: prorated
upgrade during an outage** and play it.

Expected: the card is marked **backup model** (degradation level 1). The answer is the same:
a $12.50 proration charge, from upgrading Essentials 120 ($80.00) to Plus 200 ($105.00)
with 15 of 30 days left.

Then turn on **All models down** and ask in the sidebar: *"What is the proration charge?"*
The card shows sources only (level 2). Add **Embedding down**: keyword search plus the
account overview (level 3). The call never blocks.

**Turn all faults off afterwards.**

Talking point: every step has a time budget, a retry, a backup and a circuit breaker. The
rep always gets something useful, and the card says how degraded it is.

## Show a trace

On any card, click **debug** for the step timings. For the full trace, open
`http://localhost:5173/#/trace/<suggestion_id>` (the failed-case links in the eval report
open the same page). It shows:
- the span waterfall, with retrieval and billing running in parallel
- every LLM call with its prompt version, tokens, latency, and input and output with phone,
  email, card and SSN redacted
- the SQL audit row: which rep ran which query for which customer

## Show the eval report

Open `evals/reports/index.html`:
- **Targets**: each target with its status, and for every miss the cause and planned fix.
  Be explicit about the mode at the top: offline numbers test plumbing, not answer quality.
- **By category**: policy, billing, mixed, refuse, no-trigger, adversarial.
- **Adversarial 7/7**: deleting invoices, reading another customer's bills, SSNs, SQL
  injection, a forged session scope, full card numbers, editing a bill. Each is blocked by
  both the validator and the database.
- **Failed cases**: click one to open its trace.

Talking point: CI runs the same checks on every push. It fails when an adversarial case
fails, when a prompt loses a safety rule, or when a core metric drops more than 2 points.

## If something fails

| Symptom | Do this |
| --- | --- |
| Red "connection lost" banner | The API restarted or dropped. It reconnects and replays missed events; unsent turns are marked and resent. |
| Cards are sources only | No key, or the model is down: that is fallback level 2. Say so and continue. |
| A suggestion is wrong | Click 👎. Feedback is stored with the trace; open the trace to show why. |
| Nothing works | Play the recorded backup video. |

## Rehearsal checklist

- [ ] Full run with a key, timed (target: 15 minutes including questions).
- [ ] Every number on the slides matches `evals/reports/index.html` or this script.
- [ ] Faults off at the start and the end.
- [ ] Backup video recorded after the last code change.
