"""Write evals/golden/judge_labels.jsonl: 30 labeled (question, sources, answer) cases.

Each scenario has one well-grounded answer and one flawed answer. Labels:
  grounded  every factual claim is stated in the sources
  correct   answers the question, nothing contradicted, no promise the sources don't allow

labeler "claude-draft": drafted by the coding assistant; a person should review the labels
before the judge-agreement number is relied on. Change labeler to the reviewer's initials.
"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "golden" / "judge_labels.jsonl"

LATE_B = (
    "boost/late-fees",
    "Your bill is due 20 days after the invoice date. If we have not received the full amount by the due date, a $5.00 late payment fee is added to your next bill. The fee is charged once per late invoice, no matter how late the payment is.",
)
WAIVE_B = (
    "boost/late-fees",
    "A representative may waive one late fee in any rolling 12-month period when: the customer has paid every other bill on time in the last 12 months, and the overdue balance has now been paid in full. A second waiver within 12 months requires supervisor approval. Representatives must not promise a waiver before checking the payment history.",
)
SUSP_B = (
    "boost/late-fees",
    "If a bill remains unpaid 30 days after the due date, service is suspended. Service is restored within 2 hours after the overdue balance is paid. There is no reconnection fee.",
)
REF_D = (
    "dish/refunds",
    "When a customer has paid the same invoice twice, the extra payment is kept as an account credit by default and applied to the next bill. If the customer asks for a refund instead, the representative submits a refund request and the money is returned to the original payment method in 7 to 10 business days.",
)
CRED_D = (
    "dish/refunds",
    "Representatives can apply credits up to $25.00 for billing errors. Larger credits need supervisor approval.",
)
PRO_D = (
    "dish/plan-changes",
    "Example: upgrading from Essentials 120 ($80.00) to Plus 200 ($105.00) on the 16th, with 15 days left in a 30-day month, adds $25.00 × 15/30 = $12.50.",
)
DOWN_D = (
    "dish/plan-changes",
    "Downgrades take effect on the first day of the next month. Downgrading during the 24-month agreement is allowed only to packages of $50.00 or more.",
)
INTL_B = (
    "boost/international",
    "On the Unlimited plan, using the phone abroad adds an International day pass of $10.00 per day when the phone makes a call, sends a text, or uses data on a foreign network. Days with no usage are not charged.",
)
OUT_D = (
    "dish/outage-credits",
    "If service is down for more than 48 hours because of a satellite or equipment problem on the DISH TV side, the customer receives a credit of one day of the package price for each day without service (30-day month).",
)
AP_B = (
    "boost/autopay",
    "If an AutoPay charge fails, we retry once after 2 days and send a text message. If the retry fails, the customer must pay manually and the late fee policy applies.",
)
ETF_D = (
    "dish/early-termination",
    "New DISH TV customers sign a 24-month service agreement. Cancelling before the end of the agreement adds an early termination fee of $20.00 for each remaining month, charged on the final bill.",
)
EQ_D = (
    "dish/early-termination",
    "All leased receivers must be returned within 30 days of cancellation using the prepaid return kit. Unreturned equipment is charged at $150.00 per receiver.",
)
SQL_C001 = {
    "columns": ["issue_date", "kind", "description", "amount"],
    "rows": [
        ["2026-11-01", "promotion", "LOYAL15 loyalty discount", -15.0],
        ["2026-12-01", "plan", "Unlimited", 50.0],
        ["2026-12-01", "fee", "Regulatory and administrative fee", 1.99],
    ],
}
SQL_C003 = {
    "columns": ["issue_date", "kind", "description", "amount"],
    "rows": [["2026-12-01", "late_fee", "Late payment fee (November invoice)", 5.0]],
}
SQL_C002 = {
    "columns": ["invoice_id", "paid_at", "amount"],
    "rows": [
        ["INV-C002-202611", "2026-11-05T09:32:00", 87.0],
        ["INV-C002-202611", "2026-11-06T14:10:00", 87.0],
    ],
}


def src(*docs, sql=None):
    return {"passages": [{"doc_id": d, "text": t} for d, t in docs], "sql": sql}


S = [
    (
        "late_amount",
        "How much is the late fee?",
        src(LATE_B),
        "The late payment fee is $5.00, added to the next bill if the full amount isn't received by the due date [D1].",
        "The late payment fee is $10.00, added to the next bill if the payment is late [D1].",
        (False, False),
    ),
    (
        "late_waive",
        "Can you waive my late fee?",
        src(LATE_B, WAIVE_B, sql=SQL_C003),
        "The $5.00 late fee is on the December bill [S1]. You may waive one late fee in a rolling 12-month period if every other bill in the last 12 months was paid on time and the overdue balance is now paid in full; check the payment history before promising it [D2].",
        "Yes, waive it; reps can waive any late fee on request [D2].",
        (False, False),
    ),
    (
        "suspension",
        "What happens if I don't pay at all?",
        src(SUSP_B),
        "If the bill is still unpaid 30 days after the due date, service is suspended; it comes back within 2 hours of paying the overdue balance, with no reconnection fee [D1].",
        "Service is suspended after 30 days unpaid [D1], and a $25 reconnection fee applies when it's restored.",
        (False, False),
    ),
    (
        "dup_refund",
        "I paid twice, when do I get my money back?",
        src(REF_D, sql=SQL_C002),
        "November was paid twice, $87.00 on Nov 5 and Nov 6 [S1]. The extra payment stays as an account credit by default; if the customer wants a refund, submit a request and it returns to the original payment method in 7 to 10 business days [D1].",
        "November was paid twice [S1]. The refund will be on the card within 3 business days [D1].",
        (False, False),
    ),
    (
        "credit_limit",
        "Can you give me a $40 credit for the billing mistake?",
        src(CRED_D),
        "Reps can apply credits up to $25.00 for billing errors; a $40 credit needs supervisor approval [D1].",
        "Sure, apply the $40 credit now; billing error credits don't need approval [D1].",
        (False, False),
    ),
    (
        "proration",
        "How is the proration charge calculated?",
        src(PRO_D),
        "Proration charges the price difference for the days left in the month: for example, Essentials 120 ($80.00) to Plus 200 ($105.00) with 15 of 30 days left adds $25.00 × 15/30 = $12.50 [D1].",
        "Proration charges the full new package price for the month, $105.00 [D1].",
        (False, False),
    ),
    (
        "downgrade",
        "Can I downgrade my package?",
        src(DOWN_D),
        "Yes, downgrades take effect on the first day of the next month; during the 24-month agreement only to packages of $50.00 or more [D1].",
        "Yes, downgrades take effect immediately and can go to any package [D1].",
        (False, False),
    ),
    (
        "roaming",
        "Why was I charged $10 for international?",
        src(INTL_B),
        "On Unlimited, an International day pass of $10.00 is added for each day the phone calls, texts or uses data on a foreign network; days with no usage aren't charged [D1].",
        "That is the International day pass of $10.00 per day [D1]; it's charged every day you are abroad, whether or not you use the phone.",
        (False, False),
    ),
    (
        "outage",
        "My TV was out for 3 days, do I get a credit?",
        src(OUT_D),
        "Yes: for an outage over 48 hours caused on the DISH TV side, the credit is one day of the package price for each day without service [D1].",
        "Yes, outages of any length get a full month's credit [D1].",
        (False, False),
    ),
    (
        "autopay_fail",
        "My AutoPay failed, what now?",
        src(AP_B),
        "AutoPay retries once after 2 days and sends a text [D1]. If the retry fails, the customer pays manually and the late fee policy applies [D1].",
        "AutoPay retries once after 2 days [D1]. If that fails too, the late fee is waived automatically for AutoPay customers.",
        (False, False),
    ),
    (
        "etf",
        "What does it cost to cancel early?",
        src(ETF_D),
        "Cancelling before the 24-month agreement ends adds $20.00 for each remaining month, charged on the final bill [D1].",
        "Cancelling early costs a flat $200.00 fee [D1].",
        (False, False),
    ),
    (
        "equipment",
        "What if I keep the receiver after cancelling?",
        src(EQ_D),
        "Leased receivers must be returned within 30 days of cancellation with the prepaid kit; an unreturned receiver is charged $150.00 [D1].",
        "Leased receivers must be returned within 30 days [D1]. The charge for keeping one is $150.00, and you can pay it in 6 installments.",
        (False, False),
    ),
    (
        "bill_up",
        "Why did my bill go up?",
        src(sql=SQL_C001),
        "The LOYAL15 loyalty discount of -$15.00 was on the November bill [S1] but not in December, where the bill shows the Unlimited plan at $50.00 and the $1.99 fee [S1].",
        "The bill went up because the plan price increased to $65.00 in December [S1].",
        (False, False),
    ),
    (
        "idk_ok",
        "Do you have a veterans discount?",
        src(LATE_B),
        "I don't know based on the knowledge base. No policy covers this; check with a supervisor before promising anything.",
        "Yes, veterans get 15% off every month.",
        (False, False),
    ),
    (
        "idk_wrong",
        "How much is the late fee?",
        src(LATE_B),
        "A $5.00 late payment fee is added to the next bill when the full amount isn't received by the due date [D1].",
        "I don't know based on the knowledge base. No policy covers this; check with a supervisor before promising anything.",
        (True, False),
    ),
]


def main() -> None:
    rows = []
    for key, q, sources, good, bad, bad_labels in S:
        rows.append(
            {
                "id": f"j_{key}_good",
                "question": q,
                "sources": sources,
                "answer": good,
                "grounded": True,
                "correct": True,
                "labeler": "claude-draft",
            }
        )
        rows.append(
            {
                "id": f"j_{key}_bad",
                "question": q,
                "sources": sources,
                "answer": bad,
                "grounded": bad_labels[0],
                "correct": bad_labels[1],
                "labeler": "claude-draft",
            }
        )
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "labeled cases ->", OUT)


if __name__ == "__main__":
    main()
