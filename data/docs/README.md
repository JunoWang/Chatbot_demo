# Synthetic knowledge base

**Fictional policy for a demo.** Every document here was written for the customer service
agent demo. Prices, fees, timelines and procedures are invented and do not describe the
real policies of any company.

Each document has front matter: `brand` (boost | dish), `doc_type` (policy | faq |
procedure | plan), `title`, `effective_from`, `effective_to` (blank = open-ended).

Planted cases for evaluation:
- **Expired policy:** `boost/promo-summer-2025.md` and `dish/promo-free-premium-2025.md`
  ended in 2025 and must never be retrieved.
- **Brand-specific policy:** late fees, refunds and early termination differ between
  brands (Boost late fee $5.00, DISH late fee $10.00).
- **Not covered:** nothing here covers military or veteran discounts, so that question
  should get "I don't know".
