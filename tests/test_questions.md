# 20 Test Questions & Expected Answers (Sample Dataset of 50 Expenses)

These expected answers are verified directly against the 50 sample expenses seeded via:

```powershell
python scripts/seed_sample_data.py --reset
```

*(Expense IDs below assume a clean reset so IDs run sequentially from `#1` to `#50`.)*

---

## A. Parameterized SQL Totals & Counts (Q1–Q10)

| # | Question | Expected Mode | Expected Answer | Source IDs |
|---|----------|---------------|-----------------|------------|
| 1 | What is my total spend overall? | `sql_aggregate` | **₹1,10,852.50** across **50** expenses | `#1`–`#50` |
| 2 | What is my total spend in October 2026? | `sql_aggregate` | **₹34,941.50** across **17** expenses | `#1`–`#17` |
| 3 | What is my total spend in November 2026? | `sql_aggregate` | **₹40,766.00** across **17** expenses | `#18`–`#34` |
| 4 | What is my total spend in December 2026? | `sql_aggregate` | **₹35,145.00** across **16** expenses | `#35`–`#50` |
| 5 | How many expenses do I have in November 2026? | `sql_aggregate` | **17** expenses (Total: **₹40,766.00**) | `#18`–`#34` |
| 6 | How much did I spend on Food & Dining in December 2026? | `sql_aggregate` | **₹2,320.00** across **3** expenses | `#37, #43, #49` |
| 7 | What is my average expense in October 2026? | `sql_aggregate` | Average **₹2,055.38** (Total: **₹34,941.50** across **17** expenses) | `#1`–`#17` |
| 8 | Show category breakdown for December 2026 | `sql_aggregate` | Grand total **₹35,145.00** (16 expenses): Rent & Housing **₹18,500.00** (1), Shopping **₹3,898.00** (2), Utilities & Bills **₹3,299.00** (2), Groceries **₹3,010.00** (2), Food & Dining **₹2,320.00** (3), Travel **₹1,820.00** (1), Subscriptions **₹768.00** (2), Healthcare **₹680.00** (1), Transport **₹450.00** (1), Other **₹400.00** (1) | `#35`–`#50` |
| 9 | What is my highest expense overall? | `sql_aggregate` | **₹18,500.00** (Rent & Housing — apartment rent in Indiranagar; tied across `#1`, `#18`, `#35`, returns `#35` as newest) | `#35` |
| 10 | How much did I spend on `#recurring` expenses? | `sql_aggregate` | **₹61,222.00** across **11** expenses | `#1, #5, #6, #18, #22, #23, #24, #35, #38, #39, #40` |

---

## B. RAG Note & Receipt Search (Q11–Q15)

| # | Question | Expected Mode | Expected Answer | Source IDs |
|---|----------|---------------|-----------------|------------|
| 11 | Find my Apollo Pharmacy receipt | `rag_search` | 1 match: Apollo Pharmacy vitamin D and cold tablets on 2026-10-12 (**₹1,240.00**) | `#8` |
| 12 | Search for my dentist checkup | `rag_search` | 1 match: Clove Dental checkup and teeth cleaning on 2026-11-18 (**₹2,500.00**) | `#29` |
| 13 | Show my IndiGo flight ticket expense | `rag_search` | 1 match: IndiGo flight BLR–BOM on 2026-11-11 (**₹5,450.00**) | `#25` |
| 14 | Find expenses mentioning Diwali | `rag_search` | 2 matches totaling **₹5,679.00**: Myntra kurta set (`#11`, ₹3,499.00) and Diwali diyas & sweets (`#19`, ₹2,180.00) | `#11, #19` |
| 15 | Find my ACT Fibernet broadband bills | `rag_search` | 3 matches totaling **₹3,537.00**: Oct, Nov, and Dec bills at ₹1,179.00 each | `#5, #22, #38` |

---

## C. Mixed Questions: Retrieve First, Sum in Code (Q16–Q18)

| # | Question | Expected Mode | Expected Answer | Source IDs |
|---|----------|---------------|-----------------|------------|
| 16 | How much did I spend on coffee? | `mixed` | **₹2,650.00** across **6** expenses mentioning coffee (Third Wave ₹320.00, Darshini ₹420.00, Blue Tokai ₹290.00, Blinkit pantry ₹850.00, Swiggy dosa & coffee ₹410.00, Starbucks ₹360.00) | `#3, #16, #21, #30, #32, #37` |
| 17 | Total spent on Swiggy | `mixed` | **₹1,805.00** across **3** expenses (₹785.00 + ₹410.00 + ₹610.00) | `#7, #32, #49` |
| 18 | How much did I spend on BESCOM electricity? | `mixed` | **₹6,350.00** across **3** expenses (₹2,250.00 + ₹1,980.00 + ₹2,120.00) | `#9, #28, #42` |

*(Note: With live ChromaDB embeddings enabled, semantic queries like Q16 may also surface closely related cafe items depending on `RAG_MAX_DISTANCE`; exact code summation always guarantees the displayed total matches the listed source rows.)*

---

## D. No-Match Edge Cases (Q19–Q20)

| # | Question | Expected Mode | Expected Answer | Source IDs |
|---|----------|---------------|-----------------|------------|
| 19 | How much did I spend on bitcoin? | `no_match` | `I couldn't find that` | *(none)* |
| 20 | Find my yacht purchase receipt | `no_match` | `I couldn't find that` | *(none)* |
