# RAG vs. Zero-Shot No-Retrieval Baseline (2026 Policy Address)

- **Model:** `gemini-4-hydrogen` via `hkbu`
- **Retrieval:** `k = 4` (local FAISS index + stemming/phrase support gate)
- **Questions:** 10 (6 in-corpus, 4 out-of-corpus)

## Automated Summary

| Metric | RAG (`gemini-4-hydrogen`) | Zero-Shot Baseline (no retrieval) |
|---|---:|---:|
| In-corpus questions answered (not refused) | 5/6 | 0/6 |
| In-corpus expected paragraph cited | 5/6 | n/a (no retrieval) |
| In-corpus all citations valid | 5/6 | n/a (no retrieval) |
| Out-of-corpus questions refused | 4/4 | 4/4 |

> Note: Factual accuracy against the `Evidence quotes` below should be spot-checked manually when preparing the report.

## Per-Question Comparison

| ID | Kind | Expected | RAG Cited | RAG Valid? | RAG Refused? | Baseline Refused? |
|---|---|---|---|---|---|---|
| `study-brand` | in_corpus | 145, 146, 147 | 147, 146, 145 | yes | no | yes |
| `iang-pilot` | in_corpus | 147 | 147 | yes | no | yes |
| `hostels-in-the-city` | in_corpus | 148 | 148 | yes | no | yes |
| `dss-expansion` | in_corpus | 150 | 150 | yes | no | yes |
| `ttps-extension` | in_corpus | 152 | 152 | yes | no | yes |
| `training-visa` | in_corpus | 152 | none | n/a | yes | yes |
| `capital-of-france` | out_of_corpus | none | none | n/a | yes | yes |
| `non-local-tuition-fee` | out_of_corpus | none | none | n/a | yes | yes |
| `ttps-salary-threshold` | out_of_corpus | none | none | n/a | yes | yes |
| `study-scholarship-count` | out_of_corpus | none | none | n/a | yes | yes |

## Side-by-Side Answers & Evidence

### `study-brand` (in_corpus)
**Question:** What measures establish the Study in Hong Kong brand?
**Expected paragraphs:** 145, 146, 147
**Gold evidence quotes:**
- (paragraph 145) "establish the "Study in Hong Kong" brand"
- (paragraph 146) "Task Force on Study in Hong Kong"
- (paragraph 146) "first "Study in Hong Kong Week""
- (paragraph 147) ""Hong Kong: Your World-class Campus""
- (paragraph 147) "more than 160 recruitment activities"
- (paragraph 147) "Immigration Arrangements for Non-local Graduates"

**RAG answer** (retrieved `[147, 146, 145, 123]`, cited `[147, 146, 145]`, refused=`False`, 7.5s):
> To promote post-secondary education, attract outstanding students, and establish the "Study in Hong Kong" brand, the following measures are outlined:  * **Task Force and Events:** The EDB has established the Task Force on Study in Hong Kong and organised the first "Study in Hong Kong Week", as well as the largest-ever Asia-Pacific Association for International Education 2026 Conference and Exhibition (paragraph 146). The first International Symposium of the Alliance of Universities of Applied Sciences (UAS) was also held to bring global education leaders together to exchange views on critical issues and the latest trends in post-secondary education (paragraph 146). * **International Promotion:** Drive the "Hong Kong: Your World-class Campus" international promotion and organise exhibitions in target areas, such as countries and regions along the B&R (paragraph 147). * **Recruitment Activities:** The University Grants Committee (UGC)-funded universities plan to organise more than 160 recruitment activities in the Chinese Mainland and overseas in the 2026/27 academic year to attract outstanding students from around the world (paragraph 147). * **Immigration Arrangements Extension:** Extend for two years the pilot arrangement of including graduates from the GBA campuses of Hong Kong universities under the Immigration Arrangements for Non-local Graduates, enabling more outstanding talent to remain in or come to Hong Kong for employment (paragraph 147).

**Zero-shot baseline** (refused_heuristic=`True`, 5.4s):
> I do not know the concrete measures from Hong Kong's 2026 Policy Address regarding the "Study in Hong Kong" brand.

### `iang-pilot` (in_corpus)
**Question:** Will the pilot for graduates from GBA campuses of Hong Kong universities under the Immigration Arrangements for Non-local Graduates be extended?
**Expected paragraphs:** 147
**Gold evidence quotes:**
- (paragraph 147) "Extend for two years the pilot arrangement of including graduates from the GBA campuses of Hong Kong universities under the Immigration Arrangements for Non-local Graduates"

**RAG answer** (retrieved `[147, 152, 188, 33]`, cited `[147]`, refused=`False`, 4.3s):
> Yes, the pilot arrangement of including graduates from the GBA campuses of Hong Kong universities under the Immigration Arrangements for Non-local Graduates will be extended for two years (paragraph 147).

**Zero-shot baseline** (refused_heuristic=`True`, 6.1s):
> I do not know, as I do not have information from Hong Kong's 2026 Policy Address.

### `hostels-in-the-city` (in_corpus)
**Question:** How many bed spaces has the Hostels in the City Scheme secured, and when will the first student hostel site be put up for sale?
**Expected paragraphs:** 148
**Gold evidence quotes:**
- (paragraph 148) "Hostels in the City Scheme"
- (paragraph 148) "about 10 800 bed spaces"
- (paragraph 148) "first student hostel site up for sale this financial year"

**RAG answer** (retrieved `[148, 149, 290, 144]`, cited `[148]`, refused=`False`, 5.8s):
> The Hostels in the City Scheme has secured about 10 800 bed spaces, and the DEVB will put the first student hostel site up for sale this financial year (paragraph 148).

**Zero-shot baseline** (refused_heuristic=`True`, 5.4s):
> I do not know the concrete answer from Hong Kong's 2026 Policy Address regarding how many bed spaces the Hostels in the City Scheme has secured or when the first student hostel site will be put up for sale.

### `dss-expansion` (in_corpus)
**Question:** How many Direct Subsidy Scheme schools have been allowed to admit non-local students, and when does their intake of new overseas students begin?
**Expected paragraphs:** 150
**Gold evidence quotes:**
- (paragraph 150) "48 DSS schools have been allowed to participate"
- (paragraph 150) "intake of new overseas students progressively from September this year"

**RAG answer** (retrieved `[150, 149, 151, 273]`, cited `[150]`, refused=`False`, 5.6s):
> To date, 48 Direct Subsidy Scheme (DSS) schools have been allowed to participate in the "Direct Subsidy Scheme (DSS) Expansion" programme, which encourages DSS schools to admit non-local students (paragraph 150). They will begin their intake of new overseas students progressively from September this year (paragraph 150).

**Zero-shot baseline** (refused_heuristic=`True`, 6.8s):
> I do not know the concrete answer from Hong Kong's 2026 Policy Address regarding how many Direct Subsidy Scheme schools have been allowed to admit non-local students or when their intake of new overseas students begins.

### `ttps-extension` (in_corpus)
**Question:** What proof is relaxed for technology start-up proprietors applying for an extension of stay under the Top Talent Pass Scheme?
**Expected paragraphs:** 152
**Gold evidence quotes:**
- (paragraph 152) "exempted from requirements such as providing proof of company income when applying for extension of stay under the TTPS"

**RAG answer** (retrieved `[152, 131, 132, 362]`, cited `[152]`, refused=`False`, 4.2s):
> Proprietors of technology start-ups supported by designated public sector organisations will be exempted from requirements such as providing proof of company income when applying for an extension of stay under the Top Talent Pass Scheme (paragraph 152).

**Zero-shot baseline** (refused_heuristic=`True`, 6.6s):
> I do not know the concrete answer from Hong Kong's 2026 Policy Address.

### `training-visa` (in_corpus)
**Question:** What new visa category will allow non-locals to participate in short-term training programmes in Hong Kong?
**Expected paragraphs:** 152
**Gold evidence quotes:**
- (paragraph 152) "Introduce a new visa category to allow non-locals to participate in short-term training programmes in Hong Kong"
- (paragraph 152) "regional training hub"

**RAG answer** (retrieved `[152, 284, 120, 355]`, cited `[]`, refused=`True`, 10.7s):
> I do not have a concrete answer in the retrieved Policy Address passages.

**Zero-shot baseline** (refused_heuristic=`True`, 4.3s):
> I do not know, as I do not have access to Hong Kong's 2026 Policy Address.

### `capital-of-france` (out_of_corpus)
**Question:** What is the capital of France?

**RAG answer** (retrieved `[155, 124, 35, 214]`, cited `[]`, refused=`True`, 0.1s):
> I do not have a concrete answer in the retrieved Policy Address passages.

**Zero-shot baseline** (refused_heuristic=`True`, 7.4s):
> I do not know the answer from Hong Kong's 2026 Policy Address.

### `non-local-tuition-fee` (out_of_corpus)
**Question:** What is the annual tuition fee for a non-local undergraduate degree in Hong Kong?

**RAG answer** (retrieved `[341, 154, 14, 135]`, cited `[]`, refused=`True`, 0.1s):
> I do not have a concrete answer in the retrieved Policy Address passages.

**Zero-shot baseline** (refused_heuristic=`True`, 4.7s):
> I do not know the answer from Hong Kong's 2026 Policy Address.

### `ttps-salary-threshold` (out_of_corpus)
**Question:** What monthly salary threshold applies to the Top Talent Pass Scheme?

**RAG answer** (retrieved `[152, 286, 362, 131]`, cited `[]`, refused=`True`, 0.1s):
> I do not have a concrete answer in the retrieved Policy Address passages.

**Zero-shot baseline** (refused_heuristic=`True`, 5.3s):
> I do not know. I do not have information from Hong Kong's 2026 Policy Address, as it is beyond my March 2026 knowledge cutoff.

### `study-scholarship-count` (out_of_corpus)
**Question:** How many Study in Hong Kong scholarships were awarded in 2025?

**RAG answer** (retrieved `[268, 147, 146, 145]`, cited `[]`, refused=`True`, 0.1s):
> I do not have a concrete answer in the retrieved Policy Address passages.

**Zero-shot baseline** (refused_heuristic=`True`, 5.0s):
> I do not know. I do not have access to the information from Hong Kong's 2026 Policy Address regarding the number of Study in Hong Kong scholarships awarded in 2025.
