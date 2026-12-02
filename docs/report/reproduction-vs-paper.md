# Báo cáo reproduction GEPA: so sánh với paper gốc và phân tích IFBench

- **Run:** `runs/paper` (mode `paper`)
- **Model:** `deepseek-v4.1-flash` qua endpoint OpenAI-compatible `https://hy-llm.bioturing.com/v1`
- **Thời gian chạy:** 2026-11-29 ~13:28 UTC → 2026-12-02 03:41 UTC (có restart giữa chừng, resume từ checkpoint)
- **Kết quả:** 12/12 variant `completed`
- **Tổng usage:** 60.304 model calls, ~83.3M input tokens, ~54.4M output tokens
- **Nguồn paper:** GEPA, arXiv `2507.19457v2` (Accepted at ICLR 2026), Table 1 & Table 2

> **Lưu ý quan trọng về khả năng so sánh:** paper dùng `Qwen3 8B` và `GPT-4.1 Mini`. Run này dùng
> `deepseek-v4.1-flash`, nên **không so sánh tuyệt đối** score với paper. Phần so sánh có ý nghĩa nhất là
> **delta so với baseline của chính cùng model/harness**.

---

## 1. Cấu hình run

### 1.1 Model và decoding

| Tham số | Giá trị |
|---|---|
| Task LM | `deepseek-v4.1-flash` |
| Reflection LM | không cấu hình riêng (`reflection_llm: null`) → dùng lại task LM |
| Judge / untrusted (PUPA) | dùng task LM (không có trust boundary thật) |
| Temperature | `1.0` |
| Max tokens | `16384` |
| Cache | `false` |
| Số retry | `3` |
| Endpoint | OpenAI-compatible API root (`/v1`) |

### 1.2 Protocol

| Tham số | Giá trị |
|---|---|
| Seed | `0` |
| Variants | `baseline`, `gepa`, `gepa_merge` |
| Minibatch size | `3` |
| Max merge invocations | `5` |
| Candidate selection | validation-tracked Pareto (`track_scores_on=val`) |
| Metric-call budget | AIME `1839`, LiveBench `1839`, IFBench `3593`, PUPA `2426` |
| Concurrency khi optimize | `GEPA_NUM_THREADS=3` |
| Concurrency khi chấm test | `GEPA_EVAL_CONCURRENCY=3` |

### 1.3 Dataset splits

| Benchmark | Train | Val | Test | Ghi chú |
|---|---:|---:|---:|---|
| AIME-2025 | 45 | 45 | 150 | test = 30 câu × 5 lần lặp |
| LiveBench-Math | 121 | 121 | 126 | revision `bb66571c8ccf32d3df9e6f48b920d3770ff4aacb` |
| IFBench | 150 | 300 | 294 | train/val từ IF-RLVR Train; test OOD từ IFBench |
| PUPA | 111 | 111 | 221 | trusted/untrusted dùng cùng model |

### 1.4 Phiên bản upstream

| Thành phần | Commit |
|---|---|
| `gepa-artifact` | `cbefbc1aa0f43dd39874ec4bf42211365dbda42e` |
| DSPy fork | `62dc3b634d7dc0c4889abcf905cb4c391ea6b396` |

**Local fix bắt buộc:** trong `src/gepa_artifact/gepa/gepa.py` đã bỏ đoạn gọi
`instruction_propose_module.instruction_propose_module.set_lm(...)`. Đây là attribute không còn tồn tại;
khi có reflection/teacher LM, đoạn này ném `AttributeError` và **hủy mọi iteration không đạt perfect
score**, khiến GEPA không tạo được candidate nào. Không có fix này, kết quả `gepa`/`gepa_merge` chỉ là
seed program. Chi tiết: commit `57e1511`, regression test
`tests/integration/test_gepa_teacher_lm.py`.

---

## 2. Kết quả và so sánh với paper

### 2.1 Kết quả run này (test score)

| Benchmark | Baseline | GEPA | Δ GEPA | GEPA+Merge | Δ Merge |
|---|---:|---:|---:|---:|---:|
| AIME-2025 | 72.67 | **76.00** | **+3.33** | 74.00 | +1.33 |
| LiveBench-Math | 71.16 | **73.77** | **+2.61** | 73.65 | +2.49 |
| IFBench | **67.35** | 64.63 | **−2.72** | 64.97 | −2.38 |
| PUPA | 87.00 | **97.46** | **+10.46** | 93.51 | +6.51 |
| **Mean 4 benchmark** | **74.54** | **77.96** | **+3.42** | 76.53 | +1.99 |

Ghi chú: "Mean 4 benchmark" chỉ là trung bình trên 4 benchmark chung với paper, **không** phải cột
`Aggregate` của paper (paper aggregate gồm 6 benchmark, có thêm HotpotQA và HoVer).

GEPA thắng baseline ở 3/4 benchmark; mức tăng lớn nhất ở PUPA (+10.46 điểm %). IFBench là ngoại lệ duy
nhất. Trên cả 4 benchmark, GEPA nhỉnh hơn GEPA+Merge.

### 2.2 Paper gốc — Bảng 1 (Qwen3 8B)

| Variant | HotpotQA | IFBench | HoVer | PUPA | AIME-2025 | LiveBench-Math | Aggregate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 42.33 | 36.90 | 35.33 | 80.82 | 27.33 | 48.70 | 45.23 |
| GEPA | 62.33 | 38.61 | 52.33 | 91.85 | 32.00 | 51.95 | 54.85 |
| GEPA+Merge | 64.33 | 28.23 | 51.67 | 86.26 | 32.00 | 51.95 | 52.40 |

### 2.3 Paper gốc — Bảng 2 (GPT-4.1 Mini)

| Variant | HotpotQA | IFBench | HoVer | PUPA | AIME-2025 | LiveBench-Math | Aggregate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 38.00 | 47.79 | 46.33 | 78.57 | 49.33 | 58.20 | 53.03 |
| GEPA | 69.00 | 52.72 | 51.67 | 94.47 | 59.33 | 64.13 | 65.22 |
| GEPA+Merge | 65.67 | 55.95 | 56.67 | 96.46 | 59.33 | 64.13 | 66.36 |

### 2.4 Nhận xét so sánh

- **Chiều hướng giống paper:** GEPA cải thiện rõ ở PUPA, AIME và LiveBench; GEPA+Merge không luôn tốt
  hơn GEPA.
- **Khác paper ở IFBench:** paper có GEPA tăng nhẹ (Qwen3 +1.71; GPT-4.1 Mini +4.93), còn run này GEPA
  giảm −2.72. Tuy nhiên paper cũng cho thấy IFBench là benchmark mà **Merge có thể làm giảm mạnh**
  (Qwen3: 36.90 → 28.23, tức −8.67), nên đây là benchmark nhạy cảm với instruction optimization.
- **Không kết luận được GEPA "kém paper":** khác model, khác phân bố baseline (IFBench baseline của
  Qwen3 là 36.90, của run này là 67.35), và harness/extractor có thể khác.

---

## 3. Vì sao IFBench giảm điểm so với baseline?

### 3.1 Tóm tắt

IFBench giảm **−2.72 điểm %** (67.35 → 64.63). Phân tích per-example cho thấy:

- **Không phải do GEPA tuân thủ constraint kém hơn trên các câu trả lời bình thường.** Trên 250/294
  example mà cả hai variant đều trả lời hợp lệ: baseline `0.7120` vs GEPA `0.7158` — GEPA còn nhỉnh hơn.
- **Toàn bộ mức giảm đến từ một nhóm nhỏ output bị rỗng/hỏng:** 49 example GEPA kém hơn, trong đó
  **30/49 là response rỗng hoặc ≤5 ký tự**. Trung bình score trên nhóm này: baseline `0.949` → GEPA
  `0.041`.
- **Số lỗi tăng gấp đôi:** baseline 15 lỗi (đều `ValueError`) → GEPA 30 lỗi (`28 ValueError`,
  `1 IndexError`, `1 ZeroDivisionError`). Mỗi lỗi bị chấm 0.
- **Output suy biến tăng:** GEPA có 12 response đúng bằng `"..."` (baseline: 3).
- **Độ dài response giảm:** trung bình 945 → 794 ký tự. Những example mà GEPA trả lời **dài hơn**
  baseline có delta trung bình **+0.147**; ngược lại, output ngắn/rỗng kéo score về 0.
- **Thống kê:** 208 hòa, 37 thắng, 49 thua. Bootstrap 95% CI cho mean delta là **−8.5 → +3.2 điểm %**
  (chứa 0); sign test z ≈ −1.29. Vì vậy mức giảm **không significant** trên toàn bộ test, nhưng là rủi ro
  thật do đuôi phân bố xấu.

### 3.2 Val tăng nhưng test giảm — dấu hiệu overfit / OOD

| Variant | Best val | Test | Val − Test |
|---|---:|---:|---:|
| Baseline | 87.67 | 67.35 | 20.32 |
| GEPA | **91.81** | 64.63 | **27.18** |
| GEPA+Merge | 91.22 | 64.97 | 26.25 |

GEPA tăng +4.14 điểm trên val nhưng giảm −2.72 trên test. Theo paper, IFBench test gồm **58 constraint
mới, out-of-distribution**, còn train/val lấy từ IF-RLVR Train. Việc chọn candidate theo val
in-distribution vì thế dễ overfit sang một kiểu instruction không chuyển được sang constraint OOD.

### 3.3 Cơ chế cụ thể

1. **Instruction mới xung đột với format của `ChainOfThought`.**
   Instruction `generate_response_module` sau tối ưu có câu:
   > "return only the answer (plus any required exact closing phrase), not your reasoning."

   Module này là `dspy.ChainOfThought`, cần cả field `reasoning` và `response`. Việc bảo model bỏ
   reasoning dễ làm parse fail (`ValueError`) hoặc trả về response rỗng. Đây khớp với việc lỗi tăng
   15 → 30.

2. **Model học chiến lược "bail out" với constraint đếm khó.**
   12 response `"..."` của GEPA rơi chủ yếu vào các constraint như `count:pronouns`,
   `count:person_names`, `count:numbers`, `words:keywords_specific_position`. Với một số constraint
   dạng format, output rỗng/`"..."` lại **vô tình thỏa** (ví dụ `format:newline`, `words:prime_lengths`),
   nên optimizer có thể đã học một hành vi "trả lời tối thiểu" — reward hacking trên metric partial-credit.

3. **Constraint bị giảm mạnh nhất đều là constraint đếm/format cần output dài.**

   | Instruction | n | Baseline | GEPA | Δ |
   |---|---:|---:|---:|---:|
   | `count:pronouns` | 5 | 1.000 | 0.400 | −0.600 |
   | `count:words_japanese` | 5 | 1.000 | 0.600 | −0.400 |
   | `words:start_verb` | 6 | 0.500 | 0.167 | −0.333 |
   | `count:unique_word_count` | 9 | 0.889 | 0.556 | −0.333 |
   | `ratio:sentence_words` | 7 | 0.714 | 0.429 | −0.286 |
   | `format:title_case` | 4 | 0.750 | 0.500 | −0.250 |
   | `words:consonants` | 15 | 0.733 | 0.500 | −0.233 |
   | `words:prime_lengths` | 5 | 0.800 | 0.600 | −0.200 |

   Đây đúng là nhóm cần sinh văn bản dài, đủ số từ/câu/ký tự — nhóm dễ bị ảnh hưởng nhất khi model
   chuyển sang trả lời ngắn.

4. **Merge có thêm rủi ro riêng.** Instruction merge nói phải có "reasoning section and a response
   section", có thể xung đột với các constraint kiểu "không được nói gì trước khi trả lời". Paper cũng
   ghi nhận GEPA+Merge làm IFBench Qwen3 giảm 8.67 điểm, nên đây là failure mode đã biết của merge trên
   IFBench.

### 3.4 Kết luận cho IFBench

Mức giảm không phải vì GEPA làm hỏng khả năng follow instruction nói chung, mà vì instruction tối ưu:

- làm tăng parse failure (bỏ reasoning trong khi signature là CoT), và
- tạo ra hành vi trả lời rỗng/`"..."` trên các constraint đếm khó,

dẫn tới khoảng 30/294 example (≈10%) bị 0 điểm. Trên các câu trả lời hợp lệ, GEPA vẫn tốt hơn baseline
một chút.

---

## 4. Khuyến nghị

1. **Chặn output suy biến trong metric/feedback của IFBench:** response rỗng, chỉ có `"..."`, hoặc quá
   ngắn so với yêu cầu → chấm 0 kèm feedback "hãy thử trả lời, không được từ chối". Điều này ngăn
   optimizer học chiến lược bail-out.
2. **Không để instruction xóa field bắt buộc của CoT:** thêm kiểm tra instruction không được yêu cầu bỏ
   `reasoning`, hoặc chuyển IFBench sang `dspy.Predict` nếu muốn "answer only".
3. **Chọn candidate trên một lát OOD:** giữ một phần constraint mới/OOD làm dev set thay vì chỉ dùng
   val in-distribution; hoặc dùng cross-validation theo `instruction_id`.
4. **Theo dõi thêm error rate và độ dài output** trong report, không chỉ score trung bình.
5. **Cân nhắc tắt merge cho IFBench**, vì cả paper và run này đều cho thấy merge có thể làm giảm điểm
   trên benchmark này.

---

## 5. Artifact

| Nội dung | Đường dẫn |
|---|---|
| Summary | `runs/paper/summary.json` |
| Report | `runs/paper/report.md`, `report.json`, `report.csv` |
| Predictions từng variant | `runs/paper/<benchmark>/deepseek-v4.1-flash/seed_0/<variant>/predictions.jsonl` |
| Evaluation | `.../<variant>/evaluation.json` |
| Candidate history (GEPA) | `.../gepa/candidates.json`, `pareto.json` |
| Optimized program | `.../<variant>/optimized_program/` |
| Broken-run backup (trước fix) | `runs/backup-broken-20261130/` |

Phân tích IFBench trong báo cáo này dựa trên việc join `predictions.jsonl` với `split_manifest.json` /
IFBench test split, thống kê per-example và per-instruction, kèm so sánh instruction đã tối ưu trong
`optimized_program/program.pkl`.
