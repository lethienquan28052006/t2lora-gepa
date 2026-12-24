# 01. T2L đóng băng → GEPA tối ưu instruction

**Câu hỏi:** GEPA có cải thiện thêm được model đã gắn LoRA của T2L không?

LoRA sinh một lần từ mô tả ngắn rồi giữ cố định. GEPA tối ưu instruction (system message) và phải thấy lỗi của model
**đã gắn LoRA**.

| Nhánh | LoRA của T2L | Prompt | Trong config |
|---|---|---|---|
| A | | xuất phát | `a_base` |
| B | | GEPA, tối ưu trên model gốc | `b_gepa` |
| C | có | xuất phát | `c_t2l` |
| D | có | GEPA, tối ưu trên model có LoRA | `d_t2l_gepa` |
| E | có | prompt của B | `e_t2l_base_prompt` |
| F | LoRA train trực tiếp trên cùng dữ liệu | xuất phát | chưa có code, làm khi D đạt |

"Xuất phát" là đúng câu instruction mà GEPA bắt đầu từ đó, nên chênh lệch chỉ đến từ việc tìm prompt. Vì có thêm
instruction này, số của A và C ở đây **không so trực tiếp được** với hướng 00.

**Đạt khi** D hơn **cả B lẫn C**, lặp lại qua ít nhất 3 seed.

**Cách đọc:** (D − C) nhỏ hơn hẳn (B − A) nghĩa là hai phương pháp sửa cùng loại lỗi. D ≈ C có thể do LoRA làm model ít
nghe prompt. D ≈ E nghĩa là không cần cho GEPA thấy model đã gắn LoRA.

**Dữ liệu:** GEPA học trên `opt_train`, chọn prompt trên `opt_val`, so sánh trên `dev`. `test` chỉ chạy một lần cuối.
Các tập này không giao nhau.

Với BoolQ, HellaSwag và WinoGrande, câu hỏi gốc của T2L đã dặn "không giải thích". GEPA chỉ sửa được system message nên
phải viết prompt đi cùng câu dặn đó.

## Chạy trước: prompt viết tay có thay được T2L không

Hướng 00 cho thấy T2L chủ yếu giúp model chịu chọn đáp án và viết đúng định dạng. Prompt cũng có thể làm được điều đó, nên
thử trước khi tốn ngân sách cho GEPA. Bốn nhánh, trên `dev` (3000 câu) của BoolQ, HellaSwag, WinoGrande, không cần Ollama:

| | Prompt ngắn (như nhánh A, C) | Prompt viết tay "luôn chọn một đáp án, không từ chối" |
|---|---|---|
| Model gốc | `a_base` | `a_prompt` |
| + T2L | `c_t2l` | `c_t2l_prompt` |

```bash
uv run t2lgepa run configs/experiments/01_prompt_test_mistral_7b_*.yaml --max-hours 5 && uv run t2lgepa report
```

Cách đọc, chốt trước khi có kết quả (95% CI của chênh lệch):

| Kết quả | Kết luận |
|---|---|
| CI của `c_t2l` − `a_prompt` nằm hẳn trên 0 | T2L có thứ mà prompt này không thay được, làm tiếp GEPA trên tập đó |
| CI nằm hẳn dưới 0 | Prompt viết tay đã hơn T2L trên tập đó |
| CI chứa 0 | Chưa phân biệt được; CI hẹp quanh 0 nghĩa là lợi ích của T2L chủ yếu là định dạng |
| CI của `c_t2l_prompt` − `c_t2l` nằm hẳn trên 0 | Model có LoRA vẫn nghe prompt, GEPA có dư địa |

Prompt viết tay đã chốt trước, không sửa theo kết quả trên `dev`.

## Cách chạy

Mỗi dataset chỉ chạy khi hướng 00 đã đạt trên dataset đó. Lệnh dưới đây là cho GSM8K; dataset khác thì thêm đuôi vào tên
config, ví dụ `01_gepa_t2l_mistral_7b_boolq.yaml`. Mọi thứ
chạy trên Mistral-7B tự host, không cần API key.

1. Thử nhanh. Kết quả nằm trong `runs/`, không dùng cho thí nghiệm:

```bash
uv run t2lgepa optimize configs/searches/01_gepa_t2l_mistral_7b.yaml --smoke
```

2. Tìm prompt thật, 2 config × 3 seed. Hết giờ thì tự lưu và tắt server; gõ lại đúng lệnh này để chạy tiếp, seed nào xong
rồi thì bỏ qua:

```bash
uv run t2lgepa optimize configs/searches/01_gepa_base_mistral_7b.yaml configs/searches/01_gepa_t2l_mistral_7b.yaml --seeds 0 1 2 --max-hours 5
```

3. So sánh các nhánh:

```bash
uv run t2lgepa run configs/experiments/01_gepa_on_t2l_mistral_7b.yaml && uv run t2lgepa report
```

## Thiết lập GEPA

- Dùng thư viện `gepa` 0.1.4 của tác giả, giữ nguyên prompt phản tư và cách chọn ứng viên mặc định (không merge).
- LLM viết lại prompt là chính Mistral-7B gốc, không gắn LoRA (`configs/models/mistral_7b_writer.yaml`), như nhau cho B và
  D. Mistral-7B là LLM viết prompt khá yếu: nếu GEPA không cải thiện thì có thể do nó, chưa nói được là GEPA không
  giúp.
- Ngân sách 6000 câu trả lời mỗi lần tìm, như nhau cho B và D. Mỗi prompt mới được chấp nhận tốn 500 câu để đánh giá
  trên `opt_val`.
- Mỗi lượt phản tư xem 10 câu, không phải 3 như paper: điểm ở đây chỉ có đúng hoặc sai, 3 câu cho quá ít thông tin.
- `best_val_accuracy` trong `prompts/` luôn lạc quan vì là số cao nhất trên chính tập dùng để chọn. Kết luận dựa vào
  `dev`.
- Lời gọi LLM hỏng thì dừng và báo lỗi, không lưu kết quả. Riêng thư viện `gepa` mặc định bỏ qua lỗi khi viết lại
  prompt rồi trả về prompt xuất phát, trông giống như "GEPA không cải thiện".

CI trong bảng chỉ tính nhiễu do chọn câu hỏi. Khoảng "thấp nhất–cao nhất" cạnh tên nhánh cho thấy độ lệch giữa các seed.

- Chạy tiếp: `gepa` không lưu bộ sinh số ngẫu nhiên, nên dùng checkpoint của nó sẽ đi theo đường tìm kiếm khác. Ở đây
  mọi câu trả lời được lưu lại và GEPA được phát lại từ đầu với các câu đó, nên kết quả giống như chưa từng dừng.

## Nhật ký

**2026-12-24, prompt viết tay không thay được T2L.** Trên `dev`, 3000 câu mỗi tập:

| Tập | `a_base` | `a_prompt` | `c_t2l` | `c_t2l_prompt` | `c_t2l` − `a_prompt` | `c_t2l_prompt` − `c_t2l` |
|---|---|---|---|---|---|---|
| BoolQ | 86,03 | 85,30 | 87,30 | 87,43 | +2,00 (+1,20 đến +2,87) | +0,13 (−0,27 đến +0,53) |
| HellaSwag | 58,03 | 58,03 | 69,17 | 67,33 | +11,13 (+9,57 đến +12,73) | −1,83 (−2,67 đến −1,07) |
| WinoGrande | 58,33 | 55,57 | 67,17 | 66,27 | +11,60 (+9,80 đến +13,40) | −0,90 (−1,80 đến +0,03) |

- Theo cách đọc đã chốt: làm tiếp GEPA trên cả ba tập. Không tập nào cho thấy prompt giúp thêm model đã có LoRA.
- Dự đoán "T2L chủ yếu chỉ sửa định dạng" không đúng với HellaSwag và WinoGrande. Kể cả khi chỉ tính câu mà `a_base` chịu
  chọn đáp án, T2L vẫn hơn 5,0 và 6,3 điểm. Với BoolQ thì chỉ hơn 0,4 điểm.
- Prompt viết tay chỉ giảm tỉ lệ không chọn đáp án ở HellaSwag (9,6% → 5,7%), điểm vẫn không tăng.
- Mới thử một prompt viết tay, nên chưa nói được prompt do GEPA tìm ra cũng sẽ thua T2L.
