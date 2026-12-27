# 05. Doc-to-LoRA có truyền được hướng dẫn không

**Câu hỏi:** đưa một bản hướng dẫn vào [Doc-to-LoRA (D2L)](https://arxiv.org/abs/2602.15902) để nó biến thành LoRA, model có
làm theo hướng dẫn đó như khi được đọc trong prompt không? Nếu không thì GEPA tối ưu văn bản cho D2L cũng vô ích, giống
kết quả của [hướng 02](../02_description_test/README.md) với T2L.

**Config:** `configs/experiments/05_d2l_instruction_qwen3_4b_*.yaml`, Qwen3-4B-Instruct-2507, không quantize, `dev` 3000 câu.
Dùng checkpoint có sẵn của tác giả, không train gì.

| Nhánh | Model thấy gì |
|---|---|
| `base` | Chỉ câu hỏi |
| `prompt` | Hướng dẫn nằm trong prompt |
| `d2l_right` | Chỉ câu hỏi, cùng hướng dẫn đó nằm trong LoRA |
| `d2l_wrong` | Như trên nhưng là hướng dẫn của tập khác (trung bình 3–4 bản) |
| `d2l_random` | Như trên nhưng là các từ ngẫu nhiên |

**Năm tập:** GSM8K, BoolQ, HellaSwag, WinoGrande, và `boolq_codes`. Tập cuối là các câu BoolQ với luật "có thì trả lời ZEBRA,
không thì trả lời MAPLE", luật này không có trong câu hỏi. Model gốc gần như chắc chắn 0 điểm, nên tập này đo thẳng
hướng dẫn có đi qua được LoRA không, kể cả khi hướng dẫn của bốn tập kia không giúp gì cho Qwen3.

**Tiêu chí, đặt trước khi chạy.** "Hơn" nghĩa là khoảng tin cậy 95% nằm hẳn trên 0.

| Kết quả | Kết luận |
|---|---|
| `d2l_right` hơn cả `d2l_wrong` và `d2l_random` trên ít nhất một tập thật mà `prompt` hơn `base` | Làm tiếp: GEPA tối ưu văn bản cho D2L |
| Chỉ hơn trên `boolq_codes` | D2L truyền được luật rõ ràng nhưng không giúp task thật; phải tìm task cần luật hoặc kiến thức riêng |
| Không hơn trên tập nào | D2L không truyền được hướng dẫn, bỏ cách này |
| `prompt` không hơn `base` trên cả bốn tập thật | Bốn tập đó không trả lời được câu hỏi, chỉ đọc `boolq_codes` |

D2L được train để bắt chước model *khi có văn bản trong prompt*, nên không nên chờ `d2l_right` vượt `prompt`.

```bash
uv run t2lgepa run configs/experiments/05_d2l_instruction_qwen3_4b*.yaml && uv run t2lgepa report
```

## Khác với code của tác giả

- Attention thường thay cho `flash-attn` (khó cài). Mỗi lần chỉ một văn bản, không có padding, nên phép tính giống nhau.
- D2L nhân B·A với `lora_alpha`, không phải `alpha / r`. Hệ số này được nhân sẵn vào B để vLLM hiểu đúng.
- Mỗi văn bản tối đa 512 token, đúng độ dài một đoạn lúc train.

## Nhật ký

**2026-12-27, thử trên CPU vài câu.** LoRA tạo từ bài viết về Sakana AI giúp model kể đúng ba người sáng lập khi không được
đọc bài (model gốc nói không biết công ty này), nên việc chuyển sang LoRA chạy đúng. Năm thành lập thì nó tự bịa. Với luật ZEBRA/MAPLE,
hai câu thử đều trả lời gọn một từ nhưng vẫn là "YES"/"No", không dùng từ mã. Dấu hiệu ban đầu: D2L nhớ *thông tin* tốt hơn
làm theo *luật*. Quá ít câu để kết luận.
