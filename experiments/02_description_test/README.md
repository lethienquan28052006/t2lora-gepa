# 02. Mô tả có ảnh hưởng đến LoRA không

**Câu hỏi:** đổi mô tả đưa vào T2L thì độ chính xác có đổi đủ nhiều để GEPA có cái mà tối ưu không?

**Config:** `configs/experiments/02_description_test_mistral_7b*.yaml`, mỗi dataset một file, trên `dev` (3000 câu).

- `right`: 10 mô tả đúng (GSM8K: 3 của tác giả, 7 tự viết; tập khác: cả 10 của tác giả)
- `wrong_task`: 3 mô tả của task khác
- `random_string`: chuỗi vô nghĩa

**Cách đọc**

| Kết quả | Kết luận |
|---|---|
| Các mô tả đúng chênh nhau vượt mức nhiễu | Làm hướng 03 |
| `right` gần bằng nhau nhưng hơn `wrong_task` | T2L nhận ra task nhưng ít nhạy với cách viết, GEPA ít dư địa |
| `wrong_task` ngang `right` | T2L gần như bỏ qua mô tả, bỏ hướng 03 |

Với 10 mô tả và 3000 câu, chênh vài điểm giữa mô tả tốt nhất và tệ nhất có thể chỉ do may rủi. Trước khi kết luận, lấy
2–3 mô tả tốt nhất và tệ nhất chạy lại trên tập câu hỏi khác.

```bash
uv run t2lgepa run configs/experiments/02_description_test_mistral_7b*.yaml --max-hours 5 && uv run t2lgepa report
```

## Dấu hiệu cần lưu ý từ trước

Tác giả T2L ghi rằng với bản train bằng SFT (bản mình dùng), **mô tả ngẫu nhiên vẫn sinh ra LoRA khá tốt**, dù mô tả
đúng tốt hơn rõ. Trong bộ số họ công bố lại cho Mistral-7B, một LoRA đa nhiệm không cần mô tả đạt trung bình 66,7, còn
T2L 67,0. Riêng GSM8K, LoRA đa nhiệm (45,6–46,5) còn cao hơn T2L (44,0–44,2). Dư địa của mô tả có thể nhỏ, nên chạy
hướng này sớm.

## Nhật ký

**2026-12-23, so LoRA với nhau, chưa đo độ chính xác.** Cosine giữa phần thay đổi weight (B·A, lấy mẫu 1/97 phần tử) của
các LoRA Mistral-7B:

| Cặp | Trung bình | Thấp nhất–cao nhất |
|---|---|---|
| đúng – đúng | 0,93 | 0,82–0,98 |
| đúng – chuỗi vô nghĩa | 0,79 | 0,73–0,84 |
| đúng – sai task | 0,62 | 0,47–0,87 |

T2L có phản ứng với mô tả, và các mô tả đúng cho ra LoRA khá giống nhau. Weight khác nhau chưa nói lên điểm số khác
nhau; phải chạy GSM8K mới biết.

**2026-12-27, chạy đủ bốn tập: viết lại mô tả gần như không đổi điểm, dừng hướng 03 với T2L.** `dev`, 3000 câu:

| Tập | Gốc | Mô tả đúng (TB 10, thấp nhất–cao nhất) | Task khác (TB 3) | Chuỗi vô nghĩa | Chuỗi vô nghĩa giữ được bao nhiêu mức tăng |
|---|---|---|---|---|---|
| GSM8K | 45,23 | 48,27 (47,53–48,93) | 48,27 | 47,20 | 65% |
| BoolQ | 83,07 | 86,06 (85,60–86,37) | 85,30 | 85,10 | 68% |
| HellaSwag | 57,00 | 67,89 (67,57–68,20) | 66,94 | 66,77 | 90% |
| WinoGrande | 55,47 | 63,97 (63,03–64,43) | 63,24 | 61,83 | 75% |

- **Phần lớn lợi ích của T2L không cần mô tả đúng.** Mô tả của task khác giữ 75–100% mức tăng, chuỗi vô nghĩa giữ 65–90%.
- **Mô tả đúng hơn mô tả sai rất ít:** 0,7–0,9 điểm ở ba tập, 0 ở GSM8K. Tóm tắt không có CI cho so sánh này, nên chưa khẳng
  định được từng tập.
- **Các mô tả đúng ngang nhau:** độ lệch chuẩn 0,24–0,45 điểm, cỡ mức nhiễu ước tính với 3000 câu. Mô tả tốt nhất chỉ hơn
  trung bình 0,3–0,7 điểm, và con số đó đã được lợi do chọn cái cao nhất.
- `opt_val` 500 câu không thể chọn đúng giữa các mô tả chênh nhau ít như vậy.
- **Giới hạn:** chỉ thử mô tả viết sẵn. Chưa loại trừ có đoạn text rất khác cho LoRA tốt hơn hẳn; muốn biết phải tối ưu thẳng
  vector mô tả.
- Khớp với arXiv 2612.32552 (T2L train lại trên Qwen3-1.7B: đúng 54,10, task khác 54,45, ngẫu nhiên 55,37), nay thấy điều
  tương tự trên checkpoint gốc của Mistral-7B, dù ở đây mô tả đúng vẫn nhỉnh hơn một chút.
- Ba tập trắc nghiệm và phiên cuối của GSM8K chạy khi code chưa commit; commit ngay sau đó chỉ sửa giới hạn kết nối HTTP.
