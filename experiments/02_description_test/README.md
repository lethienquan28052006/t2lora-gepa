# 02. Mô tả có ảnh hưởng đến LoRA không

**Câu hỏi:** đổi mô tả đưa vào T2L thì độ chính xác có đổi đủ nhiều để GEPA có cái mà tối ưu không?

**Config:** `configs/experiments/02_description_test_mistral_7b.yaml`, trên `dev` (1000 câu).

- `right`: 10 mô tả đúng (3 của tác giả, 7 tự viết)
- `wrong_task`: 3 mô tả của task khác
- `random_string`: chuỗi vô nghĩa

**Cách đọc**

| Kết quả | Kết luận |
|---|---|
| Các mô tả đúng chênh nhau vượt mức nhiễu | Làm hướng 03 |
| `right` gần bằng nhau nhưng hơn `wrong_task` | T2L nhận ra task nhưng ít nhạy với cách viết, GEPA ít dư địa |
| `wrong_task` ngang `right` | T2L gần như bỏ qua mô tả, bỏ hướng 03 |

Với 10 mô tả và 1000 câu, chênh vài điểm giữa mô tả tốt nhất và tệ nhất có thể chỉ do may rủi. Trước khi kết luận, lấy
2–3 mô tả tốt nhất và tệ nhất chạy lại trên tập câu hỏi khác.

## Dấu hiệu cần lưu ý từ trước

Tác giả T2L ghi rằng với bản train bằng SFT (bản mình dùng), **mô tả ngẫu nhiên vẫn sinh ra LoRA khá tốt**, dù mô tả
đúng tốt hơn rõ. Trong bộ số họ công bố lại cho Mistral-7B, một LoRA đa nhiệm không cần mô tả đạt trung bình 66,7, còn
T2L 67,0. Riêng GSM8K, LoRA đa nhiệm (45,6–46,5) còn cao hơn T2L (44,0–44,2). Dư địa của mô tả có thể nhỏ, nên chạy
hướng này sớm.

## Nhật ký

Chưa chạy.
