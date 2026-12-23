# 01. T2L đóng băng → GEPA tối ưu instruction

**Câu hỏi:** GEPA có cải thiện thêm được model đã gắn LoRA của T2L không?

LoRA sinh một lần từ mô tả ngắn rồi giữ cố định. GEPA tối ưu instruction (system message) và phải thấy lỗi của model
**đã gắn LoRA**.

| Nhánh | LoRA của T2L | Prompt |
|---|---|---|
| A | | thường |
| B | | GEPA, tối ưu trên model gốc |
| C | có | thường |
| D | có | GEPA, tối ưu trên model có LoRA |
| E | có | prompt của B |
| F | LoRA train trực tiếp trên cùng dữ liệu | thường |

Chạy A–D trước, E và F khi D đạt.

**Đạt khi** D hơn **cả B lẫn C**, lặp lại qua ít nhất 3 seed.

**Cách đọc:** (D − C) nhỏ hơn hẳn (B − A) nghĩa là hai phương pháp sửa cùng loại lỗi. D ≈ C có thể do LoRA làm model ít
nghe prompt.

**Dữ liệu:** GEPA học trên `opt_train`, chọn prompt trên `opt_val`, thử nghiệm trên `dev`. `test` chỉ chạy một lần cuối.
Các tập này không giao nhau.

## Nhật ký

Chưa có code GEPA. Viết sau khi hướng 00 đạt.
