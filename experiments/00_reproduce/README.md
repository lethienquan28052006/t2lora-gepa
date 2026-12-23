# 00. Tái lập model gốc và T2L

**Câu hỏi:** setup của mình có cho ra số gần với tác giả T2L không? Mọi hướng sau đều phụ thuộc vào bước này.

**Config:** `configs/experiments/00_reproduce_mistral_7b.yaml`, hoặc `00_reproduce_gemma_2b.yaml` nếu ít GPU.

## Số cần đạt (GSM8K test, 1319 câu, cột "cách chấm của T2L")

| Model | Gốc | + T2L (TB 3 mô tả) |
|---|---|---|
| Mistral-7B-Instruct-v0.2 | 41,02 | 44,02 / 44,20 |
| Gemma-2-2B-it | 55,27 | 56,61 / 56,89 |

Lấy từ [README của tác giả](https://github.com/SakanaAI/text-to-lora#test_tube-reproducibility), không lấy bảng 2 trong
paper (40,9 → 45,8): tác giả đã train lại model và công bố bộ số mới. Hai số T2L là hai lần chạy của họ.

**Đạt khi** mỗi nhánh lệch không quá 3 điểm và T2L cao hơn model gốc.

## Những chi tiết dễ sai

- **Prompt và prefill** theo đúng code đánh giá gốc, kể cả system message rỗng và `Let's think step by step.` ở đầu
  câu trả lời.
- **Scaling của LoRA.** T2L được train với rsLoRA, nhưng vLLM 0.5.4 mà tác giả dùng để đánh giá bỏ qua thiết lập này và
  tính `alpha/r`. vLLM mới thì tôn trọng nó, làm LoRA mạnh hơn khoảng 2,8 lần. Config dùng `alpha_over_r` để khớp số
  công bố.
- **Cách chấm gốc** cắt số ở dấu phẩy: "1,200" thành 200. Vì vậy mỗi lần chạy lưu cả hai cách chấm.
- **Khác biệt còn lại:** mình dùng vLLM 0.10.2 thay vì 0.5.4.

## Nhật ký

**2026-12-23, kiểm tra trước, chưa đo độ chính xác.** Trên CPU, checkpoint `mistral_7b_t2l` nạp đủ mọi key và sinh được
3 LoRA. Tham số train ghi trong checkpoint khớp với script của tác giả. Model gốc được thay bằng một bản chỉ có đúng kích
thước, vì T2L chỉ dùng kích thước của nó.
