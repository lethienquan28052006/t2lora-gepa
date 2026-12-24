# 00. Tái lập model gốc và T2L

**Câu hỏi:** setup của mình có cho ra số gần với tác giả T2L không? Mọi hướng sau đều phụ thuộc vào bước này.

**Config:** `configs/experiments/00_reproduce_mistral_7b*.yaml`, mỗi dataset một file.

## Số cần đạt (Mistral-7B-Instruct-v0.2, tập test, cột "cách chấm của T2L")

| Tập | Gốc | + T2L (TB 3 mô tả) |
|---|---|---|
| GSM8K | 41,02 | 44,02 / 44,20 |
| BoolQ | 71,56 | 84,62 / 84,62 |
| HellaSwag | 49,64 | 67,08 / 67,07 |
| WinoGrande | 45,07 | 63,14 / 63,14 |

Lấy từ [README của tác giả](https://github.com/SakanaAI/text-to-lora#test_tube-reproducibility), không lấy bảng 2 trong
paper (40,9 → 45,8): tác giả đã train lại model và công bố bộ số mới. Hai số T2L là hai lần chạy của họ.

**Đạt khi** mỗi nhánh lệch không quá 3 điểm và T2L cao hơn model gốc.

## Những chi tiết dễ sai

- **Prompt và prefill** theo đúng code đánh giá gốc, kể cả system message rỗng và `Let's think step by step.` ở đầu
  câu trả lời.
- **Thứ tự `q_proj`/`v_proj`.** Code gốc của T2L đánh số hai module theo thứ tự của một `set` trong Python, thứ tự này đổi
  theo mỗi lần khởi động. Khoảng một nửa số lần chạy sẽ tráo hai module và sinh LoRA khác mà không báo lỗi. Checkpoint
  Mistral được train với `v_proj` = 0, `q_proj` = 1 (thấy ở cả thứ tự head trong `hypermod.pt` lẫn
  `adapter_config.json`). `generate.py` luôn dùng thứ tự này.
- **Scaling của LoRA.** T2L được train với rsLoRA, nhưng vLLM 0.5.4 mà tác giả dùng để đánh giá bỏ qua thiết lập này và
  tính `alpha/r`. vLLM mới thì tôn trọng nó, làm LoRA mạnh hơn khoảng 2,8 lần. Config dùng `alpha_over_r` để khớp số
  công bố.
- **Cách chấm gốc** cắt số ở dấu phẩy: "1,200" thành 200. Vì vậy mỗi lần chạy lưu cả hai cách chấm.
- **Cách chấm gốc của tập trắc nghiệm** chỉ nhìn ký tự đầu, nên "Option 1" bị tính sai dù đúng. Model gốc hay trả lời kiểu
  này hơn thì mức tăng công bố của T2L bị thổi phồng; so hai cột điểm sẽ thấy. BoolQ thì tìm chữ ở bất kỳ đâu, ví dụ số
  1 trong "1990" được hiểu là `true`.
- **Khác biệt còn lại:** mình dùng vLLM 0.10.2 thay vì 0.5.4.

## Nhật ký

**2026-12-23, kiểm tra trước, chưa đo độ chính xác.** Trên CPU, checkpoint `mistral_7b_t2l` nạp đủ mọi key và sinh được
3 LoRA. Tham số train ghi trong checkpoint khớp với script của tác giả. Model gốc được thay bằng một bản chỉ có đúng kích
thước, vì T2L chỉ dùng kích thước của nó.

**2026-12-23, GSM8K: đạt.** Chạy đủ 1319 câu trên hai GPU, `results/00_reproduce_mistral_7b/20261223T160358279035Z.json`.

| | Cách chấm của T2L | Công bố | Cách chấm đã sửa |
|---|---|---|---|
| Gốc | 41,17 | 41,02 | 43,21 |
| + T2L | 44,45 | 44,11 | 45,56 |

- Với cách chấm đã sửa, T2L chỉ hơn 2,35 điểm, 95% CI từ −0,20 đến +4,93: chưa chắc chắn.
- Model gốc bị cắt giữa chừng 34 câu, T2L 1–4 câu. Một phần mức tăng có thể đến từ việc trả lời gọn hơn.
- Ba mô tả đạt 44,58–46,25, chưa đủ để nói mô tả nào tốt hơn.

Vì mức tăng nhỏ so với sai số, `dev` được tăng từ 1000 lên 3000 câu và thêm BoolQ, HellaSwag, WinoGrande.

**2026-12-24, BoolQ, HellaSwag, WinoGrande: đạt.** Theo cách chấm của T2L, mọi số lệch công bố dưới 1 điểm.

**Lỗi trong cách chấm của mình, đã sửa.** Khi model từ chối trả lời, ví dụ "không đủ thông tin để biết câu nào (0, 1, 2, 3)
đúng", bộ chấm lấy số cuối làm câu trả lời nên có lúc đúng nhờ may. Lỗi này nâng điểm model gốc, nhất là ở HellaSwag. Giờ
từ chối hoặc nêu nhiều đáp án đều tính là sai. Đã chấm lại và đọc bằng mắt 120 câu trả lời dài (`cham_diem.txt`), không thấy
câu nào bị đọc nhầm.

| Tập | T2L hơn gốc, cách chấm của T2L | T2L hơn gốc, cách đã sửa (95% CI) | Gốc không chọn đáp án | Gốc đúng, chỉ tính câu có chọn | T2L |
|---|---|---|---|---|---|
| BoolQ | +13,3 | +2,9 (+2,0 đến +3,8) | 3,0% | 84,3 | 84,7 |
| HellaSwag | +18,0 | +10,9 (+10,1 đến +11,7) | 13,6% | 65,9 | 67,8 |
| WinoGrande | +17,6 | +6,5 (+4,3 đến +8,7) | 4,5% | 59,2 | 63,0 |

(Phép thử ở hướng 01 sau đó cho thấy nhận định dưới đây không đúng với HellaSwag và WinoGrande.) Phần lớn mức tăng của T2L đến từ việc trả lời đúng định dạng và chịu chọn đáp án. Cột "chỉ tính câu có chọn" chỉ để tham
khảo, vì các câu bị từ chối có thể khó hơn. Prompt cũng có thể sửa hai lỗi này, nên nhánh A và B của hướng 01 là phép so
quan trọng nhất.
