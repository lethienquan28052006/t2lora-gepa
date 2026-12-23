# GEPA + Text-to-LoRA

Nghiên cứu cách kết hợp hai phương pháp:

- **[GEPA](https://arxiv.org/abs/2507.19457)** tối ưu *prompt*: cho model làm thử, đọc lỗi, viết lại instruction.
- **[Text-to-LoRA (T2L)](https://arxiv.org/abs/2506.06105)** sinh *weight*: một hypernetwork đọc mô tả task và tạo ra LoRA.

**Câu hỏi chính:** đoạn text tốt nhất để model *đọc* có phải là đoạn text tốt nhất để *sinh ra LoRA* không?

## Các hướng

| # | Hướng | Trạng thái | Kết luận |
|---|---|---|---|
| [00](experiments/00_reproduce/README.md) | Tái lập model gốc và T2L | Code xong, chưa chạy | |
| [01](experiments/01_gepa_on_t2l/README.md) | T2L đóng băng → GEPA tối ưu instruction (**ưu tiên**) | Code xong (nhánh A–E), chờ 00 đạt rồi chạy | |
| [02](experiments/02_description_test/README.md) | Mô tả có ảnh hưởng đến LoRA không | Code xong, chưa chạy | |
| 03 | GEPA tối ưu mô tả đưa vào T2L | Chờ 02 | |
| 04 | Tối ưu cả mô tả lẫn instruction | Chờ 01 hoặc 03 có cải thiện | |
| 05 | Đổi T2L sang Doc-to-LoRA | Khi T2L không tận dụng được mô tả chi tiết | |

Mỗi hướng có README riêng: câu hỏi, các nhánh, tiêu chí đạt, nhật ký.

## Kết quả

<!-- results:start (sinh tự động bởi `t2lgepa report`, đừng sửa tay) -->
Chưa có lần chạy đầy đủ nào.
<!-- results:end -->

"Acc" là cách chấm đã sửa lỗi dấu phẩy hàng nghìn, dùng cho kết luận của mình. "Cách chấm của T2L" giữ nguyên
code gốc, chỉ dùng để so với số công bố. CI chỉ tính nhiễu do chọn câu hỏi, không tính nhiễu giữa các seed.

## Cấu trúc

```text
configs/models/        model nào, chạy bằng backend nào
configs/searches/      mỗi lần tìm prompt bằng GEPA một file
configs/experiments/   mỗi thí nghiệm một file: các nhánh, tập dữ liệu, sampling
experiments/           ghi chép từng hướng
prompts/               prompt GEPA tìm được, mỗi seed một file (commit vào git)
results/               tóm tắt mỗi lần chạy (commit vào git)
src/t2lgepa/           backends/ (vLLM, Ollama), tasks/ (GSM8K), t2l/ (sinh LoRA), optimize (GEPA), run, report
tests/
vendor/text-to-lora/   code gốc của T2L (submodule)
legacy/                code, báo cáo, slide cũ: setup sai, KHÔNG dùng số liệu trong đó
runs/ adapters/ data/  output thô, LoRA đã sinh, dữ liệu tải về (không commit)
```

## Cài đặt

Cần [uv](https://docs.astral.sh/uv/). Phần chính, không cần GPU:

```bash
uv sync && uv run pytest
```

Trên máy GPU, vLLM và T2L cần hai môi trường riêng vì phiên bản thư viện xung khắc.

vLLM:

```bash
uv venv .venv-vllm --python 3.11 && uv pip install --python .venv-vllm vllm==0.10.2
```

T2L (tác giả khuyến nghị GPU trên 16 GB):

```bash
git submodule update --init && (cd vendor/text-to-lora && uv sync --python 3.10)
```

Đăng nhập Hugging Face một lần. Nếu model yêu cầu chấp nhận điều khoản, lệnh tải sẽ báo và đưa link:

```bash
uvx --from huggingface_hub hf auth login
```

### Weight tự tải

Không cần tải tay: `loras` tải checkpoint T2L và model gốc, `serve` tải model gốc, có sẵn rồi thì bỏ qua. Muốn tải
trước, ví dụ để chạy qua đêm:

```bash
uv run t2lgepa download configs/models/mistral_7b.yaml
```

Sau khi tải, checkpoint T2L được đối chiếu với script train của tác giả (model gốc, số dataset, learning rate...). Sai
model gốc thì dừng, khác chỗ khác thì cảnh báo. Nếu bản phát hành đặt tên thư mục khác với config, chương trình tự tìm
thư mục khớp với paper, và báo lỗi chứ không đoán khi không có đúng một thư mục khớp.

Model gốc, checkpoint T2L và model embedding đều ghim theo commit trên Hugging Face. Việc này là bắt buộc: tháng
11/2026 repo `gte-large-en-v1.5` đổi định dạng, và code gốc của T2L không còn nạp được bản mới nhất.

### GPU và VRAM

`gpu_memory_gb` trong `configs/models/` là mức VRAM tối đa của server, tính bằng GB nên không phụ thuộc loại card (vLLM
có thể dùng thêm khoảng 1–2 GB ngoài mức này). `serve` dừng ngay nếu card không còn đủ chỗ trống.

| Config | Weight | `gpu_memory_gb` |
|---|---|---|
| `mistral_7b.yaml` | khoảng 15 GB | 40 |
| `gemma_2b.yaml` | khoảng 5 GB | 20 |

Phần dư là KV cache, giúp chạy nhiều câu cùng lúc. Chọn card khác bằng `serve ... --gpu 1` và `loras ... --device
cuda:1`. Mức VRAM không làm đổi câu trả lời về mặt thiết kế; các tham số có ảnh hưởng (độ dài ngữ cảnh 4096, greedy, 512
token, seed 42, chat template) lấy theo code đánh giá của tác giả.

## Chạy một thí nghiệm

1. Sinh LoRA từ các mô tả. Làm trước khi bật vLLM để không tranh bộ nhớ GPU:

```bash
uv run t2lgepa loras configs/experiments/00_reproduce_mistral_7b.yaml
```

2. Bật model, để chạy ở một terminal riêng:

```bash
uv run t2lgepa serve configs/models/mistral_7b.yaml
```

3. Chạy thử 20 câu (không vào bảng kết quả):

```bash
uv run t2lgepa run configs/experiments/00_reproduce_mistral_7b.yaml --limit 20
```

4. Chạy đầy đủ rồi cập nhật bảng ở trên:

```bash
uv run t2lgepa run configs/experiments/00_reproduce_mistral_7b.yaml && uv run t2lgepa report
```

Nên commit code trước khi chạy đầy đủ: mỗi kết quả lưu commit, config, phiên bản vLLM và được đánh dấu ⚠️ nếu còn
thay đổi chưa commit.

Chạy GEPA (hướng 01): xem [experiments/01_gepa_on_t2l](experiments/01_gepa_on_t2l/README.md).

## Chọn model: tự host hoặc Ollama

| Config | Chạy ở đâu | Gắn được LoRA của T2L | Dùng cho |
|---|---|---|---|
| `mistral_7b.yaml`, `gemma_2b.yaml` | vLLM trên máy mình | Có | Mọi nhánh thí nghiệm |
| `ollama_cloud.yaml` | ollama.com, cần API key | Không | LLM viết lại prompt trong GEPA |
| `ollama_local.yaml` | Ollama trên máy mình | Không | Thử nhanh |

Muốn dùng model khác thì tạo thêm file trong `configs/models/`. Mỗi thí nghiệm chỉ có một model config, nên các nhánh
không thể lẫn backend; dùng Ollama cho nhánh T2L sẽ báo lỗi.

Dùng Ollama Cloud: tạo key tại <https://ollama.com/settings/keys>, chép `.env.example` thành `.env`, điền key, rồi thử:

```bash
uv run --env-file .env t2lgepa check configs/models/ollama_cloud.yaml
```
