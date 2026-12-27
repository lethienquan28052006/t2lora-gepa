# GEPA + Text-to-LoRA

Nghiên cứu cách kết hợp hai phương pháp:

- **[GEPA](https://arxiv.org/abs/2507.19457)** tối ưu *prompt*: cho model làm thử, đọc lỗi, viết lại instruction.
- **[Text-to-LoRA (T2L)](https://arxiv.org/abs/2506.06105)** sinh *weight*: một hypernetwork đọc mô tả task và tạo ra LoRA.

**Câu hỏi chính:** đoạn text tốt nhất để model *đọc* có phải là đoạn text tốt nhất để *sinh ra LoRA* không?

## Các hướng

| # | Hướng | Trạng thái | Kết luận |
|---|---|---|---|
| [00](experiments/00_reproduce/README.md) | Tái lập model gốc và T2L | Đạt trên cả 4 tập | GSM8K: 41,17 → 44,45, tác giả công bố 41,02 → 44,11 |
| [01](experiments/01_gepa_on_t2l/README.md) | T2L đóng băng → GEPA tối ưu instruction (**ưu tiên**) | Chưa đạt với Mistral-7B tự viết prompt | T2L + GEPA hơn GEPA một mình, nhưng không hơn T2L một mình trên tập nào |
| [02](experiments/02_description_test/README.md) | Mô tả có ảnh hưởng đến LoRA không | Xong | Rất ít: chuỗi vô nghĩa vẫn giữ 65–90% lợi ích của T2L |
| 03 | GEPA tối ưu mô tả đưa vào T2L | Dừng | Theo kết quả 02, các mô tả đúng cho điểm ngang nhau |
| 04 | Tối ưu cả mô tả lẫn instruction | Chờ 01 hoặc 03 có cải thiện | |
| [05](experiments/05_doc_to_lora/README.md) | Doc-to-LoRA: hướng dẫn dài → LoRA, trên Qwen3-4B | Code phép thử xong, chưa chạy | |

Mỗi hướng có README riêng: câu hỏi, các nhánh, tiêu chí đạt, nhật ký.

## Kết quả

<!-- results:start (sinh tự động bởi `t2lgepa report`, đừng sửa tay) -->
| Thí nghiệm | Lần chạy | Model | Tập (n) | Nhánh | Acc | So với baseline, 95% CI | Không chọn đáp án | Acc (cách chấm của T2L) | T2L công bố |
|---|---|---|---|---|---|---|---|---|---|
| 00_reproduce_mistral_7b | 20261223T160358279035Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | gsm8k/test (1319) | base | 43.21 | baseline |  | 41.17 | 41.02 |
| 00_reproduce_mistral_7b | 20261223T160358279035Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | gsm8k/test (1319) | t2l (TB 3 nhánh, 44.58–46.25) | 45.56 | +2.35 [-0.20, +4.93] |  | 44.45 | 44.11 |
| 00_reproduce_mistral_7b_boolq | 20261223T165255102911Z | mistralai/Mistral-7B-Instruct-v0.2 | boolq/test (3270) | base | 81.77 | baseline | 3.0% | 71.35 | 71.56 |
| 00_reproduce_mistral_7b_boolq | 20261223T165255102911Z | mistralai/Mistral-7B-Instruct-v0.2 | boolq/test (3270) | t2l (TB 3 nhánh, 84.50–85.05) | 84.70 | +2.93 [+2.05, +3.78] | 0.1% | 84.60 | 84.62 |
| 00_reproduce_mistral_7b_hellaswag | 20261223T170536125983Z | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/test (10042) | base | 56.90 | baseline | 13.6% | 49.86 | 49.64 |
| 00_reproduce_mistral_7b_hellaswag | 20261223T170536125983Z | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/test (10042) | t2l (TB 3 nhánh, 67.71–67.98) | 67.83 | +10.93 [+10.09, +11.74] | 0.1% | 67.86 | 67.08 |
| 00_reproduce_mistral_7b_winogrande | 20261223T175653989252Z | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/test (1267) | base | 56.51 | baseline | 4.5% | 45.46 | 45.07 |
| 00_reproduce_mistral_7b_winogrande | 20261223T175653989252Z | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/test (1267) | t2l (TB 3 nhánh, 61.64–64.01) | 63.04 | +6.52 [+4.34, +8.71] | 0.0% | 63.01 | 63.14 |
| 01_gepa_on_t2l_mistral_7b | 20261224T210045075163Z | mistralai/Mistral-7B-Instruct-v0.2 | gsm8k/dev (3000) | a_base | 46.63 | baseline |  | 45.37 |  |
| 01_gepa_on_t2l_mistral_7b | 20261224T210045075163Z | mistralai/Mistral-7B-Instruct-v0.2 | gsm8k/dev (3000) | b_gepa (TB 3 nhánh, 46.10–46.60) | 46.40 | -0.23 [-0.92, +0.46] |  | 45.03 |  |
| 01_gepa_on_t2l_mistral_7b | 20261224T210045075163Z | mistralai/Mistral-7B-Instruct-v0.2 | gsm8k/dev (3000) | c_t2l | 48.87 | +2.23 [+0.40, +4.17] |  | 47.93 |  |
| 01_gepa_on_t2l_mistral_7b | 20261224T210045075163Z | mistralai/Mistral-7B-Instruct-v0.2 | gsm8k/dev (3000) | d_t2l_gepa (TB 3 nhánh, 48.60–49.03) | 48.82 | +2.19 [+0.30, +4.04] |  | 48.00 |  |
| 01_gepa_on_t2l_mistral_7b | 20261224T210045075163Z | mistralai/Mistral-7B-Instruct-v0.2 | gsm8k/dev (3000) | e_t2l_base_prompt (TB 3 nhánh, 48.03–49.27) | 48.81 | +2.18 [+0.33, +4.07] |  | 47.93 |  |
| 01_gepa_on_t2l_mistral_7b_boolq | 20261224T215302774128Z | mistralai/Mistral-7B-Instruct-v0.2 | boolq/dev (3000) | a_base | 86.20 | baseline | 1.0% | 76.03 |  |
| 01_gepa_on_t2l_mistral_7b_boolq | 20261224T215302774128Z | mistralai/Mistral-7B-Instruct-v0.2 | boolq/dev (3000) | b_gepa (TB 3 nhánh, 84.60–85.93) | 85.08 | -1.12 [-1.69, -0.60] | 1.3% | 76.49 |  |
| 01_gepa_on_t2l_mistral_7b_boolq | 20261224T215302774128Z | mistralai/Mistral-7B-Instruct-v0.2 | boolq/dev (3000) | c_t2l | 87.27 | +1.07 [+0.33, +1.83] | 0.0% | 87.17 |  |
| 01_gepa_on_t2l_mistral_7b_boolq | 20261224T215302774128Z | mistralai/Mistral-7B-Instruct-v0.2 | boolq/dev (3000) | d_t2l_gepa (TB 3 nhánh, 86.20–87.17) | 86.81 | +0.61 [-0.06, +1.31] | 0.1% | 86.56 |  |
| 01_gepa_on_t2l_mistral_7b_boolq | 20261224T215302774128Z | mistralai/Mistral-7B-Instruct-v0.2 | boolq/dev (3000) | e_t2l_base_prompt (TB 3 nhánh, 86.27–87.17) | 86.64 | +0.44 [-0.24, +1.17] | 0.1% | 86.68 |  |
| 01_gepa_on_t2l_mistral_7b_hellaswag | 20261224T222004197583Z | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/dev (3000) | a_base | 57.70 | baseline | 9.6% | 51.03 |  |
| 01_gepa_on_t2l_mistral_7b_hellaswag | 20261224T222004197583Z | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/dev (3000) | b_gepa (TB 3 nhánh, 59.30–63.13) | 61.69 | +3.99 [+2.66, +5.39] | 1.8% | 33.16 |  |
| 01_gepa_on_t2l_mistral_7b_hellaswag | 20261224T222004197583Z | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/dev (3000) | c_t2l | 69.23 | +11.53 [+10.03, +13.03] | 0.0% | 69.23 |  |
| 01_gepa_on_t2l_mistral_7b_hellaswag | 20261224T222004197583Z | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/dev (3000) | d_t2l_gepa (TB 3 nhánh, 67.43–68.80) | 68.17 | +10.47 [+9.02, +11.94] | 0.0% | 68.20 |  |
| 01_gepa_on_t2l_mistral_7b_hellaswag | 20261224T222004197583Z | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/dev (3000) | e_t2l_base_prompt (TB 3 nhánh, 64.70–67.80) | 66.20 | +8.50 [+7.04, +10.07] | 0.0% | 66.19 |  |
| 01_gepa_on_t2l_mistral_7b_winogrande | 20261224T231744677176Z | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/dev (3000) | a_base | 58.40 | baseline | 4.2% | 40.47 |  |
| 01_gepa_on_t2l_mistral_7b_winogrande | 20261224T231744677176Z | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/dev (3000) | b_gepa (TB 3 nhánh, 55.47–57.83) | 56.89 | -1.51 [-2.97, -0.03] | 1.9% | 22.61 |  |
| 01_gepa_on_t2l_mistral_7b_winogrande | 20261224T231744677176Z | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/dev (3000) | c_t2l | 67.20 | +8.80 [+7.27, +10.40] | 0.0% | 67.20 |  |
| 01_gepa_on_t2l_mistral_7b_winogrande | 20261224T231744677176Z | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/dev (3000) | d_t2l_gepa (TB 3 nhánh, 63.07–67.13) | 65.77 | +7.37 [+5.88, +8.90] | 0.0% | 60.39 |  |
| 01_gepa_on_t2l_mistral_7b_winogrande | 20261224T231744677176Z | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/dev (3000) | e_t2l_base_prompt (TB 3 nhánh, 62.03–64.03) | 63.11 | +4.71 [+3.03, +6.42] | 0.6% | 41.91 |  |
| 01_prompt_test_mistral_7b_boolq | 20261224T012511968460Z | mistralai/Mistral-7B-Instruct-v0.2 | boolq/dev (3000) | a_base | 86.03 | baseline | 1.0% | 76.30 |  |
| 01_prompt_test_mistral_7b_boolq | 20261224T012511968460Z | mistralai/Mistral-7B-Instruct-v0.2 | boolq/dev (3000) | a_prompt | 85.30 | -0.73 [-1.33, -0.17] | 1.0% | 77.90 |  |
| 01_prompt_test_mistral_7b_boolq | 20261224T012511968460Z | mistralai/Mistral-7B-Instruct-v0.2 | boolq/dev (3000) | c_t2l | 87.30 | +1.27 [+0.53, +2.07] | 0.0% | 87.20 |  |
| 01_prompt_test_mistral_7b_boolq | 20261224T012511968460Z | mistralai/Mistral-7B-Instruct-v0.2 | boolq/dev (3000) | c_t2l_prompt | 87.43 | +1.40 [+0.63, +2.27] | 0.0% | 87.40 |  |
| 01_prompt_test_mistral_7b_hellaswag | 20261224T014750971475Z | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/dev (3000) | a_base | 58.03 | baseline | 9.6% | 51.23 |  |
| 01_prompt_test_mistral_7b_hellaswag | 20261224T014750971475Z | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/dev (3000) | a_prompt | 58.03 | +0.00 [-1.20, +1.30] | 5.7% | 55.87 |  |
| 01_prompt_test_mistral_7b_hellaswag | 20261224T014750971475Z | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/dev (3000) | c_t2l | 69.17 | +11.13 [+9.63, +12.63] | 0.0% | 69.17 |  |
| 01_prompt_test_mistral_7b_hellaswag | 20261224T014750971475Z | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/dev (3000) | c_t2l_prompt | 67.33 | +9.30 [+7.87, +10.77] | 0.0% | 67.33 |  |
| 01_prompt_test_mistral_7b_winogrande | 20261224T022959618368Z | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/dev (3000) | a_base | 58.33 | baseline | 4.2% | 40.53 |  |
| 01_prompt_test_mistral_7b_winogrande | 20261224T022959618368Z | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/dev (3000) | a_prompt | 55.57 | -2.77 [-4.27, -1.30] | 4.4% | 30.50 |  |
| 01_prompt_test_mistral_7b_winogrande | 20261224T022959618368Z | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/dev (3000) | c_t2l | 67.17 | +8.83 [+7.33, +10.40] | 0.0% | 67.17 |  |
| 01_prompt_test_mistral_7b_winogrande | 20261224T022959618368Z | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/dev (3000) | c_t2l_prompt | 66.27 | +7.93 [+6.40, +9.50] | 0.0% | 66.27 |  |
| 02_description_test_mistral_7b | 20261226T141355083526Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | gsm8k/dev (3000) | base | 45.23 | baseline |  | 43.70 |  |
| 02_description_test_mistral_7b | 20261226T141355083526Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | gsm8k/dev (3000) | right (TB 10 nhánh, 47.53–48.93) | 48.27 | +3.04 [+1.40, +4.64] |  | 47.59 |  |
| 02_description_test_mistral_7b | 20261226T141355083526Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | gsm8k/dev (3000) | wrong_task (TB 3 nhánh, 47.63–48.90) | 48.27 | +3.03 [+1.39, +4.63] |  | 47.37 |  |
| 02_description_test_mistral_7b | 20261226T141355083526Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | gsm8k/dev (3000) | random_string | 47.20 | +1.97 [+0.00, +3.87] |  | 46.63 |  |
| 02_description_test_mistral_7b_boolq | 20261226T151316903982Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | boolq/dev (3000) | base | 83.07 | baseline | 3.2% | 71.93 |  |
| 02_description_test_mistral_7b_boolq | 20261226T151316903982Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | boolq/dev (3000) | right (TB 10 nhánh, 85.60–86.37) | 86.06 | +2.99 [+2.18, +3.82] | 0.1% | 86.08 |  |
| 02_description_test_mistral_7b_boolq | 20261226T151316903982Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | boolq/dev (3000) | wrong_task (TB 3 nhánh, 85.10–85.47) | 85.30 | +2.23 [+1.40, +3.07] | 0.3% | 85.12 |  |
| 02_description_test_mistral_7b_boolq | 20261226T151316903982Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | boolq/dev (3000) | random_string | 85.10 | +2.03 [+1.13, +2.93] | 0.6% | 84.83 |  |
| 02_description_test_mistral_7b_hellaswag | 20261226T152330705701Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/dev (3000) | base | 57.00 | baseline | 13.2% | 49.57 |  |
| 02_description_test_mistral_7b_hellaswag | 20261226T152330705701Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/dev (3000) | right (TB 10 nhánh, 67.57–68.20) | 67.89 | +10.89 [+9.39, +12.29] | 0.0% | 67.89 |  |
| 02_description_test_mistral_7b_hellaswag | 20261226T152330705701Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/dev (3000) | wrong_task (TB 3 nhánh, 66.23–67.37) | 66.94 | +9.94 [+8.53, +11.30] | 0.1% | 66.93 |  |
| 02_description_test_mistral_7b_hellaswag | 20261226T152330705701Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | hellaswag/dev (3000) | random_string | 66.77 | +9.77 [+8.33, +11.13] | 0.0% | 66.77 |  |
| 02_description_test_mistral_7b_winogrande | 20261226T154401511241Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/dev (3000) | base | 55.47 | baseline | 4.7% | 45.57 |  |
| 02_description_test_mistral_7b_winogrande | 20261226T154401511241Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/dev (3000) | right (TB 10 nhánh, 63.03–64.43) | 63.97 | +8.50 [+7.10, +9.91] | 0.0% | 63.95 |  |
| 02_description_test_mistral_7b_winogrande | 20261226T154401511241Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/dev (3000) | wrong_task (TB 3 nhánh, 62.40–63.77) | 63.24 | +7.78 [+6.41, +9.14] | 0.0% | 63.16 |  |
| 02_description_test_mistral_7b_winogrande | 20261226T154401511241Z ⚠️ | mistralai/Mistral-7B-Instruct-v0.2 | winogrande/dev (3000) | random_string | 61.83 | +6.37 [+4.90, +7.80] | 0.0% | 61.57 |  |

| Thí nghiệm | Lần chạy | So sánh cặp | Chênh lệch, 95% CI |
|---|---|---|---|
| 01_gepa_on_t2l_mistral_7b | 20261224T210045075163Z | d_t2l_gepa − b_gepa | +2.42 [+0.59, +4.18] |
| 01_gepa_on_t2l_mistral_7b | 20261224T210045075163Z | d_t2l_gepa − c_t2l | -0.04 [-0.72, +0.61] |
| 01_gepa_on_t2l_mistral_7b | 20261224T210045075163Z | d_t2l_gepa − e_t2l_base_prompt | +0.01 [-0.44, +0.47] |
| 01_gepa_on_t2l_mistral_7b_boolq | 20261224T215302774128Z | d_t2l_gepa − b_gepa | +1.73 [+1.19, +2.31] |
| 01_gepa_on_t2l_mistral_7b_boolq | 20261224T215302774128Z | d_t2l_gepa − c_t2l | -0.46 [-0.93, +0.03] |
| 01_gepa_on_t2l_mistral_7b_boolq | 20261224T215302774128Z | d_t2l_gepa − e_t2l_base_prompt | +0.17 [-0.16, +0.49] |
| 01_gepa_on_t2l_mistral_7b_hellaswag | 20261224T222004197583Z | d_t2l_gepa − b_gepa | +6.48 [+5.42, +7.46] |
| 01_gepa_on_t2l_mistral_7b_hellaswag | 20261224T222004197583Z | d_t2l_gepa − c_t2l | -1.07 [-2.12, -0.03] |
| 01_gepa_on_t2l_mistral_7b_hellaswag | 20261224T222004197583Z | d_t2l_gepa − e_t2l_base_prompt | +1.97 [+1.13, +2.80] |
| 01_gepa_on_t2l_mistral_7b_winogrande | 20261224T231744677176Z | d_t2l_gepa − b_gepa | +8.88 [+7.56, +10.13] |
| 01_gepa_on_t2l_mistral_7b_winogrande | 20261224T231744677176Z | d_t2l_gepa − c_t2l | -1.43 [-1.98, -0.88] |
| 01_gepa_on_t2l_mistral_7b_winogrande | 20261224T231744677176Z | d_t2l_gepa − e_t2l_base_prompt | +2.66 [+1.68, +3.67] |
| 01_prompt_test_mistral_7b_boolq | 20261224T012511968460Z | c_t2l − a_prompt | +2.00 [+1.20, +2.87] |
| 01_prompt_test_mistral_7b_boolq | 20261224T012511968460Z | c_t2l_prompt − a_prompt | +2.13 [+1.33, +3.00] |
| 01_prompt_test_mistral_7b_boolq | 20261224T012511968460Z | c_t2l_prompt − c_t2l | +0.13 [-0.27, +0.53] |
| 01_prompt_test_mistral_7b_hellaswag | 20261224T014750971475Z | c_t2l − a_prompt | +11.13 [+9.57, +12.73] |
| 01_prompt_test_mistral_7b_hellaswag | 20261224T014750971475Z | c_t2l_prompt − a_prompt | +9.30 [+7.93, +10.80] |
| 01_prompt_test_mistral_7b_hellaswag | 20261224T014750971475Z | c_t2l_prompt − c_t2l | -1.83 [-2.67, -1.07] |
| 01_prompt_test_mistral_7b_winogrande | 20261224T022959618368Z | c_t2l − a_prompt | +11.60 [+9.80, +13.40] |
| 01_prompt_test_mistral_7b_winogrande | 20261224T022959618368Z | c_t2l_prompt − a_prompt | +10.70 [+8.93, +12.50] |
| 01_prompt_test_mistral_7b_winogrande | 20261224T022959618368Z | c_t2l_prompt − c_t2l | -0.90 [-1.80, +0.03] |

⚠️ = chạy khi code chưa commit, có thể không tái lập được.
<!-- results:end -->

"Acc" là cách chấm đã sửa lỗi (dấu phẩy hàng nghìn, câu trả lời như "Option 1"), dùng cho kết luận của mình. "Cách chấm của T2L" giữ nguyên
code gốc, chỉ dùng để so với số công bố. "Không chọn đáp án" là tỉ lệ câu model từ chối hoặc nêu nhiều
đáp án, chỉ có ở tập trắc nghiệm. CI chỉ tính nhiễu do chọn câu hỏi, không tính nhiễu giữa các seed.

## Dataset

Đều lấy từ paper T2L. Checkpoint không được train trên tập nào trong số này.

| Tập | Dạng câu hỏi | Test | Mistral-7B gốc → T2L (tác giả công bố) |
|---|---|---|---|
| `gsm8k` | Toán đố, trả lời bằng lập luận | 1319 | 41,02 → 44,11 |
| `boolq` | Đọc đoạn văn, đúng hay sai | 3270 | 71,56 → 84,62 |
| `hellaswag` | Chọn câu kết hợp lý trong 4 câu | 10042 | 49,64 → 67,08 |
| `winogrande` | Chọn từ điền vào chỗ trống, 2 lựa chọn | 1267 | 45,07 → 63,14 |

Mỗi tập chia tập train gốc thành `opt_train` (500) và `opt_val` (500) cho GEPA, `dev` (3000) để so các nhánh. `test` là
tập tác giả dùng để đánh giá, chỉ dùng cho hướng 00 và số cuối cùng. Config của GSM8K không có đuôi, các tập khác có tên
tập ở cuối, ví dụ `00_reproduce_mistral_7b_boolq.yaml`.

## Cấu trúc

```text
configs/models/        model nào, chạy bằng backend nào
configs/searches/      mỗi lần tìm prompt bằng GEPA một file
configs/experiments/   mỗi thí nghiệm một file: các nhánh, tập dữ liệu, sampling
experiments/           ghi chép từng hướng
prompts/               prompt GEPA tìm được, mỗi seed một file (commit vào git)
results/               tóm tắt mỗi lần chạy (commit vào git)
src/t2lgepa/           backends/ (vLLM, Ollama), tasks/ (dữ liệu, chấm điểm), t2l/ (sinh LoRA), optimize (GEPA), run, report
tests/
vendor/text-to-lora/   code gốc của T2L (submodule)
legacy/                code, báo cáo, slide cũ: setup sai, KHÔNG dùng số liệu trong đó
runs/                  câu trả lời thô và checkpoint để chạy tiếp (không commit)
adapters/ data/ weights/  LoRA đã sinh, dữ liệu, weight (không commit)
```

## Cài đặt

Cần [uv](https://docs.astral.sh/uv/). Phần chính, không cần GPU:

```bash
uv sync && uv run pytest
```

Trên máy GPU, vLLM và T2L cần hai môi trường riêng vì phiên bản thư viện xung khắc.

vLLM:

```bash
uv venv .venv-vllm --python 3.11 && uv pip install --python .venv-vllm vllm==0.10.2 transformers==4.55.4 kernels==0.9.0
```

T2L (tác giả khuyến nghị GPU trên 16 GB):

```bash
git submodule update --init && (cd vendor/text-to-lora && uv sync --python 3.10)
```

Doc-to-LoRA (chỉ cho hướng 05):

```bash
git submodule update --init && uv venv .venv-d2l --python 3.10 && uv pip install --python .venv-d2l torch==2.6.0 transformers==4.51.3 accelerate==1.6.0 peft==0.15.2 datasets==3.6.0 einops==0.8.1 jaxtyping==0.3.2 bitsandbytes==0.46.1 tokenizers==0.21.0
```

Tạo file cấu hình máy rồi mở ra sửa:

```bash
cp .env.example .env
```

| Biến trong `.env` | Ý nghĩa |
|---|---|
| `GPUS` | Số GPU như trong `nvidia-smi`. `6,7` chạy hai bản của model, `6` chỉ dùng một GPU |
| `GPU_MEMORY_GB` | VRAM tối đa trên **mỗi** GPU. `20` cho mọi GPU, hoặc `20,30` cho từng cái |
| `SERVER_PORT` | Port của server đầu tiên, GPU sau dùng port kế tiếp |
| `WEIGHTS_DIR` | Nơi tải weight về và cũng là nơi nạp lên, khoảng 17 GB cho Mistral, thêm 10 GB cho Qwen3-4B và Doc-to-LoRA |
| `MODEL_PATH` | Để trống, hoặc trỏ tới thư mục đã có sẵn Mistral-7B-Instruct-v0.2 thì không tải nữa. Model khác vẫn tự tải |
| `HF_TOKEN` | Không bắt buộc |
| `OLLAMA_API_KEY` | Không cần. Chỉ dùng khi đổi LLM viết lại prompt sang Ollama Cloud |

Weight tự tải ở lần chạy đầu và được ghim theo commit, checkpoint T2L được đối chiếu với script train của tác giả. Muốn
tải trước:

```bash
uv run t2lgepa download
```

## Chạy

Một lệnh làm hết: sinh LoRA còn thiếu, bật server trên các GPU, chạy, rồi tắt server. Chạy thử 20 câu trước (không vào
bảng kết quả):

```bash
uv run t2lgepa run configs/experiments/00_reproduce_mistral_7b.yaml --limit 20
```

Chạy đầy đủ và cập nhật bảng ở trên:

```bash
uv run t2lgepa run configs/experiments/00_reproduce_mistral_7b.yaml && uv run t2lgepa report
```

Chạy nhiều dataset trong một lần bật server. Gõ lại lệnh thì thí nghiệm nào xong rồi sẽ được bỏ qua:

```bash
uv run t2lgepa run configs/experiments/00_reproduce_mistral_7b*.yaml --max-hours 5 && uv run t2lgepa report
```

Chạy GEPA (hướng 01): xem [experiments/01_gepa_on_t2l](experiments/01_gepa_on_t2l/README.md).

### Dừng và chạy tiếp

| Muốn | Cách |
|---|---|
| Chạy tối đa N giờ rồi tự lưu và tắt server | thêm `--max-hours 5` |
| Chạy tiếp | gõ lại đúng lệnh cũ |
| Bỏ phần đang dở, chạy lại từ đầu | thêm `--fresh` |
| Chỉ dùng một GPU cho lần này | thêm `--gpus 6` |
| Dừng ngay | `Ctrl-C` một lần (vẫn lưu và tắt server) |
| Tắt server còn sót lại, ví dụ sau `kill -9` | `uv run t2lgepa down` |

- Mỗi câu trả lời được ghi xuống `runs/` ngay khi có, nên mất điện hay bị kill cũng chỉ mất các câu đang chạy dở.
- Giờ tính từ lúc gõ lệnh, gồm cả thời gian tải và nạp model. Câu đang chạy dở được chờ xong, nên lúc dừng có thể trễ
  vài giây; nếu đang viết lại prompt thì có thể trễ thêm một chút.
- Lần sau được đổi GPU, VRAM và số GPU. Đổi config thí nghiệm hoặc phiên bản vLLM thì chương trình từ chối chạy tiếp,
  để không trộn câu trả lời của hai thiết lập.
- `--fresh` không xóa gì, chỉ cất bản cũ sang một bên trong `runs/`.
- Khi sửa cách chấm điểm, `uv run t2lgepa rescore` chấm lại mọi câu trả lời đã lưu, không cần GPU.
- Khi tạm dừng, lệnh trả về mã 75 nên phần sau `&&` không chạy.

Muốn giữ server bật giữa nhiều lần chạy thì mở `uv run t2lgepa serve` ở một terminal riêng; `run` và `optimize` sẽ dùng
server đó và không tắt nó. Muốn chạy tiếp khi đã đóng SSH thì dùng `tmux`.

### GPU và VRAM

Mỗi GPU chạy một server độc lập với một bản đầy đủ của model, câu hỏi chia đều. Mỗi bản cần khoảng 15 GB cho weight,
phần còn lại quyết định trả lời được bao nhiêu câu cùng lúc. vLLM có thể dùng thêm khoảng 1–2 GB ngoài mức đã đặt.
Chương trình dừng ngay nếu GPU không còn đủ chỗ trống.

Nên commit code trước khi chạy đầy đủ: mỗi kết quả lưu commit, config, GPU, phiên bản vLLM và được đánh dấu ⚠️ nếu còn
thay đổi chưa commit.

## Chọn model: tự host hoặc Ollama

| Config | Chạy ở đâu | Gắn được LoRA của T2L | Dùng cho |
|---|---|---|---|
| `mistral_7b.yaml` | vLLM trên máy mình | Có | Mọi nhánh thí nghiệm |
| `qwen3_4b.yaml` | vLLM trên máy mình | LoRA của Doc-to-LoRA | Hướng 05 |
| `mistral_7b_writer.yaml` | Chung server với `mistral_7b.yaml`, không gắn LoRA | | LLM viết lại prompt trong GEPA |
| `ollama_cloud.yaml` | ollama.com, cần API key | Không | LLM viết lại prompt mạnh hơn, nếu muốn |
| `ollama_local.yaml` | Ollama trên máy mình | Không | Thử nhanh |

Muốn dùng model khác thì tạo thêm file trong `configs/models/`. Mỗi thí nghiệm chỉ có một model config, nên các nhánh
không thể lẫn backend; dùng Ollama cho nhánh T2L sẽ báo lỗi.

Dùng Ollama Cloud: tạo key tại <https://ollama.com/settings/keys>, điền vào `OLLAMA_API_KEY` trong `.env`, rồi thử:

```bash
uv run t2lgepa check configs/models/ollama_cloud.yaml
```
