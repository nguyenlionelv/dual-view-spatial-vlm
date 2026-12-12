# Dual-View Spatial VLM

Đồ án nghiên cứu khả năng suy luận không gian của mô hình thị giác–ngôn ngữ qua bài toán **Spatial Question Answering**. Mô hình nhận các khung hình RGB theo thứ tự thời gian cùng một câu hỏi và sinh câu trả lời về không gian trong video.

## Phạm vi hiện tại

Repo đã triển khai cấu hình đối chứng fine-tune projector của `OpenGVLab/InternVL3-2B`. Quá trình huấn luyện chỉ cập nhật `mlp1`, đóng băng InternViT, Qwen2.5 và LM head. Loss được tính trên đáp án và token kết thúc. Mã tái sử dụng đường ViT → pixel unshuffle → projector của InternVL và tham khảo cách SpaceMind đóng băng các thành phần. [InternVL3-2B](https://huggingface.co/OpenGVLab/InternVL3-2B) · [Huấn luyện SpaceMind](https://github.com/RealMikeDuke/SpaceMind/blob/main/internvl_chat/internvl/train/internvl_chat_finetune.py#L1083-L1119)

Các thí nghiệm tiếp theo sẽ đánh giá CGMF và post-fusion self-attention. Nhánh top-down BEV thuộc giai đoạn mở rộng. Quy trình train và resume đã được kiểm tra trên CPU với mô hình nhỏ. Pilot với checkpoint đầy đủ trên T4 vẫn cần xác nhận.

## Cấu trúc mã nguồn

| Thành phần | Trách nhiệm |
|---|---|
| [`configs/`](configs/) | Checkpoint, revision, dữ liệu và tham số thí nghiệm. |
| [`src/data/`](src/data/) | Chuẩn bị VSI-Train-10k, tách scene, lấy frame và tạo input cho InternVL. |
| [`src/models/backbone.py`](src/models/backbone.py) | Nạp model, đóng băng tham số và tính loss. |
| [`src/training/projector_trainer.py`](src/training/projector_trainer.py) | Vòng lặp huấn luyện và validation. |
| [`src/training/checkpoint.py`](src/training/checkpoint.py) | Lưu, khôi phục checkpoint và xuất trọng số projector. |
