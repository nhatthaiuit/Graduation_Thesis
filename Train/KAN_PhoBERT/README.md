# KAN + PhoBERT cho định giá nhà Hà Nội

Chạy các lệnh sau từ Train/KAN_PhoBERT trong môi trường Python 3.12. Dùng Git LFS để tải đầy đủ CSV trong Train/Data và tệp leakage_audit.csv trong Clean/output. Trên Linux, cài Java x64 cho VnCoreNLP.

Ví dụ PowerShell cho các tập Train, Val, Test có sẵn và seed 42:

```powershell
python -m pip install -r thesis_pipeline/requirements-text.txt
python thesis_pipeline/fetch_text_assets.py
python thesis_pipeline/text_data.py
python thesis_pipeline/encode_text.py --variants full --output thesis_pipeline/results/embeddings/int8_96_v2
python thesis_pipeline/train_multimodal.py --families kan_phobert --variants full --seeds 42
python thesis_pipeline/finetune_phobert.py --seeds 42
```

Mô hình đọc trực tiếp ba cặp Hanoi_Tabular và Hanoi_Text từ Train/Data, ghép theo id và giữ nguyên tập của từng tin. Mô hình học trên Train, chọn checkpoint bằng Val và đánh giá trên Test. Kết quả nằm trong thesis_pipeline/results/text_models/repository.
