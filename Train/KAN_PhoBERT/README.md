# KAN + PhoBERT cho định giá nhà Hà Nội

Chạy các lệnh sau từ Train/KAN_PhoBERT trong môi trường Python 3.12. Dùng Git LFS để tải đầy đủ CSV trong Clean/output. Trên Linux, cài Java x64 cho VnCoreNLP.

Ví dụ PowerShell cho tập chia ngẫu nhiên và seed 42:

```powershell
Copy-Item ../../Clean/output/Hanoi_Clean_Tabular.csv, ../../Clean/output/Hanoi_Clean_Text.csv, ../../Clean/output/leakage_audit.csv .
python -m pip install -r thesis_pipeline/requirements-text.txt
python kan_hanoi/train.py --seeds 42
python thesis_pipeline/fetch_text_assets.py
python thesis_pipeline/text_data.py
python thesis_pipeline/encode_text.py --variants full --output thesis_pipeline/results/embeddings/int8_96_v2
python thesis_pipeline/train_multimodal.py --families kan_phobert --variants full --seeds 42
python thesis_pipeline/finetune_phobert.py --seeds 42
```

Bước huấn luyện KAN tạo tệp chia tập kan_hanoi/results/random/splits.csv. Bản đóng băng dùng embedding từ PhoBERT. Bước fine-tune sử dụng checkpoint cùng seed của bản đóng băng. Kết quả được ghi vào thesis_pipeline/results/text_models.
