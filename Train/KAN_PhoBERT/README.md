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

## Mã đánh giá và thí nghiệm trong luận văn

| Mục | Script |
| --- | --- |
| TF-IDF + LightGBM | `thesis_pipeline/text_baseline.py` |
| H1, embedding văn bản so với vector 0 | `thesis_pipeline/run_h1_matched.py` |
| Batch A, KAN so với MLP | `thesis_pipeline/run_matched_mlp.py` |
| TreeSHAP cho XGBoost, LightGBM và CatBoost | `thesis_pipeline/explain_trees.py` |
| Kiểm chứng metric, replay checkpoint và phân tích bất định | `verify_baselines.py`, `verify_text_models.py`, `replay_finetuned.py`, `paired_intervals.py` trong `thesis_pipeline/` |

Hai lệnh sau huấn luyện ba mô hình cây và chạy TreeSHAP trên tập chia có sẵn của repo.

```powershell
python thesis_pipeline/baselines.py --experiments repository --models xgboost lightgbm catboost
python thesis_pipeline/explain_trees.py --experiment repository
```

TreeSHAP tính đóng góp trên thang log-giá. Kết quả nằm trong `thesis_pipeline/results/shap/repository/`.

H1, Batch A và các script dùng benchmark luận văn cần CSV benchmark gốc, split manifest trong `kan_hanoi/results/` và embedding hoặc checkpoint tương ứng. Đặt các tệp từ bộ bàn giao theo đường dẫn gốc. Tập chia `repository` dùng CSV trong `Train/Data/`. Tập chia `random` dùng manifest benchmark của luận văn.
