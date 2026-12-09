"""Assemble the empirical chapter from completed, saved experiments."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT, EXPERIMENTS, SEEDS, save_json
from text_data import OUTPUT as TEXT_AUDIT
from train_multimodal import OUTPUT as TEXT_MODELS
from paired_intervals import compare

REPORT = ROOT/'thesis_pipeline/report'
DISPLAY = {'kan':'KAN','linear':'Linear Regression','xgboost':'XGBoost','catboost':'CatBoost',
           'lightgbm':'LightGBM','tfidf_lightgbm_full':'TF-IDF + LightGBM',
           'phobert_mlp_full':'PhoBERT + MLP','kan_phobert_full':'KAN–PhoBERT đóng băng',
           'lightgbm_phobert_full':'LightGBM + PhoBERT','kan_phobert_finetuned_full':'KAN–PhoBERT fine-tune'}
METRICS = ['rmse_log','mae_log','r2_log','rmse_vnd','mae_vnd','r2_vnd','mdape_pct']


def load_metrics(folder):
    path = folder/'metrics_by_seed.csv'
    if not path.exists():
        return pd.DataFrame()
    result = pd.read_csv(path)
    if result.seed.duplicated().any():
        raise ValueError(f'Duplicate seeds in {path}')
    return result


def full_runs(name):
    if name=='kan':
        folder = ROOT/'kan_hanoi/results/random'
    elif name in ['linear','lightgbm','catboost','xgboost']:
        folder = ROOT/'thesis_pipeline/results/baselines/random'/name
    else:
        folder = TEXT_MODELS/'random'/name
    return load_metrics(folder)


def generate():
    REPORT.mkdir(parents=True,exist_ok=True)
    lines = ['# Thực nghiệm định giá nhà ở tại Hà Nội','',
             'Bài toán là định giá nhà ở từ thuộc tính bất động sản và mô tả tin rao. Giá rao bằng VND là giá tham chiếu để huấn luyện và đánh giá. Mô hình hồi quy ước lượng log tự nhiên của tổng giá rao, rồi quy đổi về VND. Tập giữ riêng theo thời gian đo khả năng áp dụng mô hình cho tin đăng ở giai đoạn mới. Các thí nghiệm dùng ID tập chia đã lưu cho KAN. Bộ biến đổi học tham số trên tập train và checkpoint được chọn theo RMSE log trên tập validation.','',
             '## Kiểm soát rò rỉ trong văn bản','']
    audit = json.loads((TEXT_AUDIT/'audit_summary.json').read_text(encoding='utf-8'))
    lines += [f"Đã sàng lọc {audit['sample_size']} tin trong mẫu có sẵn. Bộ quy tắc đánh dấu {audit['sample_flagged_before']} tin trước khi sửa và {audit['sample_flagged_after']} tin sau khi sửa. Phép kiểm riêng với cụm giá theo sau bởi chữ số còn {audit['price_cue_after']} tin trong mẫu.",
              'Bảng audit có văn bản trước và sau, cờ phát hiện theo tin và cột xác nhận của người đọc. Các cờ được tạo tự động. Đối chiếu đoạn khớp trong 51 tin cho thấy cần đọc thêm các ca diện tích viết tắt và khuyến mãi tiếng Anh. Việc chấm thủ công đủ 200 tin và đánh giá bao phủ tên dự án, địa chỉ cùng các trường hợp che nhầm vẫn cần xác nhận. Tên dự án được kế thừa từ bản full masking của nguồn. Thống kê masking dùng toàn bộ 27.432 tin trong CSV văn bản. [Ghi chú đối chiếu](../results/text_audit/AUDIT_NOTES.md)','',
              '| Phiên bản | Thao tác |','|---|---|',
              '| Raw | Chuẩn hóa Unicode, khoảng trắng và từ viết tắt. |',
              '| Numeric | Thay các cụm chữ số bằng [NUM]. |',
              '| Price-area | Che tổng giá, đơn giá và diện tích theo cụm. |',
              '| Full | Dùng bản full masking có sẵn, bổ sung nhận dạng giá viết tắt, diện tích, liên hệ, địa chỉ dạng số và cụm khuyến mãi. |','',
              f"Tỷ lệ numeric và price-area trùng văn bản giảm từ {audit['original_numeric_price_area_equal_pct']:.2f}% xuống {audit['revised_numeric_price_area_equal_pct']:.2f}%.",'',
              '| Nhóm masking full | Tỷ lệ tin có cụm được che (%) | Số cụm trung bình mỗi tin |','|---|---:|---:|']
    for row in pd.read_csv(TEXT_AUDIT/'masking_stats.csv').itertuples():
        lines.append(f'| {row.category} | {row.listings_pct:.2f} | {row.mean_spans_per_listing:.3f} |')
    lines += ['','## Benchmark test ngẫu nhiên','',
              '| Mô hình | Số seed | RMSE log | MAE log | R² log | MdAPE (%) |','|---|---:|---:|---:|---:|---:|']
    measured,missing,all_runs = {},[],[]
    for name,display in DISPLAY.items():
        rows = full_runs(name)
        if rows.empty:
            missing.append(name)
            continue
        all_runs.append(rows.assign(model=name,experiment='random'))
        if set(rows.seed.astype(int))!=set(SEEDS):
            missing.append(name)
        average = rows[METRICS].mean()
        measured[name] = average
        formatted = []
        for key in ['rmse_log','mae_log','r2_log','mdape_pct']:
            sd = rows[key].std()
            formatted.append(f'{average[key]:.4f} ± {sd:.4f}' if len(rows)>1 else f'{average[key]:.4f}')
        lines.append(f'| {display} | {len(rows)} | '+' | '.join(formatted)+' |')
    lines += ['','Bảng dùng trung bình và độ lệch chuẩn mẫu giữa seed khi có nhiều lần chạy. Số liệu từng seed nằm trong text_experiments.csv.','',
              '| Mô hình | RMSE (tỷ VND) | MAE (tỷ VND) | R² VND |','|---|---:|---:|---:|']
    for name,row in measured.items():
        lines.append(f'| {DISPLAY[name]} | {row.rmse_vnd/1e9:.3f} | {row.mae_vnd/1e9:.3f} | {row.r2_vnd:.4f} |')
    lines += ['',
              '## Giả thuyết nghiên cứu','',
              '- **H2** đã có benchmark. XGBoost đạt RMSE log 0,2338 và KAN đạt 0,2491 trên random test. KAN có MdAPE thấp nhất ở near_central và suburban trong nhóm mô hình bảng.']
    if 'kan_phobert_full' in measured:
        hybrid = measured['kan_phobert_full']
        for comparator in ['kan','xgboost']:
            base = measured[comparator]
            lines.append(f"- **H1** ở cấu hình PhoBERT đóng băng. KAN–PhoBERT so với {DISPLAY[comparator]} có chênh lệch RMSE log {hybrid.rmse_log-base.rmse_log:+.4f} và MAE log {hybrid.mae_log-base.mae_log:+.4f}. Chênh lệch âm là sai số giảm.")
    else:
        lines.append('- **H1** cần kết quả KAN–PhoBERT full masking để so sánh với các mô hình bảng.')
    if {'kan_phobert_full','lightgbm_phobert_full'} <= measured.keys():
        diff = measured['kan_phobert_full']-measured['lightgbm_phobert_full']
        lines.append(f'- **H3** ở cấu hình dùng chung embedding đóng băng có chênh lệch KAN–PhoBERT trừ LightGBM + PhoBERT là {diff.rmse_log:+.4f} RMSE log và {diff.mae_log:+.4f} MAE log.')
    else:
        lines.append('- **H3** cần cả KAN–PhoBERT và LightGBM + PhoBERT dùng chung embedding full masking.')
    if {'kan_phobert_finetuned_full','kan_phobert_full'} <= measured.keys() and 'kan_phobert_finetuned_full' not in missing:
        delta = measured['kan_phobert_finetuned_full']-measured['kan_phobert_full']
        lines.append(f'- Fine-tune so với giai đoạn đóng băng thay đổi RMSE log {delta.rmse_log:+.4f}, MAE log {delta.mae_log:+.4f} và MdAPE {delta.mdape_pct:+.2f} điểm phần trăm.')
    interval_rows = []
    random = TEXT_MODELS/'random'
    kan_folder = ROOT/'kan_hanoi/results/random'
    xgb_folder = ROOT/'thesis_pipeline/results/baselines/random/xgboost'
    for candidate,key,folder in [
        ('kan_phobert_full','kan',kan_folder),
        ('kan_phobert_full','xgboost',xgb_folder),
        ('kan_phobert_full','lightgbm_phobert_full',random/'lightgbm_phobert_full'),
        ('kan_phobert_finetuned_full','xgboost',xgb_folder),
        ('kan_phobert_finetuned_full','kan_phobert_full',random/'kan_phobert_full')]:
        required = {candidate,key}
        if required <= measured.keys() and all(name not in missing for name in required):
            interval = compare(random/candidate,folder)
            interval_rows.append({'candidate':candidate,'baseline':key,**interval})
    if interval_rows:
        pd.DataFrame(interval_rows).to_csv(REPORT/'paired_intervals.csv',index=False)
        lines += ['','Khoảng 95% dưới đây dùng bootstrap ghép cặp 2.000 lần theo nhóm tin test, giữ cố định 5 seed đã huấn luyện. Chênh lệch được tính từ KAN–PhoBERT trừ mô hình đối chiếu.','',
                  '| Mô hình | Đối chiếu | Khoảng chênh lệch RMSE log | Khoảng chênh lệch MAE log |','|---|---|---:|---:|']
        for row in interval_rows:
            lines.append(f"| {DISPLAY[row['candidate']]} | {DISPLAY[row['baseline']]} | [{row['rmse_log_low']:+.4f}, {row['rmse_log_high']:+.4f}] | [{row['mae_log_low']:+.4f}, {row['mae_log_high']:+.4f}] |")
        lines += ['','KAN độc lập dùng grid 8, còn nhánh KAN của mô hình ghép dùng grid 5 và đầu hồi quy MLP. H1 so sánh hiệu năng dự đoán của các cấu hình đó. Ablation masking giữ cùng kiến trúc mô hình ghép.']
    lines += ['','## Ablation văn bản với seed 42','',
              '| Mức masking KAN–PhoBERT | RMSE log | MAE log | MdAPE (%) |','|---|---:|---:|---:|']
    ablation=[]
    for variant in ['raw','numeric','price_area','full']:
        name = f'kan_phobert_{variant}'
        rows = load_metrics(TEXT_MODELS/'random'/name)
        if rows.empty or 42 not in set(rows.seed.astype(int)):
            missing.append(f'ablation/{variant}')
            continue
        row = rows.loc[rows.seed==42].iloc[0]
        ablation.append({'variant':variant,**row.to_dict()})
        lines.append(f'| {variant} | {row.rmse_log:.4f} | {row.mae_log:.4f} | {row.mdape_pct:.2f} |')
    if ablation:
        pd.DataFrame(ablation).to_csv(REPORT/'text_ablation.csv',index=False)
    else:
        lines.append('| Đang chờ kết quả | — | — | — |')
    if len(ablation)==4:
        scores = {row['variant']:row for row in ablation}
        delta = scores['full']['rmse_log']-scores['raw']['rmse_log']
        lines += ['',f'Chênh lệch RMSE log từ raw sang full masking là {delta:+.4f}. Các lần chạy giữ cùng tập chia, seed, kiến trúc và cấu hình PhoBERT. Phép so sánh phản ánh cả việc che manh mối giá và việc lược bỏ thông tin mô tả như diện tích, tên dự án hoặc địa chỉ.']
    lines += ['','## Kiểm định thời gian và địa lý','',
              '| Kịch bản | Mô hình | RMSE log | MdAPE (%) |','|---|---|---:|---:|']
    for experiment in (name for name in EXPERIMENTS if name not in ('repository', 'random')):
        for name in ['phobert_mlp_full','kan_phobert_full','lightgbm_phobert_full']:
            rows = load_metrics(TEXT_MODELS/experiment/name)
            if rows.empty:
                missing.append(f'{experiment}/{name}')
                continue
            all_runs.append(rows.assign(model=name,experiment=experiment))
            lines.append(f'| {experiment} | {DISPLAY[name]} | {rows.rmse_log.mean():.4f} | {rows.mdape_pct.mean():.2f} |')
    if not any(frame.experiment.iloc[0]!='random' for frame in all_runs):
        lines.append('| Đang chờ kết quả mô hình văn bản và mô hình ghép | — | — | — |')
    lines += ['','Bộ kết quả đối chiếu tabular theo thời gian và địa lý nằm trong BAO_CAO_BASELINES.md. Tập temporal có 158 tin sau lọc.','',
              '## Phân khúc giá và giải thích mô hình','',
              'Ba ngưỡng phân tích dùng tứ phân vị giá trong train theo loại nhà. Budget gồm giá đến Q1. Luxury gồm giá trên Q3 + 3×IQR. Các tin còn lại thuộc mid-tier. Bảng price_tier_summary.csv ghi số tin và sai số theo từng phân khúc. Các ngưỡng chỉ dùng để đánh giá.',
              'TreeSHAP được tính cho các checkpoint LightGBM, XGBoost và CatBoost đã chọn theo validation, trên cùng 512 tin test ngẫu nhiên. Đóng góp one-hot được cộng về đặc trưng gốc và kiểm tra tính cộng trên log giá.','']
    shap = ROOT/'thesis_pipeline/results/shap'
    for name in ['lightgbm','xgboost','catboost']:
        path = shap/f'{name}_importance.csv'
        if path.exists():
            top = pd.read_csv(path).iloc[:3,0].tolist()
            lines.append(f'- {DISPLAY[name]} có ba đặc trưng đứng đầu theo trung bình |SHAP| là '+', '.join(top)+'.')
            lines.append(f'  [Biểu đồ {DISPLAY[name]}](../results/shap/{name}.png)')
    encoder_config = TEXT_MODELS/'random/kan_phobert_full/run_config.json'
    encoder_description = 'PhoBERT-base dùng VnCoreNLP, mean pooling bỏ padding và giới hạn 96 token.'
    if encoder_config.exists():
        encoder = json.loads(encoder_config.read_text(encoding='utf-8'))['encoder']
        backend = {'ov_gpu':'OpenVINO trên Intel Arc với trọng số FP16','ov_cpu':'OpenVINO trên CPU',
                   'int8':'PyTorch CPU với lượng tử hóa động int8','fp32':'PyTorch FP32'}[encoder['mode']]
        encoder_description += f' Benchmark đóng băng dùng {backend}.'
    lines += ['','## Phạm vi kết quả và tái lập','',
              f'- {encoder_description}',
              '- CSV đã được xử lý trước khi bàn giao. Việc điền khuyết trước chia tập và việc nhận dạng cùng căn nhà từ nguồn gốc chưa thể kiểm tra hồi tố.',
              '- Demo định giá chạy cục bộ. SHAP hiển thị cho XGBoost. KAN–PhoBERT có thể ước lượng giá tham chiếu khi có thêm mô tả đã che.',
              '- Quy trình chạy và mô tả các file nằm trong README_TEXT.md.','']
    fine_config = TEXT_MODELS/'random/kan_phobert_finetuned_full/run_config.json'
    if fine_config.exists():
        fine = json.loads(fine_config.read_text(encoding='utf-8'))
        lines += [f"Fine-tune cập nhật encoder và đầu hồi quy từ checkpoint đóng băng. Lượt chạy dùng PyTorch {fine['torch_version']}, batch {fine['batch_size']}, tối đa {fine['max_epochs']} epoch và validation mỗi {fine['validation_steps']} batch cùng cuối epoch. Learning rate encoder là {fine['backbone_lr']:.0e} và learning rate đầu hồi quy là {fine['head_lr']:.0e}. Chọn checkpoint theo RMSE log validation.",'']
    if missing:
        lines += ['## Các thí nghiệm còn thiếu kết quả','']+[f'- {name}' for name in missing]+['']
    lines += ['## Tài liệu phương pháp','',
              '- [PhoBERT-base của VinAI](https://huggingface.co/vinai/phobert-base)',
              '- [VnCoreNLP](https://github.com/vncorenlp/VnCoreNLP)','']
    pd.concat(all_runs,ignore_index=True).to_csv(REPORT/'text_experiments.csv',index=False)
    save_json(REPORT/'text_status.json',{'missing_results':missing,'audit':audit,
             'completed_random_models':list(measured),'fine_tuned_full': 'kan_phobert_finetuned_full' in measured})
    (REPORT/'BAO_CAO_THUC_NGHIEM.md').write_text('\n'.join(lines),encoding='utf-8')
    plotted = pd.DataFrame(measured).T.sort_values('rmse_log')
    fig,ax = plt.subplots(figsize=(8,4.8),layout='constrained')
    ax.barh([DISPLAY[key].replace('đóng băng','frozen') for key in plotted.index],plotted.rmse_log,color='#23538d')
    ax.invert_yaxis()
    ax.set_xlabel('Mean test RMSE on natural log price')
    ax.set_title('Hanoi listing-price benchmark')
    fig.savefig(REPORT/'text_benchmark.png',dpi=180)
    plt.close(fig)
    print(f'Report built with {len(measured)} random models and {len(missing)} outstanding experiment entries',flush=True)


if __name__=='__main__':
    generate()
