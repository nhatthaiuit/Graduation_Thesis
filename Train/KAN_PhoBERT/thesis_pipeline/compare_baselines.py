"""Build tables, scientific plots and an evidence-based Vietnamese report."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT, EXPERIMENTS, save_json

NAMES={'kan':'KAN','linear':'Linear Regression','lightgbm':'LightGBM','catboost':'CatBoost','xgboost':'XGBoost'}
KEYS=list(NAMES)


def result_path(experiment,model):
    if model=='kan':
        return ROOT/'kan_hanoi/results'/experiment
    return ROOT/'thesis_pipeline/results/baselines'/experiment/model


def build(require_all=False):
    out=ROOT/'thesis_pipeline/report'
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    missing=[]
    for experiment in EXPERIMENTS:
        for model in KEYS:
            path=result_path(experiment,model)/'metrics_by_seed.csv'
            if not path.exists():
                missing.append(f'{experiment}/{model}')
                continue
            rows=pd.read_csv(path)
            expected=5 if experiment=='random' else 1
            if len(rows)!=expected:
                missing.append(f'{experiment}/{model}: expected {expected} seeds')
                continue
            for _,r in rows.iterrows():
                records.append({'experiment':experiment,'model':model,**r.to_dict()})
    if require_all and missing:
        raise RuntimeError('Incomplete: '+', '.join(missing))
    all_runs=pd.DataFrame(records)
    all_runs.to_csv(out/'all_runs.csv',index=False)
    main=all_runs.loc[all_runs.experiment=='random']
    cols=['rmse_log','mae_log','r2_log','rmse_vnd','mae_vnd','r2_vnd','mdape_pct','val_rmse_log']
    summary=main.groupby('model')[cols].agg(['mean','std'])
    summary.columns=[f'{a}_{b}' for a,b in summary.columns]
    summary=summary.sort_values('rmse_log_mean')
    summary.to_csv(out/'benchmark_summary.csv')
    chosen=summary.val_rmse_log_mean.idxmin()
    choice=json.loads((result_path('random',chosen)/'selected_model.json').read_text())
    checkpoint=(result_path('random',chosen)/(f'kan_seed_{choice["seed"]}.pt' if chosen=='kan' else f'model_seed_{choice["seed"]}.joblib'))
    save_json(out/'selected_by_validation.json',{'model':chosen,'seed':choice['seed'],
        'checkpoint_relative_to_project':checkpoint.relative_to(ROOT).as_posix(),
        'selection':'family with lowest mean validation RMSE_log; seed with lowest validation RMSE_log within family',
        'mean_validation_rmse_log':summary.loc[chosen,'val_rmse_log_mean']})
    labels=[NAMES[m] for m in summary.index]
    colors=['#2859a6' if m=='kan' else '#7d91a9' for m in summary.index]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(8.5,4.6),layout='constrained')
    ax.barh(labels,summary.rmse_log_mean,xerr=summary.rmse_log_std.fillna(0),color=colors,capsize=4)
    ax.invert_yaxis()
    ax.set_xlabel('Test RMSE on natural log price (lower is better)')
    ax.set_title('Hanoi tabular benchmark: mean and sample SD over 5 training seeds')
    ax.set_xlim(0,float((summary.rmse_log_mean+summary.rmse_log_std.fillna(0)).max())*1.25)
    for i,r in enumerate(summary.itertuples()):
        ax.text(r.rmse_log_mean+r.rmse_log_std+.006,i,f'{r.rmse_log_mean:.4f}',va='center',fontsize=9)
    fig.savefig(out/'benchmark_rmse.png',dpi=180)
    fig.savefig(out/'benchmark_rmse.svg')
    plt.close(fig)
    geo=all_runs.loc[all_runs.experiment!='random'].pivot(index='model',columns='experiment',values='mdape_pct')
    geo=geo.reindex(index=KEYS,columns=EXPERIMENTS[1:])
    geo.to_csv(out/'generalization_mdape.csv')
    segment_frames=[]
    for model in KEYS:
        folder=result_path('random',model)
        if model=='kan':
            sf=pd.read_csv(folder/'segment_metrics.csv')
        else:
            sf=pd.concat([pd.read_csv(folder/f'segments_seed_{seed}.csv') for seed in [42,52,62,72,82]],ignore_index=True)
        sf['model']=model
        segment_frames.append(sf)
    segments=pd.concat(segment_frames,ignore_index=True)
    segment_summary=segments.groupby(['model','dimension','segment'])[['n','rmse_log','mae_log','rmse_vnd','mae_vnd','mdape_pct']].agg(['mean','std'])
    segment_summary.columns=['_'.join(c) for c in segment_summary.columns]
    segment_summary.to_csv(out/'segment_summary.csv')
    fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
    image=ax.imshow(geo.to_numpy(),cmap='YlOrRd',vmin=0,vmax=max(50,float(np.nanmax(geo.to_numpy()))),aspect='auto')
    ax.set_xticks(range(len(geo.columns)),geo.columns,rotation=18,ha='right')
    ax.set_yticks(range(len(geo.index)),[NAMES[k] for k in geo.index])
    ax.set_title('Unseen time/geography: test MdAPE (%) - fixed seed 42')
    for i in range(len(geo.index)):
        for j in range(len(geo.columns)):
            value=geo.iloc[i,j]
            if pd.notna(value):
                ax.text(j,i,f'{value:.1f}',ha='center',va='center',color='white' if value>image.norm.vmax*.58 else 'black')
    fig.colorbar(image,ax=ax,label='MdAPE (%)')
    fig.savefig(out/'generalization_mdape.png',dpi=180)
    fig.savefig(out/'generalization_mdape.svg')
    plt.close(fig)
    lines=['# So sánh KAN và các baseline dữ liệu bảng','',
        'Đã chạy Linear Regression, LightGBM, CatBoost, XGBoost trên cùng ID chia tập đã dùng cho KAN. Chưa chạy PhoBERT hoặc mô hình đa phương thức trong giai đoạn này.','',
        '## Thiết lập so sánh','',
        '- 26.508 tin sau lọc gần trùng. Benchmark random: 21.205 train / 2.651 validation / 2.652 test.',
        '- 5 seed khởi tạo/huấn luyện: 42, 52, 62, 72, 82; giữ cố định tập chia seed 42. Mean/std thể hiện biến thiên huấn luyện, không phải biến thiên giữa 5 tập dữ liệu độc lập.',
        '- Mục tiêu ln(tổng giá rao VND); đổi ngược bằng exp, không hiệu chỉnh smearing.',
        '- 6 biến số và 7 biến danh mục giống thông tin đầu vào KAN. Không dùng ID, cờ từ giá hoặc text.',
        '- Encoder/imputer chỉ fit trên train. Linear Regression dùng log1p + StandardScaler và one-hot; LightGBM/XGBoost dùng số gốc + one-hot; CatBoost dùng số gốc + danh mục native. KAN dùng bộ biến đổi đã lưu từ lần chạy trước.',
        '- Các cây tối đa 2.000 vòng, dừng sớm sau 80 vòng không cải thiện validation. Cấu hình khởi đầu được ghi trong mã và model artifact; chưa phải tìm kiếm siêu tham số toàn diện.',
        '- Linear Regression tất định trên tập chia cố định: lặp 5 seed cho cùng dự đoán là đúng thiết kế; std có thể bằng 0.','',
        '## Kết quả test ngẫu nhiên: trung bình ± sample std','',
        '| Mô hình | RMSE log | MAE log | R² log | MdAPE (%) | MAE (tỷ VND) |',
        '|---|---:|---:|---:|---:|---:|']
    for model,r in summary.iterrows():
        values=[]
        for key,scale,digits in [('rmse_log',1,4),('mae_log',1,4),('r2_log',1,4),('mdape_pct',1,2),('mae_vnd',1e9,3)]:
            values.append(f'{r[key+"_mean"]/scale:.{digits}f} ± {r[key+"_std"]/scale:.{digits}f}')
        lines.append('| '+NAMES[model]+' | '+' | '.join(values)+' |')
    lines+=['','### Sai số trên giá VND','',
        '| Mô hình | RMSE (tỷ VND) | MAE (tỷ VND) | R² VND |',
        '|---|---:|---:|---:|']
    for model,r in summary.iterrows():
        cells=[]
        for key,scale in [('rmse_vnd',1e9),('mae_vnd',1e9),('r2_vnd',1)]:
            cells.append(f'{r[key+"_mean"]/scale:.4f} ± {r[key+"_std"]/scale:.4f}')
        lines.append('| '+NAMES[model]+' | '+' | '.join(cells)+' |')
    lines+=['','![So sánh RMSE](benchmark_rmse.png)','',
        'Các thang đo RMSE/MAE/R² theo VND và log đầy đủ nằm trong benchmark_summary.csv; dự đoán từng tin nằm trong results/baselines.','',
        '## Nhận xét từ số đo','']
    best=summary.index[0]
    best_vnd=summary.rmse_vnd_mean.idxmin()
    best_mdape=summary.mdape_pct_mean.idxmin()
    lines.append(f'Mô hình có RMSE VND trung bình thấp nhất: {NAMES[best_vnd]}; mô hình có MdAPE trung bình thấp nhất: {NAMES[best_mdape]}. Thứ hạng có thể khác nhau vì RMSE VND chịu ảnh hưởng mạnh từ tài sản giá rất cao, còn MdAPE mô tả mức sai số tương đối điển hình.')
    lines.append('')
    kan=float(summary.loc['kan','rmse_log_mean'])
    winner=float(summary.iloc[0].rmse_log_mean)
    if best!='kan':
        lines.append(f'{NAMES[best]} có RMSE log test ngẫu nhiên thấp nhất trong các cấu hình đã chạy: {winner:.4f}, thấp hơn KAN {100*(kan-winner)/kan:.2f}%. Theo RMSE log trên random test, KAN chưa vượt các mô hình boosting đã chạy. Kết luận này chỉ áp dụng cho thang đo, tập test và cấu hình đang xét; cần đọc thêm kết quả địa lý và phân khúc bên dưới.')
    else:
        lines.append(f'KAN có RMSE log test thấp nhất trong các cấu hình đã chạy ({winner:.4f}). Đây là kết quả trên một tập test cố định và các cấu hình ban đầu; chưa phải bằng chứng kiến trúc luôn tốt hơn boosting.')
    lines+=['',f'Mô hình được chọn bằng validation: **{NAMES[chosen]}, seed {choice["seed"]}**. Việc chọn family dựa trên mean validation RMSE; chọn seed trong family theo validation, không dựa điểm test.',
        'Các chênh lệch trên là so sánh mô tả. Chưa thực hiện kiểm định ý nghĩa thống kê hoặc kết luận ưu thế tổng quát.','',
        '## Kiểm định thời gian và địa lý','',
        'Các mô hình bổ sung được huấn luyện lại riêng từng kịch bản với seed 42, dùng đúng manifest KAN tương ứng. Bảng dưới là MdAPE test (%).','',
        '| Mô hình | Temporal | Central | Near central | New urban | Suburban |',
        '|---|---:|---:|---:|---:|---:|']
    for model,r in geo.iterrows():
        lines.append('| '+NAMES[model]+' | '+' | '.join('Chưa chạy' if pd.isna(v) else f'{v:.2f}' for v in r)+' |')
    complete_geo=geo.dropna(axis=1)
    kan_best=[c for c in complete_geo.columns if complete_geo[c].idxmin()=='kan']
    if kan_best:
        lines+=['', 'Theo MdAPE trên các kịch bản đã hoàn tất, KAN thấp nhất ở: '+', '.join(kan_best)+'. Vì vậy, thứ hạng trên random test chưa mô tả hết khả năng khái quát. Đây là nhận xét mô tả trên các holdout cố định, không thay thế kiểm định thống kê hoặc dùng để chọn lại checkpoint.']
    if len(complete_geo.columns):
        best_per_region=complete_geo.min(axis=0)
        hardest=best_per_region.idxmax()
        lines+=['', f'Kịch bản khó nhất theo MdAPE của mô hình tốt nhất trong từng kịch bản là {hardest}: ngay mô hình thấp nhất vẫn có MdAPE {best_per_region[hardest]:.2f}%. Thứ hạng tốt trong bảng không đồng nghĩa sai số đủ thấp để sử dụng thực tế ở vùng chưa được đại diện trong train.']
    lines+=['','![Kiểm định ngoài phân phối](generalization_mdape.png)','',
        'Temporal chỉ có 158 mẫu test sau lọc; không suy rộng thành dự báo nhiều năm. Các vùng chưa xuất hiện trong train có thể chứa danh mục vị trí chưa thấy. Số mẫu và mọi thang đo được ghi trong all_runs.csv và run_config.json từng thí nghiệm. MdAPE là sai số tương đối và có thể vượt 100% khi mô hình ước lượng cao hơn giá thực tế nhiều lần.','',
        '## Sai số theo phân khúc giá trên random test','',
        'Luxury được xác định bằng Q3 + 3×IQR giá train, riêng theo property_type. Không dùng cờ luxury có sẵn làm đặc trưng. Bảng là MdAPE trung bình qua 5 seed.','',
        '| Mô hình | Luxury MdAPE (%) | Số tin luxury | Non-luxury MdAPE (%) | Số tin non-luxury |',
        '|---|---:|---:|---:|---:|']
    for model in KEYS:
        luxury=segment_summary.loc[(model,'price_segment','luxury')]
        rest=segment_summary.loc[(model,'price_segment','non_luxury')]
        lines.append(f'| {NAMES[model]} | {luxury.mdape_pct_mean:.2f} | {int(luxury.n_mean)} | {rest.mdape_pct_mean:.2f} | {int(rest.n_mean)} |')
    lines+=['','Chi tiết theo loại nhà, quận, vùng và phân khúc nằm trong segment_summary.csv; luôn đọc cùng số mẫu, đặc biệt các quận có ít tin test.','',
        '## Kiểm tra và giới hạn','',
        '- Tất cả mô hình dùng nguyên ID tập chia; lưu SHA-256 manifest cho từng baseline. Không ghi đè kết quả KAN.',
        '- Mỗi mô hình lưu bộ tiền xử lý và trọng số để dự đoán dữ liệu mới không cần giá thật.',
        '- Nguồn CSV đã được điền khuyết trước khi bàn giao. Không có raw numeric để xác minh hoặc sửa hồi tố việc tiền xử lý trước chia tập; chưa chứng nhận toàn bộ chuỗi thu thập/làm sạch không rò rỉ.',
        '- Cờ gần trùng và hash nguyên văn chưa đảm bảo tách hoàn toàn theo căn nhà thực tế.',
        '- Chưa có PhoBERT, ablation text hoặc SHAP trong giai đoạn baseline này; chưa kiểm định giả thuyết H1/H3.',
        '- Không dùng kết quả test để chọn siêu tham số hoặc chọn checkpoint. Cần quy định validation/budget tìm kiếm trước khi thực hiện vòng tuning tiếp theo.','',
        '## Nguồn phương pháp và API','',
        '- ThesisProposal_DucThai.pdf: Baseline Model Development; Validation Protocols; Metrics and Statistical Validation.',
        '- Data_Preprocessing_Specification (1).xlsx: 3_Processed_Fields.',
        '- [LightGBM LGBMRegressor](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html)',
        '- [CatBoost fit và early stopping](https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_fit)',
        '- [XGBoost Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html)','']
    if missing:
        lines+=['**Còn thiếu:** '+', '.join(missing),'']
    verification_path=ROOT/'thesis_pipeline/verification.json'
    if verification_path.exists():
        qa=json.loads(verification_path.read_text(encoding='utf-8'))
        lines+=['## Trạng thái kiểm tra artifact','',
            f"Kết quả: **{qa['status']}**, {qa['baseline_artifacts']} artifact baseline qua {qa['experiments']} kịch bản. Đã đối chiếu ID/hash tập chia, mọi chỉ số chính bằng sklearn/công thức độc lập, lựa chọn seed theo validation và dự đoán sau khi nạp lại model không có nhãn giá. Tham số estimator dạng JSON nằm cạnh các checkpoint.",'']
    (out/'BAO_CAO_BASELINES.md').write_text('\n'.join(lines),encoding='utf-8')
    print(summary[['rmse_log_mean','rmse_log_std','mdape_pct_mean','val_rmse_log_mean']].to_string(),flush=True)
    print('Report:',out/'BAO_CAO_BASELINES.md',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--require-all',action='store_true')
    args=p.parse_args()
    build(args.require_all)
