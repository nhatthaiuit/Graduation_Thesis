"""Build a Vietnamese report from completed runs, never invented metrics."""
import json
from pathlib import Path
import pandas as pd


def build():
    base = Path(__file__).resolve().parent
    root = base / 'results'
    lines = ['# Báo cáo thực nghiệm KAN Hà Nội', '',
             'Mô hình KAN dữ liệu bảng, dự đoán ln(tổng giá niêm yết VND). Không phải kết quả KAN–PhoBERT.', '',
             '## Dữ liệu và thiết lập', '',
             'Nguồn: proposal PDF, đặc tả Excel, ba CSV trong thư mục thesis. Thiếu Hanoi_Clean_Full.csv; tabular/text có ID khớp một-một.', '']
    audit = json.loads((root/'random/data_audit.json').read_text(encoding='utf-8'))
    config = json.loads((root/'random/run_config.json').read_text(encoding='utf-8'))
    lines += [f"- Ban đầu: {audit['raw_rows']:,} tin; bỏ {audit['near_duplicate_rows']:,} tin đã gắn cờ gần trùng; giữ {audit['retained_rows']:,} tin.",
              f"- Chia ngẫu nhiên theo nhóm nội dung, phân tầng loại nhà: {audit['split_counts']}.",
              f"- Mạng: {config['parameters']:,} tham số; hidden [32, 16], B-spline bậc 3, 8 khoảng lưới cố định.",
              '- 5 seed huấn luyện, cùng tập chia cố định seed 42. Early stopping và chọn checkpoint theo RMSE validation trên log.',
              '- Không dùng giá, log giá, cờ từ giá hoặc ID trong đầu vào; preprocessing fit trên train.',
              '- Toàn bộ condo được đặt floors/frontage/road_width = 0 theo đặc tả. Giá cao hợp lệ vẫn được giữ.', '',
              '## Test ngẫu nhiên: trung bình ± độ lệch chuẩn của 5 seed', '',
              '| Chỉ số | Trung bình | Độ lệch chuẩn |', '|---|---:|---:|']
    summary = pd.read_csv(root/'random/metrics_summary.csv', index_col=0)
    for name in ['rmse_log', 'mae_log', 'r2_log', 'rmse_vnd', 'mae_vnd', 'r2_vnd', 'mdape_pct']:
        r = summary.loc[name]
        fmt = ',.0f' if name.endswith('vnd') and not name.startswith('r2') else '.4f'
        lines.append(f'| {name} | {format(r["mean"], fmt)} | {format(r["std"], fmt)} |')
    baseline = json.loads((root/'random/constant_baseline.json').read_text())
    lines += ['', f"Baseline hằng số bằng median log giá train: RMSE log = {baseline['rmse_log']:.4f}, MdAPE = {baseline['mdape_pct']:.2f}%.",
              'Baseline này chỉ là kiểm tra tham chiếu tối thiểu; chưa có so sánh công bằng với boosting.', '',
              '## Khái quát theo thời gian và địa lý (seed 42)', '',
              '| Kịch bản | Train / val / test | RMSE log | R² log | MAE VND | MdAPE % |',
              '|---|---|---:|---:|---:|---:|']
    for name in ['temporal', 'central', 'near_central', 'new_urban', 'suburban']:
        p = root/name/'metrics_by_seed.csv'
        if not p.exists():
            lines.append(f'| {name} | Chưa hoàn tất | — | — | — | — |')
            continue
        r = pd.read_csv(p).iloc[0]
        a = json.loads((root/name/'data_audit.json').read_text(encoding='utf-8'))['split_counts']
        sizes = ' / '.join(str(a[s]) for s in ['train', 'val', 'test'])
        lines.append(f'| {name} | {sizes} | {r.rmse_log:.4f} | {r.r2_log:.4f} | {r.mae_vnd:,.0f} | {r.mdape_pct:.2f} |')
    if (root/'central/metrics_by_seed.csv').exists():
        central = pd.read_csv(root/'central/metrics_by_seed.csv').iloc[0]
        lines += ['', f"Giữ vùng trung tâm ngoài train/validation cho MdAPE {central.mdape_pct:.2f}%. So với test ngẫu nhiên, đây là bằng chứng mô hình còn hạn chế khi chuyển sang vùng địa lý chưa thấy; không nên dùng điểm random để khẳng định khả năng khái quát toàn thị trường."]
    if (root/'suburban/metrics_by_seed.csv').exists():
        suburban = pd.read_csv(root/'suburban/metrics_by_seed.csv').iloc[0]
        lines += ['', f"Ở holdout ngoại thành, MdAPE = {suburban.mdape_pct:.2f}% và R² trên thang VND = {suburban.r2_vnd:.4f}. R² VND âm cho thấy mô hình còn kém cả dự đoán hằng số bằng trung bình giá test trên thang đo này. Cần cải thiện dữ liệu vị trí và kiểm định lại trước khi dùng cho vùng chưa được đại diện trong train."]
    selection = json.loads((root/'random/selected_model.json').read_text())
    lines += ['', '## Sử dụng và diễn giải', '',
              f"Checkpoint chọn bằng validation: `results/random/{selection['checkpoint']}`. Không chọn mô hình theo điểm test.",
              'Giá dự đoán = exp(log giá dự đoán), không hiệu chỉnh smearing. Giá trong nguồn là giá rao, không phải giá giao dịch.',
              'Sai số VND dễ bị chi phối bởi nhà giá rất cao; đọc cùng MdAPE và bảng phân khúc trong segment_metrics.csv.', '',
              '## Giới hạn cần ghi trong thesis', '',
              '- Dữ liệu đã được điền khuyết trước khi bàn giao, không có raw numeric; chưa thể chứng nhận quy trình tiền xử lý ban đầu độc lập với test.',
              '- Cờ gần trùng và nhóm raw text giống nhau chưa đảm bảo phân tách hoàn toàn theo căn nhà thực tế; thiếu mã nhóm fuzzy/address gốc.',
              '- Chỉ có crawl_week/crawl_month, giả định cùng năm 2026. Kết quả temporal không chứng minh dự báo dài hạn.',
              f"- Hai cột text numeric và price-area giống nhau {audit['numeric_and_price_area_text_identical_fraction']*100:.2f}% số dòng. Masking còn cần kiểm toán thủ công; KAN không nhận text.",
              '- Chưa chạy PhoBERT, fusion, SHAP hay boosting; chưa đủ bằng chứng kết luận các giả thuyết đa phương thức hoặc KAN vượt boosting.',
              '- Siêu tham số KAN độc lập là cấu hình thực nghiệm CPU, khác cấu hình huấn luyện end-to-end KAN–PhoBERT trong proposal.', '',
              'Kiểm tra kỹ thuật: đã kiểm tra partition of unity và gradient B-spline bằng sai phân số, nhóm chia tập không giao nhau, mốc tuần/địa lý, mã unknown và phục hồi preprocessing. Kiểm tra checkpoint/inference riêng được thực hiện khi bàn giao.', '']
    path = base/'BAO_CAO_KAN.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    print(path)


if __name__ == '__main__':
    build()
