"""Reproducible masking and an itemized review of the supplied audit sample."""
import re
import unicodedata
from pathlib import Path
import pandas as pd
from common import ROOT, read_repository_splits, save_json

OUTPUT = ROOT/'thesis_pipeline/results/text_audit'
VARIANTS = ['raw', 'numeric', 'price_area', 'full']
NUMBER = r'\d+(?:[.,]\d+)*'
MONEY = r'(?:tỷ|tỉ|ty|triệu|trieu|tr|tỏi|đồng|vnđ|vnd|usd|k)'
AMOUNT = rf'(?:{NUMBER}\s*[-–]\s*{NUMBER}|{NUMBER}\s*[.,]?\s*[xX]+|{NUMBER})'
AREA = r'(?:m\s*(?:\^?\s*2|²)|mét\s*vuông|m2|ha)'
RULES = {
    'UNIT_PRICE': re.compile(rf'(?<!\w){AMOUNT}\s*{MONEY}\s*(?:/|mỗi|trên)\s*(?:{AREA}|m\b)', re.I),
    'PRICE': re.compile(rf'(?<!\w){AMOUNT}\s*{MONEY}(?:\s*\d{{1,3}})?(?!\w)', re.I),
    'AREA': re.compile(rf'(?<!\w){NUMBER}\s*{AREA}(?!\w)|\b(?:diện tích|dt)\s*:?\s*{NUMBER}\s*m(?!\w)', re.I),
    'CONTACT': re.compile(r'(?<!\w)(?:(?:\+?84|0)(?:[ .-]*[\d*xX]){8,10})(?!\w)|[\w.+-]+@[\w.-]+\.[a-z]{2,}', re.I),
    'ADDRESS': re.compile(r'\b(?:số nhà|địa chỉ|ngõ|ngách|hẻm)\s*:?\s*\d+(?:[/.-]\d+)*[a-z]?', re.I),
    'PROMOTION': re.compile(r'\b(?:cắt lỗ|bán gấp|giảm sâu|chiết khấu|khuyến mãi|ngộp bank|giá sốc)\b(?:\s*\d+(?:[.,]\d+)?\s*%)?', re.I),
}
TAGS = ['PRICE','UNIT_PRICE','AREA','PROJECT','ADDRESS','CONTACT','PROMOTION']
ALIASES = {'sđcc':'sổ đỏ chính chủ','sđ':'sổ đỏ','sh':'sổ hồng','hxh':'hẻm xe hơi',
           'pn':'phòng ngủ','wc':'vệ sinh','dt':'diện tích','kđt':'khu đô thị',
           'ccmn':'chung cư mini','mt':'mặt tiền','oto':'ô tô'}
ALIAS = re.compile(r'(?<![^\W\d_])(' + '|'.join(ALIASES) + r')(?!\w)', re.I)


def normalize(value):
    value = unicodedata.normalize('NFC', value)
    return ' '.join(ALIAS.sub(lambda m: ' '+ALIASES[m[0].lower()]+' ', value).split())


def mask(text, categories):
    for label in categories:
        text = RULES[label].sub(f' [{label}] ', text)
    return ' '.join(text.split())


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = pd.concat(read_repository_splits('Text'), ignore_index=True).fillna('')
    raw = source.text_ablation_raw.map(normalize)
    finance = ['UNIT_PRICE','PRICE','AREA']
    result = pd.DataFrame({'id':source.id, 'raw':raw})
    # Broader numeric removal versus targeted price and area removal.
    result['numeric'] = raw.map(lambda value: re.sub(NUMBER, '[NUM]', value))
    result['price_area'] = raw.map(lambda value: mask(value, finance))
    result['full'] = source.text_full_masked.map(normalize).map(
        lambda value: mask(value, ['CONTACT', *finance, 'ADDRESS','PROMOTION']))
    temporary = OUTPUT/'text_variants.csv.tmp'
    result.to_csv(temporary,index=False)
    temporary.replace(OUTPUT/'text_variants.csv')
    stats = []
    for label in TAGS:
        counts = result.full.str.count(re.escape(f'[{label}]'))
        stats.append({'category':label,'listings':int((counts>0).sum()),
                      'listings_pct':100*float((counts>0).mean()),'mean_spans_per_listing':float(counts.mean())})
    pd.DataFrame(stats).to_csv(OUTPUT/'masking_stats.csv', index=False)
    audit = pd.read_csv(ROOT.parents[1]/'Clean/output/leakage_audit.csv', dtype={'id':str}).fillna('')
    if len(audit) < 200 or audit.id.duplicated().any():
        raise ValueError('Expected at least 200 distinct audit listings')
    audit = audit.loc[audit.id.isin(result.id)]
    revised = result.set_index('id').loc[audit.id,'full'].to_numpy()
    records = []
    for row, masked in zip(audit.itertuples(index=False), revised):
        hits = [label for label, rule in RULES.items() if rule.search(row.text_full_masked)]
        records.append({'id':row.id,'rule_flags_before':', '.join(hits),
                        'changed':normalize(row.text_full_masked)!=masked,
                        'rule_flags_after':', '.join(label for label,rule in RULES.items() if rule.search(masked)),
                        'before':row.text_full_masked,'after':masked,'human_review':''})
    pd.DataFrame(records).to_csv(OUTPUT/'audit_200.csv', index=False, encoding='utf-8-sig')
    cue = r'(?i)\bgiá(?: bán)?\s*[:=]?\s*\d+'
    save_json(OUTPUT/'audit_summary.json', {'sample_size':len(audit),
        'original_numeric_price_area_equal_pct':100*float((source.text_ablation_numeric==source.text_ablation_price_area).mean()),
        'revised_numeric_price_area_equal_pct':100*float((result.numeric==result.price_area).mean()),
        'sample_flagged_before':sum(bool(r['rule_flags_before']) for r in records),
        'sample_flagged_after':sum(bool(r['rule_flags_after']) for r in records),
        'sample_changed':sum(r['changed'] for r in records),
        'price_cue_after':sum(bool(re.search(cue,r['after'])) for r in records),
        'audit_method':'automated screening; human labels and project/address coverage are unverified'})
    print('Masking variants and audit review sheet saved', flush=True)


if __name__ == '__main__':
    prepare()
