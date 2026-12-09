const paths = {
 grid:'<rect x="3" y="3" width="7" height="7" rx="1.4"/><rect x="14" y="3" width="7" height="7" rx="1.4"/><rect x="3" y="14" width="7" height="7" rx="1.4"/><rect x="14" y="14" width="7" height="7" rx="1.4"/>',
 home:'<path d="m3 10 9-7 9 7v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><path d="M9 21v-7h6v7"/>',
 chart:'<path d="M3 3v18h18M7 15l5-5 4 3 5-7"/>',
 bars:'<path d="M4 20h16M7 16V9m5 7V4m5 12v-5"/>',
 spark:'<path d="m12 3 2.4 6.6L21 12l-6.6 2.4L12 21l-2.4-6.6L3 12l6.6-2.4z"/>',
 database:'<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v7c0 4 16 4 16 0V5M4 12v7c0 4 16 4 16 0v-7"/>',
 flask:'<path d="M9 3h6m-5 0v7l-6 8a2 2 0 0 0 2 3h12a2 2 0 0 0 2-3l-6-8V3M8 15h8"/>',
 info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h.01"/>',
 menu:'<path d="M4 6h16M4 12h16M4 18h16"/>',
 moon:'<path d="M20.9 13.4A9 9 0 0 1 10.6 3.1a9 9 0 1 0 10.3 10.3Z"/>',
 sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M19 5l-1.5 1.5m-11 11L5 19"/>',
 arrow:'<path d="M4 12h15m-6-6 6 6-6 6"/>',
 pin:'<path d="M20 10c0 5-8 11-8 11S4 15 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="2.5"/>',
 logo:'<path d="M3 20h18M5 20V8l5-4v16m0-9 4-3v12m0-6 5-3v9M7 10h1m-1 4h1m4 0h1m4 2h1"/>'
};
export const icon=(name)=>`<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[name]??''}</svg>`;
export const esc=(value)=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export const number=(v,d=0)=>v==null?'—':new Intl.NumberFormat('vi-VN',{maximumFractionDigits:d,minimumFractionDigits:d}).format(v);
export const price=(v)=>number(v/1e9,3)+' tỷ ₫';
export const names={area:'Diện tích',bedrooms:'Phòng ngủ',toilets:'Phòng vệ sinh',floors:'Số tầng',street_frontage:'Mặt tiền',road_width:'Đường vào',property_type:'Loại nhà',district:'Quận / huyện',ward:'Phường / xã',legal:'Pháp lý',interior:'Nội thất',house_direction:'Hướng nhà',balcony:'Hướng ban công',condo:'Căn hộ',private_house:'Nhà riêng',villa:'Biệt thự',linear:'Hồi quy tuyến tính',xgboost:'XGBoost',lightgbm:'LightGBM',catboost:'CatBoost',kan:'KAN bảng',kan_phobert_full:'KAN–PhoBERT frozen',kan_phobert_finetuned_full:'KAN–PhoBERT fine-tuned',mlp_phobert_matched:'MLP–PhoBERT matched',temporal:'Theo thời gian',central:'Trung tâm',near_central:'Cận trung tâm',new_urban:'Đô thị mới',suburban:'Ngoại vi'};
export const name=(key)=>names[key]??key;
export const pageTitle=(title,description)=>`<div class="page-title"><h1>${title}</h1><p>${description}</p></div>`;
export const stat=(label,value,detail)=>`<div class="stat"><span>${label}</span><strong>${value}</strong><small>${detail}</small></div>`;
export const panel=(title,sub,content,extra='')=>`<section class="panel ${extra}"><div class="panel-title"><h2>${title}</h2>${sub?`<p>${sub}</p>`:''}</div>${content}</section>`;
export const empty=(title,message)=>`<div class="empty"><div>${icon('spark')}</div><strong>${title}</strong><p>${message}</p></div>`;
export const errorBox=(err)=>`<div class="alert error" role="alert">${esc(err.message??err)}</div>`;
export function bars(items,format=(v)=>number(v),{signed=false}={}){
 if(!items.length)return empty('Không có dữ liệu','Thử thay đổi bộ lọc.');
 const max=Math.max(1e-9,...items.map(x=>Math.abs(x.value)));
 return `<div class="bars ${signed?'signed':''}">${items.map(({label,value,tone})=>{
  const percent=(signed?50:100)*Math.abs(value)/max;
  return `<div class="bar-row"><span>${esc(label)}</span><div class="track"><i class="${value<0?'negative':tone?'accent':''}" style="width:${percent}%;left:${signed?(value<0?50-percent:50):0}%"></i></div><strong>${esc(format(value))}</strong></div>`;
 }).join('')}</div>`;
}
export function table(headers,rows){return `<div class="table-wrap" tabindex="0"><table><thead><tr>${headers.map(x=>`<th scope="col">${esc(x)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(x=>`<td>${esc(x)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;}
export const options=(values,selected='')=>values.map(v=>`<option value="${esc(v)}" ${String(v)===String(selected)?'selected':''}>${esc(name(v))}</option>`).join('');
