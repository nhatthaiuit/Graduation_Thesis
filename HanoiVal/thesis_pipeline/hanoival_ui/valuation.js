import {api,load} from './api.js';
import {bars,empty,errorBox,esc,icon,name,number,options,pageTitle,panel,price} from './ui.js';

export const valuation={input:null,result:null,busy:false,warming:false,error:null};
const groups=[['Vị trí & loại hình',['property_type','district','ward']],['Diện tích & kết cấu',['area','bedrooms','toilets','floors','street_frontage','road_width']],['Pháp lý & tiện ích',['legal','interior','house_direction','balcony']]];
const units={area:'m²',street_frontage:'m',road_width:'m'};
export const parity='Nhánh văn bản chỉ dùng mô tả. Văn bản huấn luyện được chuẩn bị từ tiêu đề và mô tả, nên hai đường có thể cho kết quả khác nhau.';
export function explanation(result){return bars(result.shap.map(([key,value])=>({label:name(key),value})),v=>(v>0?'+':'')+number(v,3),{signed:true});}

function resultView(){
 const r=valuation.result;
 if(valuation.busy)return `<div class="skeleton" role="status"><span></span><span></span><span></span></div><p class="muted">Đang chờ kết quả từ mô hình. Lượt văn bản đầu có thể lâu hơn do nạp PhoBERT.</p>`;
 if(!r)return empty('Chưa có kết quả','Nhập thông tin hoặc tải một mẫu, sau đó chọn Ước tính giá.');
 const gap=r.hybrid_vnd==null?null:r.hybrid_vnd-r.xgboost_vnd;
 const input=valuation.lastInput;
 return `<div class="estimate"><span>XGBoost · Dữ liệu có cấu trúc</span><strong>${price(r.xgboost_vnd)}</strong><small>${number(r.xgboost_vnd)} VND</small></div>
 ${gap==null?'':`<div class="estimate hybrid"><span>${esc(name(r.hybrid_model))} · Kết hợp mô tả</span><strong>${price(r.hybrid_vnd)}</strong><small>${number(r.hybrid_vnd)} VND</small></div><div class="delta"><span>Chênh lệch tuyệt đối</span><strong>${price(Math.abs(gap))}</strong><small>Kết hợp ${gap>=0?'cao':'thấp'} hơn XGBoost ${number(Math.abs(gap)/r.xgboost_vnd*100,2)}%</small></div>`}
 <div class="result-meta">${esc(name(input.property_type))} · ${esc(input.district)} · ${number(input.area,1)} m²</div>
 <p class="muted">Giá chào bán ước tính. Mức chênh phản ánh hai dự đoán riêng, chưa phải khoảng bất định.</p><a class="text-link" href="#explain">Xem TreeSHAP ${icon('arrow')}</a>`;
}

export async function valuationPage(root,notify,alive){
 const setup=await load('setup');
 if(!alive())return;
 const v=valuation;
 v.input??={...setup.defaults,description:''};
 const field=(key)=>`<label>${esc(name(key))}${setup.numeric.includes(key)?`<div class="input-unit"><input name="${key}" required type="number" min="${key==='area'?'.01':'0'}" max="1000000" step="any" value="${esc(v.input[key])}">${units[key]?`<span>${units[key]}</span>`:''}</div>`:`<select name="${key}" required>${options(setup.categories[key],v.input[key])}</select>`}</label>`;
 root.innerHTML=pageTitle('Ước tính giá chào bán','So sánh mô hình theo cùng thông tin bất động sản.')+`<div class="valuation-layout"><section class="panel"><div class="panel-title"><h2>Thông tin bất động sản</h2><p>Chọn một bộ mẫu để bắt đầu nhanh.</p></div><div class="actions samples"><button class="secondary" data-sample="structured_only">Mẫu có cấu trúc</button><button class="secondary" data-sample="with_text">Mẫu kèm mô tả</button><button class="quiet" id="reset">Đặt lại</button></div><form id="valuation-form">${groups.map(([title,keys])=>`<fieldset><legend>${title}</legend><div class="fields">${keys.map(field).join('')}</div></fieldset>`).join('')}<fieldset><legend>Mô tả tiếng Việt <span class="muted">· Tùy chọn</span></legend><label><span class="sr-only">Mô tả bất động sản</span><textarea name="description" rows="5" maxlength="2500" ${setup.hybrid_available?'':'disabled'} placeholder="Ví dụ: Có ban công, phòng khách thoáng…">${esc(v.input.description)}</textarea></label><div class="description-meta"><span>Hãy bỏ giá, địa chỉ cụ thể và thông tin liên hệ.</span><span id="counter"></span></div><p class="muted">${parity}</p></fieldset><div id="valuation-error"></div><div class="actions"><button class="primary" type="submit" id="estimate">${icon('spark')} Ước tính giá</button><button type="button" class="secondary" id="warm" ${setup.hybrid_available?'':'disabled'}>Nạp PhoBERT trước</button></div></form></section><div class="stack"><section class="panel result-panel"><div class="panel-title"><h2>Kết quả dự đoán</h2><p>Giữ riêng giá ước tính của từng mô hình.</p></div><div id="result" aria-live="polite"></div></section><section class="panel subtle"><strong>Giới hạn sử dụng</strong><p>Ứng dụng nghiên cứu dự đoán giá chào bán tại Hà Nội. Sai số có thể tăng khi địa bàn hoặc loại nhà khác dữ liệu huấn luyện, đặc biệt ở vùng ngoại vi.</p></section></div></div>`;
 const form=root.querySelector('form'), desc=form.elements.description;
 const save=()=>{v.input={...Object.fromEntries(new FormData(form)),description:desc.value};root.querySelector('#counter').textContent=`${number(desc.value.length)} / 2.500`;};
 const update=()=>{if(!alive())return;root.querySelector('#result').innerHTML=resultView();root.querySelector('#valuation-error').innerHTML=v.error?errorBox(v.error):'';root.querySelector('#estimate').disabled=v.busy||v.warming;const warm=root.querySelector('#warm');warm.disabled=v.busy||v.warming||!setup.hybrid_available;warm.textContent=v.warming?'Đang nạp PhoBERT…':'Nạp PhoBERT trước';};
 const assign=(input)=>{for(const [key,value] of Object.entries(input)){const control=form.elements.namedItem(key);if(control){if(control.tagName==='SELECT' && ![...control.options].some(o=>o.value===String(value)))control.add(new Option(name(value),value));control.value=value;}}save();};
 for(const button of root.querySelectorAll('[data-sample]'))button.onclick=()=>{assign(setup.demo[button.dataset.sample]);notify('Đã tải bộ thông tin mẫu.');};
 root.querySelector('#reset').onclick=()=>{assign({...setup.defaults,description:''});v.error=null;v.result=null;update();};
 form.addEventListener('input',save);
 root.querySelector('#warm').onclick=async()=>{v.warming=true;v.error=null;update();try{await api('warmup',{method:'POST'});notify('PhoBERT và bộ tách từ đã nạp.');}catch(e){v.error=e;}finally{v.warming=false;update();}};
 form.onsubmit=async(e)=>{e.preventDefault();save();const input={...v.input};v.busy=true;v.error=null;update();try{v.result=await api('predict',{body:input});v.lastInput=input;notify('Đã nhận kết quả dự đoán.');}catch(error){v.error=error;}finally{v.busy=false;update();if(alive()&&!v.error&&matchMedia('(max-width: 820px)').matches)root.querySelector('.result-panel').scrollIntoView({block:'start'});}};
 assign(v.input);update();
}

export function explainPage(data){
 const local=valuation.result;
 return pageTitle('Mô hình dùng đặc trưng nào?','TreeSHAP cho XGBoost trên thang log giá chào bán.')+`<div class="cols">${panel('Giải thích một dự đoán',local?`Giá XGBoost ${price(local.xgboost_vnd)} · giá trị gốc trên log ${number(local.base_log,3)}`:'Dùng kết quả gần nhất trong phiên.',local?explanation(local):empty('Chưa có lượt dự đoán','Mở trang định giá và chạy một mẫu.')+'<a class="text-link" href="#valuation">Đi tới định giá →</a>')}${panel('Mức đóng góp tổng hợp','Trung bình |SHAP| trên mẫu đánh giá đã lưu.',bars(data.importance.map(x=>({label:name(x.feature),value:x.mean_abs_shap_log})),v=>number(v,3)))}</div><div class="alert">Giá trị dương làm tăng dự đoán log, giá trị âm làm giảm. Attribution mô tả hành vi mô hình, không cho biết tác động nhân quả. Trang này giải thích XGBoost.</div>`;
}
