import {api} from './api.js';
import {bars,empty,errorBox,esc,name,number,options,pageTitle,panel,price,stat,table} from './ui.js';

function filters(data,explorer){
 return `<form class="panel filters" id="filters"><div class="filter-grid"><label>Địa bàn<select name="district"><option value="">Tất cả</option>${options(data.districts)}</select></label><label>Loại nhà<select name="property_type"><option value="">Tất cả</option>${options(data.types)}</select></label>${[['price_min','Giá từ · tỷ ₫'],['price_max','Giá đến · tỷ ₫'],['area_min','Diện tích từ · m²'],['area_max','Diện tích đến · m²']].map(([n,l])=>`<label>${l}<input name="${n}" type="number" min="0" step="any" placeholder="Không giới hạn"></label>`).join('')}${explorer?'<label>Tìm địa bàn hoặc loại nhà<input name="q" type="search" maxlength="80" placeholder="Tìm theo tên"></label><label>Sắp xếp<select name="order"><option value="price_vnd:desc">Giá cao → thấp</option><option value="price_vnd:asc">Giá thấp → cao</option><option value="area:desc">Diện tích lớn → nhỏ</option><option value="district:asc">Địa bàn A → Z</option></select></label>':''}</div><div class="actions"><button type="submit" class="primary">Áp dụng bộ lọc</button><button type="reset" class="secondary">Xóa bộ lọc</button></div></form>`;
}
function marketContent(v){
 if(!v.count)return panel('Không tìm thấy tin đăng','',empty('Bộ lọc hiện tại không có kết quả','Mở rộng khoảng giá, diện tích hoặc chọn địa bàn khác.'));
 const district=bars(v.district.slice(0,12).map(d=>({label:d.district,value:d.median})),price);
 const types=bars(v.types.map(x=>({label:name(x.label),value:x.value})));
 return `<div class="stats three">${stat('Tin phù hợp',number(v.count),'Sau khi áp dụng bộ lọc')}${stat('Giá chào bán trung vị',number(v.median_price,3)+' tỷ ₫','Theo tin đăng trong mẫu lọc')}${stat('Diện tích trung vị',number(v.median_area,1)+' m²','Diện tích ghi trong dữ liệu')}</div><div class="cols">${panel('Phân bố giá chào bán','Số tin theo khoảng giá, tỷ đồng',bars(v.price_hist))}${panel('Phân bố diện tích','Số tin theo khoảng diện tích, m²',bars(v.area_hist))}</div><div class="cols">${panel('Giá trung vị theo địa bàn','Tối đa 12 địa bàn có nhiều tin nhất sau lọc.',district)}${panel('Loại bất động sản','Số tin trong mẫu lọc.',types)}</div>`;
}
function listingContent(v){
 const pages=Math.max(1,Math.ceil(v.total/v.page_size));
 return panel('Danh sách tin đã lọc',`${number(v.total)} tin · Trang ${v.page} / ${pages}`,v.rows.length?table(['Loại nhà','Địa bàn','Diện tích · m²','Phòng ngủ','Giá chào bán'],v.rows.map(r=>[name(r.property_type),r.district,number(r.area,1),number(r.bedrooms),price(r.price_vnd)]))+`<div class="actions pager"><button class="secondary" id="prev" ${v.page<=1?'disabled':''}>Trang trước</button><button class="secondary" id="next" ${v.page>=pages?'disabled':''}>Trang sau</button></div>`:empty('Không tìm thấy tin','Thử thay đổi bộ lọc.'));
}
export async function dataPage(root,data,alive,explorer){
 root.innerHTML=pageTitle(explorer?'Khám phá bộ dữ liệu':'Phân tích tin đăng Hà Nội',explorer?'Lọc và sắp xếp các trường nghiên cứu đã chọn.':'Ảnh chụp dữ liệu lịch sử trong dự án. Số liệu phản ánh tập tin đăng được thu thập.')+filters(data,explorer)+`<div id="filtered" aria-live="polite"></div>${explorer?panel('Cấu trúc bộ dữ liệu','Các trường hiển thị ở trên không bao gồm ID, URL, địa chỉ cụ thể, mô tả hoặc liên hệ.',table(['Tập chia','Số tin'],Object.entries(data.splits).map(([key,value])=>[key,number(value)]))+'<p class="muted">Giá là giá chào bán. Các split dùng nhóm văn bản đã chuẩn hóa. Tính độc lập theo bất động sản chưa được xác nhận.</p>'):''}`;
 const form=root.querySelector('form'), out=root.querySelector('#filtered');
 let ctrl;
 async function refresh(page=1){
  ctrl?.abort();const current=new AbortController();ctrl=current;
  const q=new URLSearchParams(new FormData(form));
  const [sort,dir]=(q.get('order')??'price_vnd:desc').split(':');
  q.set('sort',sort);q.set('dir',dir);q.set('page',page);
  for(const prefix of ['price','area']){
   const lo=q.get(`${prefix}_min`),hi=q.get(`${prefix}_max`);
   if(lo&&hi&&Number(lo)>Number(hi)){out.innerHTML=errorBox(new Error('Giá trị bắt đầu phải nhỏ hơn hoặc bằng giá trị kết thúc.'));return;}
  }
  out.innerHTML='<div class="skeleton panel" role="status"><span></span><span></span><span></span></div>';
  try{const v=await api(`${explorer?'listings':'analytics'}?${q}`,{signal:current.signal});if(!alive()||current.signal.aborted)return;
   out.innerHTML=explorer?listingContent(v):marketContent(v);
   out.querySelector('#prev')?.addEventListener('click',()=>refresh(v.page-1));
   out.querySelector('#next')?.addEventListener('click',()=>refresh(v.page+1));
  }catch(e){if(alive()&&e.name!=='AbortError')out.innerHTML=errorBox(e);}
 }
 form.onsubmit=e=>{e.preventDefault();refresh();};form.onreset=()=>setTimeout(()=>refresh(),0);
 await refresh();
}
