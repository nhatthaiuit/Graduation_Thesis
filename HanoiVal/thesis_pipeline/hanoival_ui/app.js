import {api,load} from './api.js';
import {errorBox,icon} from './ui.js';
import {valuationPage,explainPage} from './valuation.js';
import {aboutPage,modelsPage,overview,researchPage} from './research.js';
import {dataPage} from './market.js';

const routes={overview:['Tổng quan','grid'],valuation:['Ước tính giá','home'],market:['Phân tích thị trường','chart'],models:['So sánh mô hình','bars'],explain:['Giải thích AI','spark'],dataset:['Khám phá dữ liệu','database'],research:['Thực nghiệm','flask'],about:['Về dự án','info']};
const sidebar=document.querySelector('#sidebar'), root=document.querySelector('#main');
const menu=document.querySelector('#menu'), theme=document.querySelector('#theme'), toast=document.querySelector('#toast');
const mobile=matchMedia('(max-width: 820px)');
let version=0, messageTimer;
function notify(text){clearTimeout(messageTimer);toast.textContent=text;toast.classList.add('show');messageTimer=setTimeout(()=>toast.classList.remove('show'),4200);}
function readTheme(){return localStorage.getItem('hanoival-theme')??(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');}
function setTheme(value){document.documentElement.dataset.theme=value;theme.innerHTML=icon(value==='dark'?'sun':'moon');theme.title=value==='dark'?'Giao diện sáng':'Giao diện tối';}
setTheme(readTheme());theme.onclick=()=>{const value=document.documentElement.dataset.theme==='dark'?'light':'dark';localStorage.setItem('hanoival-theme',value);setTheme(value);};
menu.innerHTML=icon('menu');menu.onclick=()=>{const mode=mobile.matches?'nav-open':'nav-collapsed';const active=document.body.classList.toggle(mode);menu.setAttribute('aria-expanded',String(mobile.matches?active:!active));};
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&document.body.classList.contains('nav-open')){document.body.classList.remove('nav-open');menu.setAttribute('aria-expanded','false');menu.focus();}});
function nav(current){
 sidebar.innerHTML=`<a class="brand" href="#overview"><span class="mark">${icon('logo')}</span><span><strong>HanoiVal<span class="brand-ai"> AI</span></strong><small>Property intelligence</small></span></a><nav>${Object.entries(routes).map(([key,[text,glyph]])=>`<a href="#${key}" title="${text}" ${key===current?'aria-current="page"':''}>${icon(glyph)}<span>${text}</span></a>`).join('')}</nav><div class="rail-footer"><i></i><span>Prototype nghiên cứu</span></div>`;
}
async function status(){const node=document.querySelector('#connection');try{const s=await api('status');node.textContent=s.text_ready?'PhoBERT đã nạp':s.busy?'Đang xử lý':'Máy chủ sẵn sàng';node.className='connection online';}catch{node.textContent='Mất kết nối';node.className='connection offline';}}
async function render(){
 clearTimeout(messageTimer);toast.classList.remove('show');
 const id=++version,alive=()=>id===version;
 const hash=location.hash.slice(1),key=Object.hasOwn(routes,hash)?hash:'overview';
 nav(key);document.querySelector('#crumb').textContent=routes[key][0];document.title=`${routes[key][0]} · HanoiVal AI`;
 document.body.classList.remove('nav-open');menu.setAttribute('aria-expanded',String(!mobile.matches&&!document.body.classList.contains('nav-collapsed')));
 root.innerHTML='<div class="skeleton panel" role="status"><span></span><span></span><span></span></div>';
 window.scrollTo(0,0);
 try{
  if(key==='valuation'){await valuationPage(root,notify,alive);return;}
  if(key==='about'){root.innerHTML=aboutPage();return;}
  const data=await load('research');if(!alive())return;
  if(key==='overview'){const summary=await load('analytics');if(alive())overview(root,data,summary);}
  if(key==='market'||key==='dataset')await dataPage(root,data,alive,key==='dataset');
  if(key==='models')modelsPage(root,data);
  if(key==='explain')root.innerHTML=explainPage(data);
  if(key==='research')root.innerHTML=researchPage(data);
 }catch(e){if(alive()){root.innerHTML=errorBox(e)+'<button class="secondary" id="retry">Thử lại</button>';root.querySelector('#retry').onclick=render;}}
}
window.addEventListener('hashchange',()=>{render();root.focus({preventScroll:true});});
render();status();setInterval(()=>{if(!document.hidden)status();},5000);
