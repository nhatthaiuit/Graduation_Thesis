const cache=new Map();
export async function api(path,{body,signal,method=body===undefined?'GET':'POST'}={}){
 let response;
 try{response=await fetch(`/api/${path}`,{method,signal,headers:body===undefined?{}:{'Content-Type':'application/json'},body:body===undefined?undefined:JSON.stringify(body)});}
 catch(error){if(error.name==='AbortError')throw error;throw new Error('Không kết nối được máy chủ HanoiVal AI. Kiểm tra terminal đang chạy.');}
 const data=await response.json().catch(()=>null);
 if(!response.ok || !data)throw new Error(data?.error??`Máy chủ trả về lỗi HTTP ${response.status}.`);
 return data;
}
export function load(key){if(!cache.has(key)){cache.set(key,api(key).catch(e=>{cache.delete(key);throw e;}));}return cache.get(key);}
