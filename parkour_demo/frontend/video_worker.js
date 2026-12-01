// Decode generated JPEGs away from the player-control and display thread.
let chain=Promise.resolve();
self.onmessage=({data})=>{chain=chain.then(()=>decode(data)).catch(error=>self.postMessage({type:'error',message:error.message,generation:data.generation}));};
async function decode({buffer,generation}){
 const view=new DataView(buffer);
 if(buffer.byteLength<8||view.getUint32(0)!==0x504b5632)throw Error('视频包格式错误');
 const end=8+view.getUint32(4);if(end>buffer.byteLength)throw Error('视频包头不完整');
 const meta=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,8,end-8)));
 if(meta.frame_lengths.length!==4)throw Error('视频帧数不正确');
 let cursor=end;const start=performance.now(),jobs=[];
 for(const length of meta.frame_lengths){if(length<=0||cursor+length>buffer.byteLength)throw Error('视频帧不完整');jobs.push(createImageBitmap(new Blob([new Uint8Array(buffer,cursor,length)],{type:meta.mime||'image/jpeg'})));cursor+=length;}
 const frames=await Promise.all(jobs);let preview=null;
 if(meta.preview_length){if(cursor+meta.preview_length!==buffer.byteLength)throw Error('白模预览不完整');preview=await createImageBitmap(new Blob([new Uint8Array(buffer,cursor,meta.preview_length)],{type:'image/jpeg'}));cursor+=meta.preview_length;}
 else if(meta.metrics?.preview_only){const last=frames.at(-1),w=Math.min(320,last.width);preview=await createImageBitmap(last,{resizeWidth:w,resizeHeight:Math.round(last.height*w/last.width)});}
 if(cursor!==buffer.byteLength){for(const f of frames)f.close();preview?.close();throw Error('视频包长度不正确');}
 self.postMessage({type:'frames',frames,preview,meta,generation,decode_ms:performance.now()-start},preview?[...frames,preview]:frames);
}
