// WebGL2 port of the dataset's pk/render.py. Coordinates remain UE centimetres, Z up.
import * as THREE from '/vendor/three.module.js';
const radians=Math.PI/180;
export function rotMatrix(pitch,yaw,roll){
 const p=pitch*radians,y=yaw*radians,r=roll*radians,SP=Math.sin(p),CP=Math.cos(p),SY=Math.sin(y),CY=Math.cos(y),SR=Math.sin(r),CR=Math.cos(r);
 return [CP*CY,CP*SY,SP,SR*SP*CY-CR*SY,SR*SP*SY+CR*CY,-SR*CP,-(CR*SP*CY+SR*SY),CY*SR-CR*SP*SY,CR*CP];
}
const vertex=`precision highp float;
in vec3 position;in vec3 normal;in mat4 instanceMatrix;
in vec3 i_n0;in vec3 i_n1;in vec3 i_n2;in vec2 i_ac;
uniform mat4 modelMatrix,viewMatrix,projectionMatrix;uniform vec3 u_eye;
out vec3 v_n;out vec3 v_world;out float v_w;out float v_d;flat out vec2 v_ac;
void main(){vec3 w=(modelMatrix*instanceMatrix*vec4(position,1.)).xyz;
v_world=w;
v_n=normalize(mat3(modelMatrix)*mat3(i_n0,i_n1,i_n2)*normal);
vec4 c=projectionMatrix*viewMatrix*vec4(w,1.);v_w=c.w;v_d=length(w-u_eye);v_ac=i_ac;gl_Position=c;}`;
const fragment=`precision highp float;
in vec3 v_n;in vec3 v_world;in float v_w;in float v_d;flat in vec2 v_ac;uniform int u_mode;uniform vec4 u_clip,u_clip2;
layout(location=0)out vec4 f_color;layout(location=1)out vec4 f_geo;
void main(){if(dot(v_world,u_clip.xyz)+u_clip.w>0.||dot(v_world,u_clip2.xyz)+u_clip2.w>0.)discard;gl_FragDepth=log2(max(1e-6,1.+v_w))/log2(1.+2000000.);vec3 n=normalize(v_n);f_geo=vec4(n,v_w);
if(u_mode==1){f_color=vec4(v_ac.y/255.,0.,0.,1.);return;}
vec3 l1=normalize(vec3(.55,.35,.75)),l2=normalize(vec3(-.70,.50,.20));
float s=.18+.22*(.6+.4*n.z)+.45*max(dot(n,l1),0.)+.25*max(dot(n,l2),0.);
s*=v_ac.x;s*=1.-.45*smoothstep(3000.,80000.,v_d);vec3 col=vec3(s);
if(abs(v_ac.y-7.)<.5)col=s*vec3(1.15,.92,.36);else if(abs(v_ac.y-8.)<.5)col=s*vec3(.80,.76,.72);
f_color=vec4(clamp(col,0.,1.),1.);}`;
const postVertex=`precision highp float;out vec2 v_uv;
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);v_uv=p;gl_Position=vec4(p*2.-1.,0.,1.);}`;
const postFragment=`precision highp float;in vec2 v_uv;uniform sampler2D u_col,u_geo;uniform vec2 u_px;uniform int u_mode;out vec4 outColor;
void main(){vec3 c=texture(u_col,v_uv).rgb;if(u_mode==1){outColor=vec4(c,1.);return;}vec4 g=texture(u_geo,v_uv);float w=g.w,e=0.;
vec2 offs[4]=vec2[](vec2(u_px.x,0.),vec2(-u_px.x,0.),vec2(0.,u_px.y),vec2(0.,-u_px.y));
for(int i=0;i<4;i++){vec4 q=texture(u_geo,v_uv+offs[i]);float wa=w<=0.?1e9:w,wb=q.w<=0.?1e9:q.w;float dz=abs(wa-wb)/min(wa,wb);float en=(w>0.&&q.w>0.)?1.-clamp(dot(g.xyz,q.xyz),0.,1.):0.;e=max(e,max(smoothstep(.015,.06,dz),smoothstep(.15,.5,en)));}
float near=min(w<=0.?1e9:w,1e9),fade=1.-smoothstep(4000.,25000.,near);c*=1.-.55*e*fade;outColor=vec4(c,1.);}`;

export async function createTrainingRenderer(canvas,width,height){
 const renderer=new THREE.WebGLRenderer({canvas,antialias:false,preserveDrawingBuffer:true});renderer.setPixelRatio(1);renderer.setSize(width,height,false);renderer.setClearColor(0x000000,0);renderer.outputColorSpace=THREE.LinearSRGBColorSpace;
 if(!renderer.extensions.has('EXT_color_buffer_float'))throw Error('当前浏览器不支持训练白模所需的浮点缓冲，请启用硬件加速');
 const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera();camera.matrixAutoUpdate=false;
 const eye=new THREE.Vector3();
 const material=new THREE.RawShaderMaterial({glslVersion:THREE.GLSL3,vertexShader:vertex,fragmentShader:fragment,side:THREE.DoubleSide,uniforms:{u_eye:{value:eye},u_mode:{value:0},u_clip:{value:new THREE.Vector4(0,0,0,0)},u_clip2:{value:new THREE.Vector4(0,0,0,0)}}});
 const courseMaterials=new Set();
 const source=await fetch('/training_meshes.json').then(r=>{if(!r.ok)throw Error('训练白模基础网格加载失败');return r.json();});
 const geometries={};for(const [shape,values]of Object.entries(source)){const geometry=new THREE.BufferGeometry(),data=new THREE.InterleavedBuffer(new Float32Array(values),6);geometry.setAttribute('position',new THREE.InterleavedBufferAttribute(data,3,0));geometry.setAttribute('normal',new THREE.InterleavedBufferAttribute(data,3,3));geometries[shape]=geometry;}
 const target=new THREE.WebGLRenderTarget(width,height,{count:2,depthBuffer:true,stencilBuffer:false,minFilter:THREE.NearestFilter,magFilter:THREE.NearestFilter});target.textures[0].type=THREE.UnsignedByteType;target.textures[1].type=THREE.FloatType;target.textures.forEach(t=>{t.colorSpace=THREE.NoColorSpace;t.generateMipmaps=false;});
 const postMaterial=new THREE.RawShaderMaterial({glslVersion:THREE.GLSL3,vertexShader:postVertex,fragmentShader:postFragment,depthTest:false,depthWrite:false,uniforms:{u_col:{value:target.textures[0]},u_geo:{value:target.textures[1]},u_px:{value:new THREE.Vector2(1/width,1/height)},u_mode:{value:0}}});
 const postScene=new THREE.Scene(),postGeometry=new THREE.BufferGeometry();postGeometry.setAttribute('position',new THREE.Float32BufferAttribute([-1,-1,0,3,-1,0,-1,3,0],3));const quad=new THREE.Mesh(postGeometry,postMaterial);quad.frustumCulled=false;postScene.add(quad);
 const matrix=new THREE.Matrix4();
 function batch(shape,count,dynamic=false){const geometry=geometries[shape].clone();for(const name of ['i_n0','i_n1','i_n2'])geometry.setAttribute(name,new THREE.InstancedBufferAttribute(new Float32Array(count*3),3));geometry.setAttribute('i_ac',new THREE.InstancedBufferAttribute(new Float32Array(count*2),2));const mesh=new THREE.InstancedMesh(geometry,material,count);mesh.frustumCulled=false;if(dynamic){mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);for(const name of ['i_n0','i_n1','i_n2','i_ac'])geometry.attributes[name].setUsage(THREE.DynamicDrawUsage);}return mesh;}
 function axes(mesh,i,c,a0,a1,a2,albedo,cls){matrix.set(a0[0],a1[0],a2[0],c[0],a0[1],a1[1],a2[1],c[1],a0[2],a1[2],a2[2],c[2],0,0,0,1);mesh.setMatrixAt(i,matrix);for(const [name,axis]of [['i_n0',a0],['i_n1',a1],['i_n2',a2]]){const sq=axis[0]**2+axis[1]**2+axis[2]**2;mesh.geometry.attributes[name].setXYZ(i,axis[0]/sq,axis[1]/sq,axis[2]/sq);}mesh.geometry.attributes.i_ac.setXY(i,albedo,cls);}
 function pose(mesh,i,p,albedo=.85){const r=rotMatrix(p[7],p[8],p[9]);axes(mesh,i,p.slice(1,4),[r[0]*p[4],r[1]*p[4],r[2]*p[4]],[r[3]*p[5],r[4]*p[5],r[5]*p[5]],[r[6]*p[6],r[7]*p[6],r[8]*p[6]],albedo,p[10]);}
 function dirty(mesh){mesh.instanceMatrix.needsUpdate=true;for(const name of ['i_n0','i_n1','i_n2','i_ac'])mesh.geometry.attributes[name].needsUpdate=true;}
 function buildCourse(data){const root=new THREE.Group(),courseMaterial=material.clone(),skip=new Set(data.dyn.map(e=>e.i)),staticGroups=[new Map(),new Map(),new Map()],dynamicGroups=[[],[],[]];courseMaterial.uniforms.u_eye.value=eye;courseMaterials.add(courseMaterial);
  // Spatial batches let the GPU skip off-screen city blocks without changing any primitives.
  for(let i=0;i<data.primitive_count;i++)if(!skip.has(i)){const p=data.prims.subarray(i*12,i*12+12),key=`${Math.floor(p[1]/2000)},${Math.floor(p[2]/2000)}`,groups=staticGroups[p[0]];if(!groups.has(key))groups.set(key,[]);groups.get(key).push(p);}
  data.dyn.forEach(e=>dynamicGroups[data.prims[e.i*12]].push(e));const staticMeshes=[],dynamicMeshes=[];
  for(let shape=0;shape<3;shape++){for(const values of staticGroups[shape].values()){const mesh=batch(shape,values.length);values.forEach((p,i)=>pose(mesh,i,p));dirty(mesh);mesh.computeBoundingSphere();mesh.frustumCulled=true;root.add(mesh);staticMeshes.push(mesh);}if(dynamicGroups[shape].length){const mesh=batch(shape,dynamicGroups[shape].length,true);root.add(mesh);dynamicMeshes.push({mesh,entries:dynamicGroups[shape]});}}
  const bodyCylinder=batch(1,data.capsules.length,true),bodySphere=batch(2,data.capsules.length*2,true);root.add(bodyCylinder,bodySphere);scene.add(root);
  root.traverse(o=>{if(o.isInstancedMesh)o.material=courseMaterial;});
  return {data,root,staticMeshes,dynamicMeshes,bodyCylinder,bodySphere,material:courseMaterial,dispose(){scene.remove(root);root.traverse(o=>{if(o.isInstancedMesh){o.dispose();o.geometry.dispose();}});courseMaterials.delete(courseMaterial);courseMaterial.dispose();}};
 }
 function body(course,joints){const {bodyCylinder:cyl,bodySphere:sph}=course;let k=0;
  for(const [ja,jb,r]of course.data.capsules){const a=joints.subarray(ja*3,ja*3+3),b=joints.subarray(jb*3,jb*3+3),z=new THREE.Vector3(b[0]-a[0],b[1]-a[1],b[2]-a[2]),len=z.length();z.divideScalar(Math.max(len,1e-6));const x=new THREE.Vector3().crossVectors(z,Math.abs(z.z)<.9?new THREE.Vector3(0,0,1):new THREE.Vector3(1,0,0)).normalize(),y=new THREE.Vector3().crossVectors(z,x);axes(cyl,k,[(a[0]+b[0])/2,(a[1]+b[1])/2,(a[2]+b[2])/2],x.multiplyScalar(2*r).toArray(),y.multiplyScalar(2*r).toArray(),z.multiplyScalar(len).toArray(),1,10);for(const [n,point]of [[k*2,a],[k*2+1,b]])axes(sph,n,point,[2*r,0,0],[0,2*r,0],[0,0,2*r],1,10);k++;}
  dirty(cyl);dirty(sph);
 }
 function setCamera(cam){const r=rotMatrix(cam[3],cam[4],cam[5]);camera.matrix.set(r[3],r[6],-r[0],cam[0],r[4],r[7],-r[1],cam[1],r[5],r[8],-r[2],cam[2],0,0,0,1);camera.matrixWorld.copy(camera.matrix);camera.matrixWorldInverse.copy(camera.matrix).invert();camera.matrixWorldNeedsUpdate=false;eye.set(cam[0],cam[1],cam[2]);
  // Training fits 1280x704 into the model rectangle with an exact centre crop.
  const aspect=width/height,sourceAspect=1280/704,th=Math.tan(cam[6]*radians/2)*Math.min(1,aspect/sourceAspect),tv=th/aspect,near=2,far=2e6;camera.projectionMatrix.set(1/th,0,0,0,0,1/tv,0,0,0,0,-(far+near)/(far-near),-2*far*near/(far-near),0,0,-1,0);camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
 }
 function render(cam,mode='shade'){setCamera(cam);const value=mode==='ids'?1:0;postMaterial.uniforms.u_mode.value=value;for(const m of courseMaterials)m.uniforms.u_mode.value=value;renderer.setRenderTarget(target);renderer.clear();renderer.render(scene,camera);renderer.setRenderTarget(null);renderer.render(postScene,camera);}
 function resize(w,h){width=w;height=h;renderer.setSize(w,h,false);target.setSize(w,h);postMaterial.uniforms.u_px.value.set(1/w,1/h);}
 return {renderer,scene,camera,buildCourse,body,pose,dirty,render,resize};
}
