// Lightweight controller view: geometry stays on the server GPU, controls stay here.
export function createPoseView(canvas,width,height){
 const vector=()=>({values:[0,0,0,0],set(...values){this.values=values;},toArray(){return this.values.slice();}});
 function resize(w,h){canvas.width=w;canvas.height=h;}
 resize(width,height);
 return {remote:true,renderer:null,scene:null,camera:null,resize,
  buildCourse(data){return {data,root:{visible:false,rotation:{z:0},position:{set(){}},updateMatrixWorld(){}},material:{uniforms:{u_clip:{value:vector()},u_clip2:{value:vector()}}},dynamicMeshes:[{entries:data.dyn,mesh:{count:0}}],bodyCylinder:{visible:true},bodySphere:{visible:true},dispose(){}};},
  body(){},pose(){},dirty(){},render(){}};
}
