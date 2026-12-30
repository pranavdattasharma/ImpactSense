// Both model exports use numeric <= splits. Missing RMS uses the trained forest.
function rmsMean(buffer,features) {
  const data=new DataView(buffer), input=features.map(Math.fround)
  let offset=0,sum=0,count=0
  while(offset<buffer.byteLength){
    const length=data.getUint32(offset,true)
    offset+=4
    let i=0
    while(i<length){
      const pos=offset+i*16,field=data.getInt32(pos,true),value=data.getFloat64(pos+8,true)
      if(field<0){sum+=value;break}
      i=input[field]<=value?i+1:data.getInt32(pos+4,true)
    }
    offset+=16*length
    count++
  }
  return sum/count
}

function calculate(trees,x){
  let score=0
  for(let t of trees){
    while(Array.isArray(t)) t=x[t[0]]<=t[1]?t[2]:t[3]
    score+=t
  }
  return score
}

function infer(bundle,event,rms){
  const {lat,lon,depth,mag,magType,status}=event
  const x=[lat,lon,depth,mag]
  const category="Magnitude Type_"+(magType||"__MISSING__").toUpperCase()
  x.push(event.rms??rmsMean(rms,x))
  for(const field of bundle.features.slice(5))
    x.push(+(field===category || (field==="Status_Reviewed" && status?.toLowerCase()==="reviewed")))
  const v1=calculate(bundle.v1,x)
  const v2=mag<2.5||mag>8.2||depth< -3.37||depth>670.81?null:calculate(bundle.v2,[mag,depth,lat,lon])
  return {v1,v2}
}

function band(n){
  return n==null?"Outside range":n<4?"Low":n<6?"Moderate":"High"
}
if(typeof module!=="undefined")module.exports={infer,band}
