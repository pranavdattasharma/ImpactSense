"use strict"
const $=id=>document.getElementById(id)
const colors={Low:"#45dfbf",Moderate:"#ffbd56",High:"#ff7089","Outside range":"#a2afc4"}
const put=(parent,tag,text,cls)=>{
  const el=document.createElement(tag);el.textContent=text
  if(cls) el.className=cls
  parent.append(el);return el
}
const number=n=>n==null?"N/A":n.toFixed(3)
const source=()=>$("source").value
const model=()=>$("model").value
const label=()=>model()==="v2"?"V2 shaking":"V1 potential"
const group=e=>band(e[model()])
let all=[],rows=[],chosen=null,layers,map,models,forest,limit=60,stamp="",request=0
const api="https://earthquake.usgs.gov/"
async function read(url,binary=false){
  const res=await fetch(url,{signal:AbortSignal.timeout(28000)})
  if(!res.ok)throw Error("Request failed "+res.status)
  if(!binary)return res.json()
  return new Response(res.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()
}
function setupMap(){
  if(!window.L){$("map").textContent="Map unavailable. Select an event in Records instead.";return}
  map=L.map("map",{preferCanvas:true,worldCopyJump:true,minZoom:1}).setView([10,0],1)
  L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png",{
    maxZoom:18,attribution:'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>'
  }).addTo(map)
  layers=L.layerGroup().addTo(map)
}
function parseCSV(text){
  const lines=[];let quoted=false,field="",row=[]
  for(let i=0;i<=text.length;i++){
    const c=text[i]??"\n"
    if(c==='"'){
      if(quoted&&text[i+1]==='"'){field+='"';i++}else quoted=!quoted
    }else if(!quoted&&(c===","||c==="\n")){
      row.push(field.trim());field=""
      if(c==="\n"){if(row.some(Boolean))lines.push(row);row=[]}
    }else field+=c
  }
  if(quoted||lines.length<2||lines.length>5001)throw Error("Check CSV quoting and include 1–5,000 rows.")
  const head=lines.shift()
  for(const name of ["Latitude","Longitude","Magnitude","Depth","Type","Status","Magnitude Type","Root Mean Square"])
    if(!head.includes(name))throw Error("Missing "+name+". Use the CSV template.")
  return lines.map((data,i)=>{
    const v=key=>data[head.indexOf(key)]
    return {lat:Number(v("Latitude")||NaN),lon:Number(v("Longitude")||NaN),depth:Number(v("Depth")||NaN),
      mag:Number(v("Magnitude")||NaN),magType:v("Magnitude Type"),status:v("Status"),type:v("Type")?.toLowerCase(),
      rms:v("Root Mean Square")?Number(v("Root Mean Square")):null,place:v("Place")||"Row "+(i+1),time:v("UTC")||"—",country:v("Country")}
  })
}
function unpack(data){
  return data.features.map(({properties:p,geometry:g,id})=>{
    const [lon,lat,depth]=g.coordinates
    return {lon,lat,depth,mag:p.mag,magType:p.magType,rms:p.rms,status:p.status,type:p.type,
      place:p.place||id,time:new Date(p.time).toISOString().slice(0,16).replace("T"," ")}
  })
}
async function load(){
  const id=++request,mode=source(),local=mode==="csv",hist=mode==="history",file=$("file").files[0]
  $("dates").hidden=!hist;$("upload").hidden=!local;$("refresh").hidden=local||hist||mode==="sample"
  $("place").value="";$("filter").value="";all=[];chosen=null;stamp="";render()
  $("status").textContent="Loading records and running both models…"
  try{
    if(local&&!file){$("status").textContent="Select a CSV file or download the template.";return}
    if(hist&&$("from").value>$("to").value)throw Error("Choose an end date on or after the start date.")
    if(local&&file.size>4000000)throw Error("Use a CSV smaller than 4 MB.")
    let events,description
    if(local){events=parseCSV(await file.text());description="Local CSV · "+file.name}
    else{
      let data,offline=false
      const query=new URLSearchParams({format:"geojson",starttime:$("from").value,endtime:$("to").value+"T23:59:59.999",
        minmagnitude:$("min").value,eventtype:"earthquake",orderby:"time",limit:"5000"})
      try{
        data=await read(mode==="sample"?"snapshot.json":hist?api+"fdsnws/event/1/query?"+query:api+"earthquakes/feed/v1.0/summary/"+mode+".geojson")
      }catch{
        if(hist)throw Error("USGS history is unavailable. Check the dates or try a shorter window.")
        offline=true;data=await read("snapshot.json")
      }
      events=unpack(data)
      description=(offline?"Feed unavailable · saved sample":mode==="sample"?"Saved USGS sample":hist?"USGS · "+$("from").value+" to "+$("to").value+" · M"+$("min").value+"+":data.metadata.title)
        +" · Generated "+new Date(data.metadata.generated).toISOString().slice(0,16).replace("T"," ")+" UTC"
      if(hist&&events.length===5000)description+=" · Latest 5,000 only"
    }
    if(id!==request)return
    const good=events.filter(e=>e.type==="earthquake"&&Number.isFinite(e.lat)&&Math.abs(e.lat)<=90&&Number.isFinite(e.lon)&&Math.abs(e.lon)<=180&&Number.isFinite(e.depth)&&e.depth>=-20&&e.depth<=1000&&Number.isFinite(e.mag)&&e.mag>=-5&&e.mag<=11)
    if(!models)models=JSON.parse(new TextDecoder().decode(await read("trees.bin",true)))
    if(good.some(e=>!Number.isFinite(e.rms))&&!forest){
      $("status").textContent="Preparing the trained model for missing RMS values…"
      forest=await read("rms.bin",true)
    }
    if(id!==request)return
    good.forEach(e=>{if(!Number.isFinite(e.rms))e.rms=null;Object.assign(e,infer(models,e,forest))})
    all=good;stamp=description+(events.length>good.length?" · "+(events.length-good.length)+" excluded":"")
    $("status").textContent=stamp;render()
  }catch(err){if(id===request)$("status").textContent=err.message+" Try the saved sample or refresh the page."}
}
function geography(){
  const counts=new Map();let missing=0
  for(const e of rows.filter(e=>group(e)==="High")){
    const key=(e.country||e.place.split(",").pop()).toLowerCase().trim().replace(/ region$/,"")
    const name=key==="georgia"?null:models.states.includes(key)?"United States":Object.hasOwn(models.countries,key)?models.countries[key]:null
    if(name)counts.set(name,(counts.get(name)||0)+1);else missing++
  }
  const list=[...counts].sort((a,b)=>b[1]-a[1]).map(([k,n])=>k+" · "+n)
  if(missing)list.push("Unmatched · "+missing)
  return list.length?list:["No High events in this selection."]
}
function render(){
  const key=model(),query=$("place").value.trim().toLowerCase()
  rows=all.filter(e=>e.place.toLowerCase().includes(query)&&(!$("filter").value||group(e)===$("filter").value))
    .sort((a,b)=>(b[key]??-1)-(a[key]??-1))
  if(!rows.includes(chosen))chosen=rows[0]||null
  const counts=Object.fromEntries(Object.keys(colors).map(k=>[k,rows.filter(e=>group(e)===k).length]))
  const depths=rows.map(e=>e.depth).sort((a,b)=>a-b),n=rows.length
  $("metrics").replaceChildren()
  for(const [title,v] of [["Earthquakes",n],["Peak magnitude",n?"M"+Math.max(...rows.map(e=>e.mag)).toFixed(2):"—"],["High · "+label(),counts.High],["Median depth",n?((depths[(n-1)>>1]+depths[n>>1])/2).toFixed(1)+" km":"—"]]){
    put(put($("metrics"),"div",title,"metric"),"b",v)
  }
  $("legend").replaceChildren()
  for(const [k,c] of Object.entries(counts)){
    if(k==="Outside range"&&!c)continue
    const b=put($("legend"),"button","● "+k+" "+c);b.style.color=colors[k]
    b.onclick=()=>{$("filter").value=$("filter").value===k?"":k;render()}
  }
  if(map){
    layers.clearLayers()
    for(const e of [...rows].reverse()){
      const m=L.circleMarker([e.lat,e.lon],{radius:Math.max(4,e.mag*1.65),color:colors[group(e)],weight:1,fillOpacity:.72}).addTo(layers)
      const tip=document.createElement("div");tip.textContent=e.place+" · M"+e.mag+" · "+group(e)+" · "+label()+" "+number(e[key])
      m.bindTooltip(tip).on("click",()=>select(e))
    }
  }
  $("countryTitle").textContent="High events by location · "+label()
  $("countries").replaceChildren();geography().forEach(v=>put($("countries"),"span",v))
  limit=60;detail();table()
}
function why(e){
  return (e.v2==null?"V2 does not estimate events outside M2.5–8.2 or the trained depth range.":band(e.v1)===band(e.v2)?"Both models give the same label, but their numbers have different meanings.":"The labels differ because the models learned different things.")
    +" V1 learned a formula based on size and depth. V2 learned to estimate peak shaking from USGS ShakeMaps using size, depth and location."
    +(e.mag<5.5||e.mag>9.1?" This magnitude is outside V1’s training range, so interpret that score cautiously.":"")
}
function detail(){
  const el=$("selected"),e=chosen;el.replaceChildren();$("save").disabled=!e;$("export").disabled=!rows.length
  if(!e){put(el,"p","No matching records. Check your source or reset the filters.");return}
  put(el,"h3",e.place);put(el,"p",e.time+" · M"+e.mag.toFixed(2)+" · "+e.depth.toFixed(1)+" km deep")
  const box=put(el,"div","","models")
  for(const [key,title] of [["v1","V1 · Potential"],["v2","V2 · Peak MMI"]]){
    const cell=put(box,"div",title)
    put(cell,"b",number(e[key]));put(cell,"strong",band(e[key])).style.color=colors[band(e[key])]
  }
  put(el,"strong","Why these results?");put(el,"p",why(e))
  put(el,"small","MMI means Modified Mercalli Intensity. Neither model confirms physical damage.")
}
function select(e,pan=false){
  chosen=e;detail();table()
  if(pan&&map)map.setView([e.lat,e.lon],4)
  if(pan||innerWidth<940)$("selected").scrollIntoView({block:"center"})
}
function table(){
  $("records").replaceChildren()
  for(const e of rows.slice(0,limit)){
    const tr=put($("records"),"tr","",chosen===e?"active":"")
    put(put(tr,"td",""),"button",e.place).onclick=()=>select(e,true)
    for(const v of [e.time,e.mag,e.depth+" km",number(e.v1),number(e.v2)])put(tr,"td",v)
    put(tr,"td",group(e)).style.color=colors[group(e)]
  }
  $("more").hidden=limit>=rows.length
}
function download(name,body,type){
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([body],{type}));a.download=name;a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),2000)
}
function quote(v){
  const s=String(v??"")
  return '"'+(typeof v==="string"&&/^\s*[=+@-]/.test(s)?"'":"")+s.replaceAll('"','""')+'"'
}
$("export").onclick=()=>download("ImpactSense.csv",[["Place","UTC","Latitude","Longitude","Depth","Magnitude","Type","Magnitude Type","Status","Root Mean Square","V1","V2 MMI","Active model","Band"],
  ...rows.map(e=>[e.place,e.time,e.lat,e.lon,e.depth,e.mag,"Earthquake",e.magType,e.status,e.rms,e.v1,e.v2,label(),group(e)])].map(row=>row.map(quote).join(",")).join("\r\n"),"text/csv")
$("save").onclick=()=>download("ImpactSense.txt",["ImpactSense · Earthquake report",stamp,chosen.place,chosen.time,
  "M"+chosen.mag+" · depth "+chosen.depth+" km · "+chosen.lat+", "+chosen.lon,"V1 potential "+number(chosen.v1)+" · "+band(chosen.v1),"V2 MMI "+number(chosen.v2)+" · "+band(chosen.v2),why(chosen),
  "High events in filtered view · "+label(),...geography(),"These estimates do not establish actual damage."].join("\n"),"text/plain")
function answer(q){
  q=q.toLowerCase()
  if(/how.*use|help|start|tour/.test(q))return "Pick a source, click a marker and compare the two predictions. Choose High to filter the map. Select Report to download a briefing."
  if(!chosen)return "Load a source or reset the filters first."
  if(/countr|locations|where/.test(q))return "High events · "+label()+"\n"+geography().join("\n")+"\nThese are location matches, not confirmed losses."
  if(/strongest|largest|maximum/.test(q)){const e=rows.reduce((a,b)=>a.mag>b.mag?a:b);return e.place+" · M"+e.mag+" · "+e.depth+" km deep."}
  if(/count|how many/.test(q))return rows.length+" filtered events. "+rows.filter(e=>group(e)==="High").length+" are High under "+label()+"."
  if(/simple|understand/.test(q))return "V1 gives a score from a formula. V2 estimates how strongly the ground shook. Neither tells us what broke."
  if(/model|why|v1|v2|score|compare/.test(q))return chosen.place+" · V1 "+number(chosen.v1)+" · V2 "+number(chosen.v2)+"\n"+why(chosen)
  return "Hi! I can explain the models, find the strongest event, count records or list High locations. Try a question above."
}
function reply(q){
  put($("replies"),"strong",q);put($("replies"),"p",answer(q));$("replies").scrollTop=$("replies").scrollHeight
}
$("question").onsubmit=e=>{e.preventDefault();reply($("query").value);$("query").value=""}
for(const b of $("questions").children)b.onclick=()=>reply(b.textContent)
for(const b of document.querySelectorAll(".close"))b.onclick=()=>b.closest("dialog").close()
$("ask").onclick=()=>$("chat").showModal()
$("help").onclick=()=>$("guide").showModal()
$("try").onclick=()=>{$("guide").close();$("source").value="history";load()}
$("more").onclick=()=>{limit+=100;table()}
$("refresh").onclick=load
$("source").onchange=load
$("file").onchange=load
$("controls").onsubmit=e=>{e.preventDefault();if(source()==="history")load()}
$("filter").onchange=render
$("model").onchange=()=>{$("filter").value="";chosen=null;render()}
$("place").oninput=render
$("reset").onclick=()=>{$("place").value="";$("filter").value="";render();map?.setView([10,0],1)}
setupMap();load()
