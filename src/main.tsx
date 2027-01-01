import {Evidence,Report} from './Evidence'
import {Preview,RegionInspector,type RegionBox} from './Inspection'
import {useEffect,useRef,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {ArrowLeft,ArrowDownToLine,ArrowUpFromLine,LockKeyhole,Plus,X,LoaderCircle} from 'lucide-react'
import '@fontsource-variable/dm-sans/index.css'
import '@fontsource/instrument-serif/latin-400.css'
import '@fontsource/instrument-serif/latin-400-italic.css'
import './style.css'

type Uncertainty = {compressed?:boolean, score:number, labels:string[]}
export type Scan={
 digest?:string,credentials?:{status:string,claims?:string[],workflow?:string},limitations?:string[],
 explanation?:string,disagree?:boolean,compressionWarning?:string,detectorGap?:number,uncertainty?:Uncertainty,original?:number,reason?:string,coverage?:string,name:string,date:string,ai:number,check?:number,full:number,detail:number|null,enhanced:boolean,verdict:string,width:number,height:number,format:string,meta:Record<string,string>,ms:number,models:Record<string,number>,regions?:number[],regionBoxes?:RegionBox[]}
const hosted = !['localhost','127.0.0.1'].includes(location.hostname)
const maxMiB = hosted ? 4 : 10
const key='deepshield.history.v1'
const pct=(n:number)=>n>.999?'>99.9%':n<.001?'<0.1%':(n*100).toFixed(1)+'%'
const descriptions:Record<string,string>={
 Heatmap:'Detectra full-image sensitivity. Yellow marks stronger responses to masking. This view cannot locate edits.',
 Frequency:'Spatial frequencies of the grayscale image. Bright areas show stronger repeating patterns.',
 Compression:'Differences after JPEG recompression at quality 90, amplified 12×. Edges and texture can stand out in untouched images too.'
}
async function send(file:File,explain='false',portrait=false){
 const r=await fetch('/api/scan?explain='+explain+'&portrait='+portrait,{method:'POST',body:file,headers:{'Content-Type':'application/octet-stream'}})
 if(!r.ok){
  const body=await r.json().catch(()=>null)
  if(r.status===413)throw Error('Choose a file up to '+maxMiB+' MiB.')
  throw Error(typeof body?.detail==='string'?body.detail:'Analysis unavailable. Please retry.')
 }
 return r.json()
}
function App(){
 const [scan,setScan]=useState<Scan>(), [url,setUrl]=useState(''),[error,setError]=useState(''),[busy,setBusy]=useState(''),[drag,setDrag]=useState(false)
 const [panel,setPanel]=useState(''),[maps,setMaps]=useState<Record<string,string>>({}),[view,setView]=useState('Original')
 const [history,setHistory]=useState<Scan[]>(()=>{try{return JSON.parse(localStorage.getItem(key)||'[]')}catch{return []}})
 const source=useRef<File|null>(null),input=useRef<HTMLInputElement>(null),dialog=useRef<HTMLDialogElement>(null)
 const [portrait,setPortrait]=useState(false)
 const task=useRef(0)
 const last=useRef<{key:string,data:Scan}|null>(null)
 const [reused,setReused]=useState(false)
 function reset(){
  ++task.current
  source.current=null
  setUrl('');setScan(undefined);setError('');setBusy('');setView('Original');setMaps({});setDrag(false)
 }
 function save(rows:Scan[]){
  if(!rows.length)last.current=null
  setHistory(rows)
  try{localStorage.setItem(key,JSON.stringify(rows))}catch{setError('History could not be saved on this device.')}
 }
 async function start(file?:File){
  if(!file||busy||panel)return
  reset()
  if(file.size>maxMiB*1024**2){setError('Choose a file up to '+maxMiB+' MiB.');return}
  const id=task.current
  setBusy('Checking the full photo and finer details…')
  try{
   const digest=crypto.subtle ? Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await file.arrayBuffer())),
    byte=>byte.toString(16).padStart(2,'0')).join('') : undefined
   if(id!==task.current)return
   const cacheKey=digest+'-'+portrait
   const cached=digest && last.current?.key===cacheKey ? last.current.data : undefined
   const data:Scan=cached ?? await send(file,'false',portrait)
   if(id!==task.current)return
   setReused(!!cached)
   if(digest)last.current={key:cacheKey,data}
   const row={...data,digest,coverage:data.original!==undefined?'JPEG second pass':data.enhanced?'JPEG detail':'Full image',name:file.name,date:new Date().toLocaleString()}
   setPortrait(false)
   source.current=file
   setUrl(URL.createObjectURL(file));setScan(row)
   save([{...row,meta:{},digest:undefined,credentials:undefined},...history].slice(0,20))
  }catch(e){if(id===task.current)setError((e as Error).message)}
  finally{if(id===task.current)setBusy('')}
 }
 async function inspectRegions(){
  if(!source.current||!scan||scan.regions||busy)return
  const id=task.current
  setError('');setBusy(scan.check===undefined?'Checking four regions and JPEG compression…':'Checking four regions…')
  try{
   const result=await send(source.current,scan.check===undefined?'tiles':'regions')
   if(id===task.current)setScan({...scan,...result})
  }catch(e){if(id===task.current)setError((e as Error).message)}
  finally{if(id===task.current)setBusy('')}
 }
 async function inspect(next:string){
  if(!source.current||busy)return
  if(next==='Original'||maps[next]){setView(next);return}
  const id=task.current
  setError('');setBusy(next==='Heatmap'?'Analyzing 25 regions…':'Generating view…')
  try{const data=await send(source.current,next==='Heatmap'?'heat':'signal');if(id===task.current){setMaps({...maps,...data});setView(next)}}
  catch(e){if(id===task.current)setError((e as Error).message)}
  finally{if(id===task.current)setBusy('')}
 }
 useEffect(()=>()=>{if(url)URL.revokeObjectURL(url)},[url])
 useEffect(()=>{
  const paste=(e:ClipboardEvent)=>start(e.clipboardData?.files[0])
  window.addEventListener('paste',paste)
  return ()=>window.removeEventListener('paste',paste)
 })
 function open(name:string){setPanel(name);dialog.current?.showModal()}
 return <div className={'shell '+(drag?'drag':'')} onDragOver={e=>{e.preventDefault();if(!busy)setDrag(true)}} onDragLeave={e=>{if(!e.relatedTarget)setDrag(false)}} onDrop={e=>{e.preventDefault();setDrag(false);start(e.dataTransfer.files[0])}}>
 <header><button className="brand" onClick={reset}>DeepShield</button><nav><button onClick={()=>open('History')}>History</button><button onClick={()=>open('About')}>About</button></nav></header>
 {!scan?<main className="home">
 <section>
 <svg className="photos" viewBox="0 0 168 138" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinejoin="round" aria-hidden="true">
 <g transform="rotate(-12 65 60)"><rect x="17" y="12" width="96" height="99" rx="3"/></g>
 <g transform="rotate(9 102 78)"><rect x="53" y="27" width="100" height="102" rx="3" fill="var(--paper)"/><circle cx="128" cy="51" r="9"/><path d="M53 103L88 67L126 107M111 91L121 81L153 112M53 111H153"/></g></svg>
 <h1>Is it <i>AI?</i></h1>
 <p aria-live="polite">{busy|| (drag?'Drop to analyze.':'Drop a photo here to check.')}</p>
 <input hidden type="file" accept="image/png,image/jpeg,image/webp" ref={input} onChange={e=>{start(e.target.files?.[0]);e.target.value=''}}/>
 <button className="pill" disabled={!!busy} onClick={()=>input.current?.click()}>{busy?<><LoaderCircle className="spin"/>Scanning</>:<>Choose photo <ArrowUpFromLine size={19}/></>}</button>
 <small>or paste with Ctrl + V</small>
 <label className="portrait-option">
  <input type="checkbox" checked={portrait} disabled={!!busy} onChange={e=>setPortrait(e.target.checked)}/>
  This is a portrait · Include experimental calibration
 </label>
 {error&&<p className="error" role="alert">{error}</p>}
 </section>
 <footer><LockKeyhole size={16}/> {hosted?'Uploads are processed on the server':'Processed on your device'}</footer>
 </main>:<main className="result">
 <div className="actions"><button onClick={reset}><ArrowLeft/>New scan</button><button disabled={!!busy} onClick={()=>window.print()}>Print / Save PDF <ArrowDownToLine/></button></div>
 <div className="views" role="group" aria-label="Forensic views">{['Original',...Object.keys(descriptions)].map(k=><button key={k} disabled={!!busy} aria-pressed={view===k} onClick={()=>inspect(k)}>{k}</button>)}</div>
 <Preview key={view} url={url} image={maps[view]||url} view={view}
          name={scan.name} width={scan.width} height={scan.height}/>
 <div role="status" className="caption">{busy?<><LoaderCircle className="spin"/>{busy}</>:<>{view==='Heatmap'&&<span className="legend"/>}{descriptions[view]}</>}</div>
 <div className="assessment"><div><strong>MODEL ASSESSMENT</strong><h2>{scan.verdict}</h2></div></div>
 <p className="note">{scan.explanation || scan.reason || 'Experimental result. A low score cannot verify authenticity.'}</p>
 {reused && <small>Reused the last matching scan in this tab.</small>}
 <Evidence scan={scan}/>
 <details>
 <summary>Model and region scores <Plus/></summary>
 <p>Combined score: {(scan.ai*100).toFixed(2)} / 100. A score up to 35 is low and 65 or above is high. This measures model response. It cannot establish the probability of AI generation.</p>
 {scan.detectorGap!==undefined && <p>Initial detectors {scan.disagree?'lean in opposite directions':'lean the same way'} · {(scan.detectorGap*100).toFixed(1)} points apart.</p>}
 {scan.uncertainty && <div className="note">
 <p>{scan.uncertainty.compressed ? 'Compressed portrait reference' : 'Portrait-calibrated score'} · {(scan.uncertainty.score*100).toFixed(1)} / 100<br/>
 Prediction set · {scan.uncertainty.labels.join(' or ') || 'Neither label'}</p>
 {scan.uncertainty.compressed && <p>Compression can hide AI traces. For a better check, scan the original image.</p>}
 <p>Experimental portrait reference only. The set shows which labels pass a statistical check on real and StyleGAN faces. It can miss the correct label, especially on other image types. The score is not a probability of authenticity.</p>
 </div>}
 <div className="breakdown">
 <div><strong>INITIAL MODEL SCORES</strong><small>{scan.enhanced?"JPEG detail pass · 90 / 10":"Full image · 60 / 40"}</small>
 {Object.entries(scan.models).map(([name,n])=><div className="modelrow" key={name}><span>{name}</span><b>{pct(n)}</b><meter min={0} max={1} value={n} aria-label={name}/></div>)}</div>
 <div><strong>OVERLAPPING REGIONS</strong>
 {scan.regions && scan.regionBoxes ?
  <RegionInspector scores={scan.regions} boxes={scan.regionBoxes} url={url}
                   width={scan.width} height={scan.height}/>
  :<button disabled={!!busy} onClick={inspectRegions}>{busy||(scan.check===undefined?'Check regions and JPEG':'Check regions')}</button>}</div>
 </div>
 {scan.check!==undefined&&<div className="compare">
 <strong>JPEG COMPARISON</strong>
 <p>{scan.original!==undefined?'The verdict uses 25% of the first score and 75% of the JPEG score.':'This optional check shows sensitivity to compression.'}</p>
 <div className="jpegPair"><span>Original <b>{pct(scan.original ?? scan.ai)}</b></span><span>JPEG 65 <b>{pct(scan.check)}</b></span></div>
 <p>{((scan.original ?? scan.ai)>=.5)!==(scan.check>=.5)?'Compression moved the score across the midpoint. Treat this result with caution.':('Recompressing at the same size changed the score by '+(100*Math.abs((scan.original ?? scan.ai)-scan.check)).toFixed(1)+' percentage points.')}</p>
 </div>}
 {scan.regions && <p className="note">Select a score to see the exact crop Detectra checked. The four crops overlap. A high regional score cannot pinpoint an edit or change the verdict.</p>}
 </details>
 <details><summary>Image details <Plus/></summary>
 <dl>{Object.entries({'File':scan.name,'Scanned':scan.date,'Image':scan.format+' · '+scan.width+' × '+scan.height,'Coverage':'Full image','Detectra full frame':pct(scan.full),'Detail pass':scan.detail===null?'Not required':pct(scan.detail),'JPEG 65 comparison':scan.check===undefined?'Run the region check':pct(scan.check),'Scan time':(reused?'Previous run · ':'')+scan.ms+' ms',...scan.meta}).map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
 </details>
 {error&&<p role="alert" className="error">{error}</p>}
 <Report scan={scan} view={view} description={descriptions[view]}/>
 </main>}
 <dialog ref={dialog} onClose={()=>setPanel('')} aria-label={panel}><div className="actions"><h2>{panel}</h2><button aria-label="Close" onClick={()=>dialog.current?.close()}><X/></button></div>
 {panel==='History'?<><p>Last 20 results in this browser. Images are never saved to history. Clearing history also clears the last scan cached in this tab.</p>{!history.length?<p>No scans yet.</p>:<>{history.map((s,i)=><article key={i}><b>{s.name}</b><small>{s.date} · {s.coverage||'Earlier scan'}</small>{s.verdict}</article>)}<button className="pill" onClick={()=>save([])}>Clear history</button></>}</>:<>
 <p>DeepShield estimates whether a still image was AI-generated. Drop a JPG, PNG or WebP up to {maxMiB} MiB and 25 megapixels. {hosted ? "Images are uploaded for analysis." : "Processing stays on this computer."}</p>
 <p>Both detectors check the full image. Normally Detectra contributes 60% and Guard Small 40%. For more heavily compressed JPEGs below 384 pixels on both sides, Detectra also checks the center and contributes 90% of the combined score. Use the region check under Model and region scores to compare JPEG compression.</p>
 <p>Scores above 35% and below 65% are inconclusive. The raw score is uncalibrated. Select the portrait option before uploading to see the experimental reference under Model and region scores. Small, strongly compressed JPEGs skip this check. The heatmap shows full-frame Detectra sensitivity. For an uncertain initial score, a JPEG second pass contributes 75% of the final score. If the final score switches sides at 50%, the verdict stays inconclusive.</p>
 <p>The reliability flags are rules, not a confidence estimate. A 20-point JPEG shift is a caution threshold. Content Credentials are checked separately from the models. EXIF fields can be changed. Never use a scan alone to accuse someone or verify a source. History stores filenames and results locally. Clear it under History.</p>
 <a href="https://huggingface.co/s-gehring/detectra-openfake" target="_blank" rel="noreferrer">Detectra OpenFake by s-gehring · CC BY-NC 4.0</a>
 <p><a href="https://huggingface.co/Tamarillo/ai-image-forensics-guard-small" target="_blank" rel="noreferrer">Guard Small by Tamarillo · Apache 2.0</a></p>
 </>}
 </dialog></div>
}
createRoot(document.getElementById('root')!).render(<App/>)
