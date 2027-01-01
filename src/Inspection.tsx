import {useState} from 'react'
import {ChevronsLeftRight} from 'lucide-react'

type ImageInfo = {
  url: string
  width: number
  height: number
}

type PreviewProps = ImageInfo & {
  view: string
  image: string
  name: string
}

export function Preview({url, width, height, view, image, name}: PreviewProps) {
  const [split, setSplit] = useState<number | null>(null)
  const canCompare = view === 'Heatmap' || view === 'Compression'
  const comparing = canCompare && split !== null
  const ratio = width / height
  return <>
    <div className="preview-stage">
      <div className="image-frame" style={{width:'min(100%, '+(ratio*100)+'cqh)', aspectRatio: String(ratio)}}>
        <img className="preview" src={image} alt={view+' — '+name}/>
        {comparing && <div className="split-view">
          <img src={url} alt="" style={{clipPath:'inset(0 '+(100-split)+'% 0 0)'}}/>
          <div className="divider" style={{left:split+'%'}} aria-hidden="true">
            <ChevronsLeftRight size={20}/>
          </div>
          <input type="range" min="0" max="100" value={split}
            aria-label={'Compare original with '+view}
            aria-valuetext={split+'% original, '+(100-split)+'% '+view}
            onChange={event=>setSplit(event.currentTarget.valueAsNumber)}/>
        </div>}
      </div>
    </div>
    {canCompare && <div className="compare-controls">
      <span>{comparing ? 'Original (left) · '+view+' (right)' : ''}</span>
      <button aria-pressed={comparing} onClick={()=>setSplit(comparing ? null : 50)}>
        <ChevronsLeftRight size={18}/>{comparing ? 'Full view' : 'Compare with original'}
      </button>
    </div>}
  </>
}

export type RegionBox = [number, number, number, number]

type RegionProps = ImageInfo & {
  boxes: RegionBox[]
  scores: number[]
}

const corners = ['Top left','Top right','Bottom left','Bottom right']

export function RegionInspector({url, width, height, boxes, scores}: RegionProps) {
  const [active, setActive] = useState(0)
  const [left, top, right, bottom] = boxes[active]
  return <>
    <div className="regions" role="group" aria-label="Highlight a region">
      {scores.map((score,i)=>
        <button key={corners[i]} aria-pressed={active===i} onClick={()=>setActive(i)}>
          <small>{corners[i]}</small>
          <b>{(score*100).toFixed(1)} / 100</b>
        </button>
      )}
    </div>
    <div className="region-preview" style={{aspectRatio:width+'/'+height, maxWidth:260*width/height+'px'}}>
      <img src={url} alt={'Selected region: '+corners[active]}/>
      <span style={{left:100*left/width+'%',top:100*top/height+'%',
                    width:100*(right-left)/width+'%',height:100*(bottom-top)/height+'%'}}/>
    </div>
  </>
}
