import type {Scan} from './main'

const statuses: Record<string,string> = {
  absent:'No embedded Content Credentials found. Many apps strip metadata.',
  trusted:'The SDK validated the credential and recognized its signer as trusted.',
  valid:'The credential passed integrity checks. Signer trust is unconfirmed.',
  invalid:'Credential validation failed. This alone cannot establish manipulation.',
  remote:'The credential is stored remotely. Remote checks are disabled.',
  unavailable:'Content Credentials could not be checked.'
}

function origin(s: Scan) {
  const c=s.credentials
  const message=statuses[c?.status ?? 'unavailable'] ?? statuses.unavailable
  return c?.claims?.length ? message+' Declared actions include '+c.claims.join(', ')+'.' : message
}

function review(s: Scan) {
  const notes=[...(s.limitations ?? [])]
  if(s.credentials?.workflow) notes.push('PNG metadata contains '+s.credentials.workflow+'. This field can be edited.')
  if(s.disagree) notes.push('The two detectors lean in opposite directions.')
  if(s.check!==undefined){
    const first=s.original ?? s.ai
    const gap=Math.abs(first-s.check)
    if((first>=.5)!==(s.check>=.5)) notes.push('The JPEG copy leans the other way.')
    else if(gap>=.2) notes.push('The JPEG copy shifted the score by at least 20 points.')
  }
  if(s.uncertainty && (s.uncertainty.labels.length!==1 ||
    s.uncertainty.labels[0] !== (s.ai>=.5?'AI':'Human'))) notes.push('The portrait reference is inconclusive or conflicts with the score.')
  if(s.credentials?.claims?.some(c=>c.startsWith('AI')) && s.ai<=.35)
    notes.push('The credential declares AI involvement despite the low pixel score.')
  return notes
}

const points=(v:number)=>(100*v).toFixed(1)

export function Evidence({scan:s}:{scan:Scan}) {
  const notes=review(s)
  const first=s.original ?? s.ai
  const title=s.verdict==='Inconclusive'?'Insufficient evidence':notes.length?'Use caution':'No additional flags'
  return <section className="evidence" aria-live="polite">
    <strong>Reliability · {title}</strong>
    {notes.length>0 && <ul>{notes.map(note=><li key={note}>{note}</li>)}</ul>}
    <p>{s.check===undefined?'JPEG stability unchecked. Run the region check to compare.':
      'JPEG stability · '+points(first)+' → '+points(s.check)+' / 100 at quality 65.'}</p>
    <p><b>Source</b> · {origin(s)}</p>
    <small>These checks cannot prove authenticity. Artwork and re-encoded images are especially difficult.</small>
  </section>
}

export function Report({scan:s,view,description}:{scan:Scan,view:string,description?:string}) {
  return <section className="print report">
    <h3>Scan record</h3>
    <p>{s.name} · {s.format} · {s.width} × {s.height} · {s.date}</p>
    {s.digest && <p>SHA-256 · {s.digest}</p>}
    <p>{view} · {description || 'Original image supplied for analysis.'}</p>
    <h3>Model evidence · scores out of 100</h3>
    <p>Combined {points(s.ai)} · {s.coverage} · {Object.entries(s.models).map(([k,v])=>k+' '+points(v)).join(' · ')}</p>
    {s.uncertainty && <p>Experimental portrait set · {s.uncertainty.labels.join(' or ')||'Neither label'}</p>}
    <p>{s.regions?'Regions from top left to bottom right · '+s.regions.map(points).join(' / '):'Region check omitted.'}</p>
    <p>Low ≤ 35 · High ≥ 65 · Scores measure model response. They are not probabilities. Confirm the source independently.</p>
  </section>
}
