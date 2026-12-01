import {useEffect, useMemo, useRef, useState} from "react";
import type {GraphTensor, Group, NavigatorData, NodeDetail} from "./navigatorSource";
import {httpTensorSource, inspectErrorText, isNonfinite, type RangeSummary, type Read, type Selector, type Stats, type Value, type ValueDiff} from "./tensorSource";
import {axisLabel, cellText, coupledReshape, slabGeometry, tensorWindow, textOnRGB, unitRange} from "./tensorSlabModel";
import {useTheme} from "./theme";
import {printed, scaleFor, ScaleLegend, type Scale, type ScaleMode, useWidth, ValueGrid, valueGridWidths} from "./tensorValues";
import "./tensorNavigator3D.css";

export function selectionTensors(data: NavigatorData, details: Record<string, NodeDetail>, selection: string) {
  if (selection.startsWith("tensor:")) return data.tensors.filter(tensor => tensor.name === selection.slice(7));
  const group = data.groups.find(group => selection === "group:" + group.group_id);
  if (group) {
    const names = group.members.slice().sort((a,b) => Number(b.role === "out_unit") - Number(a.role === "out_unit")).map(member => member.tensor);
    return names.flatMap(name => data.tensors.filter(tensor => tensor.name === name));
  }
  const names = selection.startsWith("node:") ? details[selection.slice(5)]?.parameters :
    Object.values(details).filter(node => node.module_path === selection.slice(7) || node.module_path?.startsWith(selection.slice(7) + ".")).flatMap(node => node.parameters);
  return [...new Set(names ?? [])].flatMap(name => data.tensors.filter(tensor => tensor.name === name));
}

type Loaded = {key: string; read?: Read; range?: RangeSummary; stats?: Stats; error?: string; overviewError?: string;
  comparisonRange?: RangeSummary; delta?: ValueDiff; deltaError?: string};
export function useTensorSlab(checkpoint: string, tensor: GraphTensor | undefined, group: Group | undefined, unit: number, enabled: boolean, compare = "", column = 0) {
  const plan = useMemo(() => tensor ? tensorWindow(tensor, group, unit, column) : null, [tensor, group, unit, column]);
  const key = JSON.stringify([checkpoint, plan?.selector, compare]);
  const cache = useRef(new Map<string, {range?: RangeSummary; stats?: Stats}>());
  const [loaded, setLoaded] = useState<Loaded>();
  const [retry, setRetry] = useState(0);
  const [mode,setMode]=useState<ScaleMode>("p99");
  const unavailable = tensor && !["BOOL","U8","I8","I16","I32","I64","U16","U32","U64","F16","BF16","F32","F64","F8_E4M3","F8_E5M2"].includes(tensor.dtype) ? `No values: dtype ${tensor.dtype} is not readable.` : "";
  useEffect(() => {
    if (!enabled || !tensor || !plan || unavailable) return;
    const controller = new AbortController();
    const tensorKey = checkpoint + "/" + tensor.name;
    const saved = cache.current.get(tensorKey) ?? {};
    const units = unitRange(tensor);
    const scan = Math.min(units.size, 2048) * tensor.shape.reduce((n, size, axis) => axis === units.axis ? n : n * size, 1);
    const range = saved.range ? Promise.resolve(saved.range) : httpTensorSource.read_tensor(checkpoint, {
      selector: {tensor: tensor.name}, max_elems: 1, include_range: true,
    }, controller.signal).then(reply => reply.result);
    const overview = saved.stats ? Promise.resolve(saved.stats) : scan <= 2**24 ? httpTensorSource.stats(checkpoint, {
      selector: units.selector, reduce_over_axes: units.reduce, limit: 2048,
    }, controller.signal).then(reply => reply.result) : Promise.reject(new Error("Overview scan exceeds 16,777,216 elements."));
    const read = httpTensorSource.read_tensor(checkpoint, {selector: plan.selector, max_elems: 10000, include_range: true}, controller.signal);
    const comparisonKey = compare + "/" + tensor.name;
    const comparison = cache.current.get(comparisonKey)?.range;
    const comparisonRange = compare ? comparison ? Promise.resolve(comparison) : httpTensorSource.read_tensor(compare, {
      selector: {tensor: tensor.name}, max_elems: 1, include_range: true,
    }, controller.signal).then(reply => reply.result) : Promise.resolve(undefined);
    const delta = compare ? httpTensorSource.diff(compare,checkpoint,{selector:plan.selector,values:true,unit_axis:null,max_elems:10000,include_range:true},controller.signal)
      .then(reply => reply.result) : Promise.resolve(undefined);
    Promise.allSettled([read, range, overview, comparisonRange, delta]).then(([values, domain, profile, parent, difference]) => {
      if (controller.signal.aborted) return;
      if (domain.status === "fulfilled") saved.range = domain.value as RangeSummary;
      if (profile.status === "fulfilled") saved.stats = profile.value as Stats;
      if (cache.current.size >= 8 && !cache.current.has(tensorKey)) cache.current.delete(cache.current.keys().next().value!);
      cache.current.set(tensorKey, saved);
      if (parent.status === "fulfilled" && parent.value) cache.current.set(comparisonKey,{...cache.current.get(comparisonKey),range:parent.value});
      while(cache.current.size>8) cache.current.delete(cache.current.keys().next().value!);
      setLoaded({key, read: values.status === "fulfilled" ? values.value.result : undefined,
        error: values.status === "rejected" ? inspectErrorText(values.reason) : undefined, ...saved,
        overviewError: profile.status === "rejected" ? "L2 overview unavailable; structural outline only." : undefined,
        comparisonRange: parent.status === "fulfilled" ? parent.value : undefined,
        delta: difference.status === "fulfilled" ? difference.value : undefined,
        deltaError: difference.status === "rejected" ? inspectErrorText(difference.reason) : parent.status === "rejected" ? "Comparison scale unavailable." : undefined});
    });
    return () => controller.abort();
  }, [checkpoint, tensor, plan, key, enabled, retry, unavailable, compare]);
  return {plan, tensor, group, unit, key, compare, unavailable, mode, setMode, loaded: !unavailable && loaded?.key === key ? loaded : undefined,
    pending: enabled && !!plan && !unavailable && loaded?.key !== key, retry: () => {cache.current.delete(checkpoint + "/" + tensor?.name); setLoaded(undefined); setRetry(n => n + 1);}};
}
export type TensorSlab = ReturnType<typeof useTensorSlab>;

function valueDomain(loaded: Loaded | undefined) {
  let range = loaded?.range?.range;
  let note = "";
  if (loaded?.range?.range_skipped && loaded.stats?.units.length) {
    const finite=loaded.stats.units.filter(unit=>unit.min!==null&&unit.max!==null);
    if(finite.length) {
      const min=Math.min(...finite.map(unit=>unit.min!)),max=Math.max(...finite.map(unit=>unit.max!));
      const absolute=Math.max(Math.abs(min),Math.abs(max));
      range={min,max,abs_max:absolute,abs_p99:absolute};
      note="±max from per-unit stats (loaded units only)";
    }
  }
  const parent=loaded?.comparisonRange?.range;
  if(range&&parent) range={min:Math.min(range.min,parent.min),max:Math.max(range.max,parent.max),abs_max:Math.max(range.abs_max,parent.abs_max),abs_p99:Math.max(range.abs_p99,parent.abs_p99)};
  return {range,note};
}

export function TensorNavigator3D({slab, tensors, nodes, onTensor, onUnit, onColumn, openTensor}: {slab: TensorSlab; tensors: GraphTensor[]; nodes: NavigatorData["nodes"];
  onTensor: (name: string) => void; onUnit: (unit: number) => void; onColumn: (column:number)=>void; openTensor: (selector: Selector) => void}) {
  const {tensor, plan, loaded, pending, unit} = slab;
  const {mode,setMode}=slab;
  const [deltaMode,setDeltaMode]=useState<ScaleMode>("p99");
  const [reshape,setReshape]=useState<{tensor:string;enabled:boolean}>();
  const [cursor,setCursor]=useState({key:"",index:0,plane:0,pinned:false});
  const [focused,setFocused]=useState(false);
  const scene=useRef<HTMLDivElement>(null);
  const measured=useWidth<HTMLDivElement>();
  const {theme} = useTheme();
  const colorContext = useMemo(() => {
    const canvas = document.createElement("canvas"); canvas.width = 1; canvas.height = 1;
    return {context: canvas.getContext("2d", {willReadFrequently: true}), styles: getComputedStyle(document.documentElement)};
  }, [theme]);
  if (!tensor) return <p className="an-empty">3D shows tensors. Select a module with parameters.</p>;
  const values = loaded?.read?.values ?? [];
  const domain = valueDomain(loaded);
  const windowOnly = !domain.range;
  const scale = scaleFor(tensor.dtype, domain.range, domain.note ? "max" : mode, null, values, windowOnly);
  function ink(value: Value, ramp: Scale = scale) {
    const {context, styles} = colorContext;
    if (!context) return "var(--ink)";
    context.fillStyle = ramp.color(value, token => styles.getPropertyValue(token).trim());
    context.fillRect(0,0,1,1);
    const [r,g,b] = context.getImageData(0,0,1,1).data;
    return textOnRGB(r,g,b);
  }
  const out = unitRange(tensor);
  const stats = loaded?.stats?.units ?? [];
  const maxL2 = Math.max(0, ...stats.map(row => row.l2 ?? 0));
  const spatial = coupledReshape(tensor,slab.group,nodes);
  const canReshape = spatial && plan?.counts[1]===spatial[0]*spatial[1] ? spatial : undefined;
  const geometry = plan ? slabGeometry(plan,reshape?.tensor===tensor.name&&reshape.enabled?canReshape:undefined) : null;
  const planes=geometry?.planes??1,rows=geometry?.rows??1,cols=geometry?.cols??1;
  const active=cursor.key===slab.key?Math.min(cursor.index,(plan?.count??1)-1):tensor.shape.length===1?unit-(plan?.ranges[0].start??0):0;
  const activePlane=cursor.key===slab.key?Math.min(cursor.plane,planes-1):0;
  const delta=loaded?.delta;
  const deltaScale=scaleFor("F64",delta?.range,deltaMode,null,delta?.values??[],!delta?.range,{nonfiniteCount:delta?.nonfinite_count});
  const selectedOut=!slab.group||slab.group.members.find(member=>member.tensor===tensor.name)?.axis===out.axis;
  const change=delta?.values[active];
  const readout=plan?`[${plan.position(active).join(", ")}] ${loaded?.read?"= "+printed(values[active]):"not loaded"}${delta?", Δ "+(typeof change==="number"&&change>=0&&!Object.is(change,-0)?"+":"")+printed(change):""}`:"";
  function chooseCell(index:number,plane:number,pinned=false) {setCursor({key:slab.key,index,plane,pinned});}
  function drawPlanes(displayed: Value[], ramp: Scale, difference=false) {
    if(!plan||!geometry||!tensor) return null;
    return <div className="tn3-planes" data-kernels={planes>1} data-large={cols>3} data-delta={difference}>{Array.from({length:planes},(_,plane)=>{
      const cell=cols<=7?44:9;
      const first=geometry.position(plane,0,0);
      return <figure key={plane} data-focused={focused&&activePlane===plane}><figcaption>{reshape?.tensor===tensor.name&&reshape.enabled&&canReshape?`out ${first[0]}`:
        plan.planeAxis===undefined?`${rows} × ${cols} values`:`${axisLabel(tensor,plan.planeAxis)} ${first[plan.planeAxis]}`}</figcaption>
        <svg viewBox={`0 0 ${cols*cell} ${rows*cell}`} width={cols*cell} height={rows*cell} role="img" aria-label={`${difference?"measured delta: ":""}${plan.caption}, plane ${plane}`}>
          {Array.from({length:rows*cols},(_,index)=>{
            const row=Math.floor(index/cols),col=index%cols,position=geometry.position(plane,row,col),flat=plan.flat(position),value=displayed[flat];
            const changed=difference&&!!delta?.changed[flat],hatch=changed&&(value===0||value==="NaN");
            return <g key={index} data-cell={flat} data-plane={plane} data-changed={changed||undefined} data-hatch={hatch||undefined}
              onPointerMove={()=>{if(!(cursor.key===slab.key&&cursor.pinned))chooseCell(flat,plane);}} onClick={()=>chooseCell(flat,plane,true)}>
              <title>{`[${position.join(", ")}] ${value===undefined?"not loaded":"= "+printed(value)}`}</title>
              <path d={`M${col*cell+.5},${row*cell+.5} h${cell-1} v${cell-1} h${1-cell} Z`}
                fill={value===undefined?"url(#tn3-not-loaded)":ramp.color(value)} stroke={flat===active&&focused?"var(--focus)":changed?"var(--diff-mask)":flat===active?"var(--accent)":"var(--line-strong)"}
                strokeWidth={flat===active&&focused?2:1}/>
              {hatch&&<path className="tn3-zero-hatch" d={`M${col*cell},${(row+1)*cell} l${cell},${-cell}`}/>}
              {isNonfinite(value)&&<circle cx={col*cell+cell/2} cy={row*cell+cell/2} r={Math.min(3,cell/4)} fill="var(--nonfinite-marker)"/>}
              {typeof value==="number"&&(value<ramp.low||value>ramp.high)&&ramp.kind!=="constant"&&ramp.kind!=="bool"&&<path d={`M${(col+1)*cell-5},${row*cell+1} h4 v4 Z`} fill={ink(value,ramp)}/>}
              {cell>=28&&value!==undefined&&<text x={col*cell+cell/2} y={row*cell+cell/2+3} textAnchor="middle" style={{fill:ink(value,ramp)}}>{cellText(value)}</text>}
            </g>;
          })}</svg></figure>;
    })}</div>;
  }
  return <section className="tn3" aria-label="3D tensor canvas">
    <header className="tn3-toolbar"><label>Parameter <select aria-label="Parameter" value={tensor.name} onChange={event => onTensor(event.target.value)}>
      {tensors.map(tensor => <option key={tensor.name}>{tensor.name}</option>)}</select></label>
      </header>
    <div className="tn3-scroll" ref={measured.ref}>
      <p className="tn3-meta">{tensor.shape.join(" × ")} · {tensor.dtype} · {loaded?.read?"checkpoint values":"values not loaded"}{slab.compare&&<span className="tn3-delta-cue"> · measured Δ {measured.width>=1160?"beside":"below"}</span>}</p>
      <div className="tn3-overview"><svg viewBox="0 0 540 100" aria-label={`${out.size} output slabs. Slab shade: L2 per unit.`} role="img">
        {Array.from({length: Math.min(256, out.size)}, (_, index) => {
          const first = Math.floor(index * out.size / Math.min(256, out.size));
          const next = Math.floor((index + 1) * out.size / Math.min(256, out.size));
          // shortcut: multi-unit buckets stay structural until the API supplies bucket-level overview statistics.
          const l2 = next - first === 1 ? stats.find(row => row.index[out.axis] === first)?.l2 : undefined;
          const selected = selectedOut&&unit >= first && unit < next;
          const x = 14 + index * 470 / Math.min(256, out.size), y = selected ? 12 : 32;
          return <g key={index} onClick={() => {if(selectedOut)onUnit(first);}}><title>{`axis ${out.axis}: ${first}–${next - 1}; L2 ${l2 ?? "not loaded"}`}</title>
            <path d={`M${x},${y} l24,-12 v50 l-24,12 Z`} fill={l2 == null ? "var(--surface)" : `color-mix(in srgb, var(--ink) ${Math.round(l2/Math.max(1e-12,maxL2)*65)}%, var(--surface))`}
              stroke={selected ? "var(--accent)" : "var(--line-strong)"}/></g>;
        })}
        {[...new Set([0,Math.min(out.size-1,unit),out.size-1])].map(index => <text key={index} x={14+index*470/out.size} y="98">{index}</text>)}
        {selectedOut&&<><path d={`M${26+Math.min(out.size-1,unit)*470/out.size},65 V78 H530 V100`} fill="none" stroke="var(--line-strong)"/>
        <text x={26+Math.min(out.size-1,unit)*470/out.size} y="10">{axisLabel(tensor,out.axis)} {unit}</text></>}
        </svg><p>{stats.length?`L2 per unit · 0 – ${maxL2.toPrecision(4)} · ${stats.length}/${out.size} loaded`:"L2 not loaded · structural outline only"}{out.size > 256 ? " · 256 structural buckets" : ""}</p></div>
      {loaded?.overviewError && <p className="tn3-meta">{loaded.overviewError}</p>}
      {!slab.group && <label className="tn3-unit">{axisLabel(tensor,out.axis)} index <input type="number" min="0" max={out.size-1}
        value={unit} onChange={e => {if (e.target.value) {const next = Number(e.target.value); if (Number.isInteger(next) && next >= 0 && next < (slab.group?.size ?? out.size)) onUnit(next);}}}/></label>
      }
      {!plan ? <p>No drawable slice: choose a valid unit in a nonempty rank-1, rank-2 or rank-4 tensor. Open Tensors for other ranks.</p> : <>
        {pending && <p role="status">Loading checkpoint values…</p>}
        {slab.unavailable && <p role="status">{slab.unavailable}</p>}
        {loaded?.error && <p role="alert">{loaded.error} <button onClick={slab.retry}>Retry values</button></p>}
        <div className="tn3-axes">{tensor.shape.map((_,axis) => {
          const role=tensor.roles?.find(role=>role.axis===axis);
          return <span key={axis} className="an-role" data-provenance={role?.provenance??"unknown"} title={role?.basis}>
            {axisLabel(tensor,axis)} {plan.ranges[axis].start}{plan.counts[axis]>1?`–${plan.ranges[axis].stop-1}`:""}</span>;
        })}</div>
        {tensor.shape.length===2&&<>
          <svg className="tn3-minimap" viewBox={`0 -10 ${tensor.shape[1]} ${tensor.shape[0]+20}`} preserveAspectRatio="xMidYMid meet" role="img"
            aria-label={`Full tensor ${tensor.shape[0]} rows by ${tensor.shape[1]} columns; outlined columns ${plan.ranges[1].start}–${plan.ranges[1].stop-1}`}>
            <rect x="0" y="0" width={tensor.shape[1]} height={tensor.shape[0]} fill="none" stroke="var(--line-strong)" vectorEffect="non-scaling-stroke"/>
            <rect x={plan.ranges[1].start} y={plan.ranges[0].start} width={plan.counts[1]} height={plan.counts[0]} fill="none" stroke="var(--accent)" strokeWidth="2" vectorEffect="non-scaling-stroke"/>
          </svg><p className="tn3-meta">Full shape at true aspect · window: rows {plan.ranges[0].start}–{plan.ranges[0].stop-1}, columns {plan.ranges[1].start}–{plan.ranges[1].stop-1}</p>
          {slab.group?.members.find(member=>member.tensor===tensor.name)?.axis!==1&&<label className="tn3-unit">Columns from <input type="number" min="0" max={tensor.shape[1]-1} value={plan.ranges[1].start}
            onChange={e=>{const next=Number(e.target.value);if(e.target.value&&Number.isInteger(next)&&next>=0&&next<tensor.shape[1])onColumn(next);}}/></label>}
          {canReshape&&<button aria-pressed={reshape?.tensor===tensor.name&&reshape.enabled||false} onClick={()=>setReshape({tensor:tensor.name,enabled:!(reshape?.tensor===tensor.name&&reshape.enabled)})}>
            Show as {canReshape.join("×")} per output</button>}
          {canReshape&&reshape?.tensor===tensor.name&&reshape.enabled&&<p>Reshaped view of columns {plan.ranges[1].start}–{plan.ranges[1].stop-1}; same {plan.count} values.</p>}
        </>}
        <div className="tn3-scene" ref={scene} tabIndex={0} role={focused?"application":undefined}
          aria-label={`${plan.caption}; ${planes} planes, ${rows} by ${cols}; ${loaded?.read?scale.label:"values not loaded"}`} aria-describedby="tn3-keys"
          onFocus={()=>setFocused(true)} onBlur={e=>{if(!e.currentTarget.contains(e.relatedTarget))setFocused(false);}}
          onKeyDown={e=>{
            if((e.target as Element).closest("input,select,button")) return;
            const limit=(slab.group?.size??out.size)-1;
            if(["ArrowLeft","ArrowRight","[","]","Home","End"].includes(e.key)) {
              e.preventDefault();e.stopPropagation();
              onUnit(e.key==="Home"?0:e.key==="End"?limit:Math.max(0,Math.min(limit,unit+(["ArrowRight","]"].includes(e.key)?1:-1))));
            } else if(e.key==="ArrowUp"||e.key==="ArrowDown") {
              e.preventDefault();e.stopPropagation();const next=Math.max(0,Math.min(planes-1,activePlane+(e.key==="ArrowDown"?1:-1)));
              chooseCell(plan.flat(geometry!.position(next,0,0)),next);
              requestAnimationFrame(()=>scene.current?.querySelector(`.tn3-value-set [data-plane="${next}"]`)?.scrollIntoView({block:"nearest",inline:"nearest"}));
            } else if(e.key==="Enter") {e.preventDefault();chooseCell(active,activePlane,!cursor.pinned);}
            else if(e.key==="t") {e.preventDefault();e.stopPropagation();openTensor(plan.selector);}
            else if(e.key==="Escape") {e.preventDefault();e.stopPropagation();document.querySelector<HTMLElement>(".tn3-text [role='grid']")?.focus();}
          }}>
          <svg className="tn3-defs" width="0" height="0" aria-hidden="true"><defs><pattern id="tn3-not-loaded" width="7" height="7" patternUnits="userSpaceOnUse">
            <path d="M0,7 L7,0" stroke="var(--line-strong)"/></pattern></defs></svg>
          <div className="tn3-data-pair" data-wide={!!slab.compare&&measured.width>=1160}>
            <section className="tn3-value-set"><p className="tn3-caption">{loaded?.read?"values":"slice"}: <code>{plan.caption}</code> · {loaded?.read?`${plan.counts.filter(count=>count!==1).join(" × ")||1} = ${plan.count} of ${tensor.numel} values`:`${plan.count} values not loaded`}{plan.capped?" · bounded window / first mapped block":""}</p>
              {loaded?.read&&<div className="tn3-legend" data-zero={scale.low<0&&scale.high>0}><ScaleLegend scale={scale} mode={domain.note?"max":mode} setMode={setMode} mean={null}/><span className="tn3-domain">{domain.note|| (windowOnly?"Scale from this window only":"scale: whole tensor")}</span></div>}
              {loaded?.read?.values.length&&loaded.read.values.every(value=>value===0)&&<p className="tn3-meta">All loaded values are 0.</p>}
              {drawPlanes(values,scale)}
            </section>
            {slab.compare&&<section className="tn3-delta"><h3>Measured Δ (current − comparison)</h3><p className="tn3-meta">{plan.caption}{delta?.changed.some(Boolean)?" · changed cells outlined; zero-Δ changes hatched":""}</p>
              {delta&&(delta.changed.some(Boolean)?<div className="tn3-legend" data-zero={deltaScale.low<0&&deltaScale.high>0}><span>Δ </span><ScaleLegend scale={deltaScale} mode={deltaMode} setMode={setDeltaMode} mean={null}/></div>:<p className="tn3-meta">No measured change in this slice: Δ = 0 for all {delta.values.length} values</p>)}
              {loaded?.deltaError&&<p role="alert">{loaded.deltaError}</p>}
              {drawPlanes(delta?.values??[],deltaScale,true)}
            </section>}
          </div>
          <output className="tn3-readout">{readout}{cursor.key===slab.key&&cursor.pinned?" · pinned":""}</output>
          <span className="visually-hidden" role="status" aria-live="polite" aria-atomic="true">{focused?`${plan.caption}; plane ${activePlane}, ${rows} by ${cols}; ${scale.label}; ${loaded?.read?.range?`selection range ${printed(loaded.read.range.min)} to ${printed(loaded.read.range.max)}; `:""}${readout}`:""}</span>
        </div>
        <p id="tn3-keys" className="tn3-meta">←/→ unit · ↑/↓ plane · Home/End · Enter pins · Esc text values · t exact slice · v 2D/3D.</p>
        <button onClick={() => openTensor(plan.selector)}>Open exact slice in Tensors</button>
      </>}
      {slab.group ? <section className="tn3-structure"><h3>Coupled (structural) · unit {unit}</h3>
        <svg viewBox="0 0 540 25" aria-hidden="true"><path d="M10,3 H530 M90,3 V25 M270,3 V25 M450,3 V25" fill="none" stroke="var(--line-strong)"/></svg>
        <div>{slab.group.members.slice(0,8).map(member=>{
          const start=member.offset+unit*member.block;
          return <button key={member.tensor+member.axis} onClick={()=>onTensor(member.tensor)}><strong>{member.tensor}</strong>
            <span>axis {member.axis}: {member.block===1?start:`${start}–${start+member.block-1}`}{member.repeat>1?` · ${member.repeat} blocks, period ${member.period}`:""}</span></button>;
        })}</div>{slab.group.members.length>8&&<p>Showing 8 of {slab.group.members.length} structural members. Use the group inspector for the full list.</p>}
        <p className="tn3-meta">These are structural mappings, not measured edit effects.</p>
      </section> : <p className="tn3-meta">{tensor.binding==="unbound"?"Not bound to the graph · no structural connections":tensor.binding==="unused"?"Unused by the graph · no structural connections":"Select a coupling group to trace structural connections."}</p>}
      {!slab.compare&&<p className="tn3-meta">Choose Compare with to see measured changes.</p>}
    </div>
  </section>;
}

export function TensorSlabValues({slab}: {slab: TensorSlab}) {
  const [cursor, setCursor] = useState(0);
  const {plan, loaded, tensor} = slab;
  if (!plan || !loaded?.read || !tensor) return null;
  const domain=valueDomain(loaded);
  const scale = scaleFor(tensor.dtype, domain.range, domain.note ? "max" : slab.mode, null, loaded.read.values, !domain.range);
  const cols = plan.counts.at(-1)!;
  const cells = {rows: plan.count/cols, cols, tileRows: 1, tileCols: 1, values: loaded.read.values, scale};
  const headers = {rows: Array.from({length: cells.rows}, (_, row) => plan.position(row*cols).slice(0,-1).join(",")),
    cols: Array.from({length: cols}, (_, col) => String(plan.ranges.at(-1)!.start+col)), corner: "axis indices"};
  return <section className="tn3-text"><h3>Exact slice values</h3><p className="an-meta">{plan.caption}</p>
    <ValueGrid cells={cells} cursor={cursor} onCursor={setCursor} onPin={setCursor} dense={false} tint={true} dtype={tensor.dtype}
      describe={index => `[${plan.position(index).join(", ")}]`} headers={headers} widths={valueGridWidths([cells.values],headers.cols,false)}/>
    <p className="an-meta">[{plan.position(Math.min(cursor,plan.count-1)).join(", ")}] = {printed(cells.values[Math.min(cursor,plan.count-1)])}</p>
  </section>;
}
