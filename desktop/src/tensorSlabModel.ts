import {coordinates, elements, type Selector, type Tensor, type Value} from "./tensorSource";
import type {GraphNode, Group, Role} from "./navigatorSource";

export const slabCap = 10000;
export function cellText(value: Value | undefined) {
  if (typeof value !== "number" || !Number.isFinite(value)) return value === undefined ? "—" : String(value);
  if (value === 0) return Object.is(value,-0) ? "−0" : "0";
  const sign=value<0?"−":"+", magnitude=Math.abs(value);
  const fixed=sign+magnitude.toPrecision(4).replace(/^0\./,".");
  if(magnitude>=.001&&fixed.length<=8) return fixed;
  for(let digits=3;digits>=1;digits--) {
    const compact=sign+magnitude.toExponential(digits-1).replace("e+","e").replace("e-","e−");
    if(compact.length<=8) return compact;
  }
  return fixed;
}
type SlabTensor = Pick<Tensor, "name" | "shape"> & {roles?: Role[]};
export const outputAxis = (tensor: {roles?: Role[]}) => tensor.roles?.find(role => role.role === "out_unit" && role.axis !== null)?.axis ?? 0;

export function tensorWindow(tensor: SlabTensor, group: Group | undefined, unit: number, column = 0) {
  const {shape} = tensor;
  if (![1,2,4].includes(shape.length) || !shape.every(n => Number.isSafeInteger(n) && n > 0) || !Number.isSafeInteger(unit) || unit < 0) return null;
  const axis = outputAxis(tensor);
  const member = group?.members.find(member => member.tensor === tensor.name);
  const ranges = shape.map(stop => ({start: 0, stop}));
  const selectedAxis = member?.axis ?? axis;
  const begin = member ? member.offset + unit * member.block : unit;
  const block = member?.block ?? 1;
  if (selectedAxis >= shape.length || begin >= shape[selectedAxis] || begin < 0) return null;
  ranges[selectedAxis] = {start: begin, stop: Math.min(shape[selectedAxis], begin + block)};
  if (shape.length === 1) ranges[0] = {start: Math.floor(begin / slabCap) * slabCap, stop: Math.min(shape[0], (Math.floor(begin / slabCap) + 1) * slabCap)};
  if (shape.length === 2) {
    if (selectedAxis !== 1 && Number.isSafeInteger(column) && column >= 0 && column < shape[1]) ranges[1].start = column;
    ranges[0].stop = Math.min(ranges[0].stop, ranges[0].start + 16);
    ranges[1].stop = Math.min(ranges[1].stop, ranges[1].start + 64);
  }
  let budget = slabCap;
  for (let dim = shape.length - 1; dim >= 0; dim--) {
    const count = Math.min(ranges[dim].stop - ranges[dim].start, budget);
    ranges[dim].stop = ranges[dim].start + count;
    budget = Math.max(1, Math.floor(budget / count));
  }
  const counts = ranges.map(range => range.stop - range.start);
  const selector: Selector = {tensor: tensor.name, shape, index: Object.fromEntries(ranges.map((range, dim) => [dim, range]))};
  const spatial = shape.map((_, dim) => dim).filter(dim => dim !== selectedAxis);
  const colAxis = shape.length === 2 ? 1 : spatial.at(-1) ?? selectedAxis;
  const rowAxis = shape.length === 2 ? 0 : spatial.at(-2);
  const planeAxis = spatial.length > 2 ? spatial[0] : undefined;
  const caption = tensor.name + "[" + ranges.map((range, dim) => range.stop - range.start === 1 ? range.start :
    range.start === 0 && range.stop === shape[dim] ? ":" : `${range.start}:${range.stop}`).join(", ") + "]";
  return {selector, counts, ranges, axis, selectedAxis, planeAxis, rowAxis, colAxis, caption, count: elements(counts),
    capped: ranges.some((range, dim) => dim !== selectedAxis && range.stop - range.start < shape[dim]) || !!member && member.repeat > 1,
    position: (index: number) => coordinates(index, counts).map((n, dim) => n + ranges[dim].start),
    // Keep API row-major order even when the geometric axes are transposed.
    flat: (position: number[]) => position.reduce((index, n, dim) => index * counts[dim] + n - ranges[dim].start, 0),
  };
}

export type SlabWindow = NonNullable<ReturnType<typeof tensorWindow>>;
export function slabGeometry(plan: SlabWindow, reshape?: [number, number]) {
  const rows = reshape?.[0] ?? (plan.rowAxis === undefined ? 1 : plan.counts[plan.rowAxis]);
  const cols = reshape?.[1] ?? plan.counts[plan.colAxis];
  const axes = plan.counts.map((_,axis)=>axis).filter(axis => axis !== plan.rowAxis && axis !== plan.colAxis);
  const planes = plan.count / (rows*cols);
  return {rows, cols, planes, position(plane: number, row: number, col: number) {
    if (reshape) return plan.position(plane*rows*cols+row*cols+col);
    const position=plan.ranges.map(range=>range.start);
    coordinates(plane,axes.map(axis=>plan.counts[axis])).forEach((n,i)=>position[axes[i]]+=n);
    if(plan.rowAxis!==undefined) position[plan.rowAxis]+=row;
    position[plan.colAxis]+=col;
    return position;
  }};
}

export function unitRange(tensor: SlabTensor, limit = 2048) {
  const axis = outputAxis(tensor);
  const size = tensor.shape[axis];
  return {axis, size, selector: {tensor: tensor.name, index: {[axis]: {start: 0, stop: Math.min(size, limit)}}} as Selector,
    reduce: tensor.shape.map((_, dim) => dim).filter(dim => dim !== axis)};
}

export function coupledReshape(tensor: SlabTensor, group: Group | undefined, nodes: GraphNode[]): [number, number] | undefined {
  if (tensor.shape.length !== 2) return;
  const member = group?.members.find(member => member.tensor === tensor.name && member.axis === 1);
  if (!member) return;
  const outputs=new Map(nodes.flatMap(node=>node.outputs.map(output=>[output.value,output] as const)));
  for (const span of group!.spans) {
    const shape = outputs.get(span.value)?.shape;
    if (span.dim === 1 && shape?.length === 4 && shape[1] === group!.size && shape[2] * shape[3] === member.block)
      return [shape[2], shape[3]];
  }
}

export function axisLabel(tensor: SlabTensor, axis: number) {
  const role = tensor.roles?.find(role => role.axis === axis && role.provenance !== "unknown");
  if (role?.role === "out_unit") return "out";
  if (role?.role === "in_unit") return "in";
  const spatial = tensor.roles?.filter(role => role.role === "spatial").map(role => role.axis).sort();
  if (role?.role === "spatial" && spatial?.length === 2) return axis === spatial[0] ? "kh" : "kw";
  return role?.role === "channel" ? "channel" : `axis ${axis}`;
}

export function textOnRGB(red: number, green: number, blue: number) {
  const linear = [red,green,blue].map(value => value/255 <= .04045 ? value/255/12.92 : ((value/255+.055)/1.055)**2.4);
  return .2126*linear[0]+.7152*linear[1]+.0722*linear[2] > .179 ? "#000" : "#fff";
}
