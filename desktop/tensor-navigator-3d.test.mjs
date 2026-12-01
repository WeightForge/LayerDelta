import assert from "node:assert/strict";
import {after, test} from "node:test";
import {createServer} from "vite";
const vite = await createServer({server: {middlewareMode: true, ws: false}, appType: "custom", optimizeDeps: {noDiscovery: true, include: []}});
after(() => vite.close());
const {tensorWindow, coupledReshape, slabGeometry, textOnRGB, cellText} = await vite.ssrLoadModule("/src/tensorSlabModel.ts");
const tensor = (name, shape) => ({name, shape, roles: []});

test("readable cells keep small signed values and distinguish exact zero", () => {
  assert.deepEqual([0.00068924,-0.00060598,0,-0,0.1284].map(value=>cellText(value)),
    ["+6.89e−4","−6.06e−4","0","−0","+.1284"]);
});
test("convolution output 17 reads all eight actual input kernels, preserving exact indices", () => {
  const window = tensorWindow(tensor("weight", [24,8,3,3]), undefined, 17);
  assert.deepEqual(window.selector, {tensor: "weight", shape: [24,8,3,3], index: {0: {start:17,stop:18},1:{start:0,stop:8},2:{start:0,stop:3},3:{start:0,stop:3}}});
  assert.equal(window.count,72);
  assert.deepEqual(window.position(32),[17,3,1,2]);
});
test("the group column band uses member mapping rather than confusing channel 17 with classifier row 17", () => {
  const group = {members:[{tensor:"classifier.weight",axis:1,offset:0,block:49,period:49,repeat:1}]};
  const window = tensorWindow(tensor("classifier.weight",[10,1176]),group,17);
  assert.equal(window.count,490);
  assert.deepEqual(window.position(0),[0,833]);
  assert.deepEqual(window.position(489),[9,881]);
});
test("huge shapes produce only a bounded rectangular window and no dimension-sized arrays", () => {
  const window = tensorWindow(tensor("huge",[1000000,1000000,99,99]),undefined,999999);
  assert.ok(window.count <= 10000);
  assert.ok(window.capped);
  assert.deepEqual(window.position(0),[999999,0,0,0]);
});
test("classifier bands reshape only when the graph explicitly supplies matching spatial dimensions", () => {
  const group = {size:24,members:[{tensor:"classifier.weight",axis:1,block:49}],spans:[{value:"v6",dim:1}]};
  const nodes = [{outputs:[{value:"v6",shape:[1,24,7,7]}]}];
  assert.deepEqual(coupledReshape(tensor("classifier.weight",[10,1176]),group,nodes),[7,7]);
  assert.equal(coupledReshape(tensor("classifier.weight",[10,1176]),{...group,members:[{tensor:"classifier.weight",axis:1,block:50}]},nodes),undefined);
  assert.equal(coupledReshape(tensor("classifier.weight",[10,1176]),undefined,nodes),undefined);
});
test("the geometric planes cover the whole returned window even when the output axis is not zero", () => {
  const window=tensorWindow({...tensor("transposed",[8,24,3,3]),roles:[{axis:1,role:"out_unit"}]},undefined,17);
  const geometry=slabGeometry(window);
  assert.equal(geometry.planes,8);
  assert.deepEqual(geometry.position(3,1,2),[3,17,1,2]);
  assert.equal(window.flat(geometry.position(3,1,2)),32);
});
test("rank-1 reads a bounded row including the selected bias and rank-2 columns can advance", () => {
  assert.equal(tensorWindow(tensor("bias",[24]),undefined,17).count,24);
  const window=tensorWindow(tensor("matrix",[10,1176]),undefined,3,64);
  assert.equal(window.count,64);
  assert.deepEqual(window.position(0),[3,64]);
  assert.deepEqual(window.position(63),[3,127]);
});
test("cell text chooses black or white for strong contrast on both ramp endpoints and ground", () => {
  assert.equal(textOnRGB(255,194,122),"#000");
  assert.equal(textOnRGB(127,179,255),"#000");
  assert.equal(textOnRGB(17,18,20),"#fff");
});
