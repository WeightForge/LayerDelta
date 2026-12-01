// The one-use launcher URL stays in this process; never write it to evidence or tool output.
import {spawn} from "node:child_process";
import {createInterface} from "node:readline";
import {mkdir, writeFile} from "node:fs/promises";
import {fileURLToPath} from "node:url";
import assert from "node:assert/strict";
import {chromium} from "../.layerdelta/navigator-3d-qa/node_modules/playwright-core/index.mjs";

const python = process.argv[2] ?? process.env.LAYERDELTA_PYTHON ?? "python";
const server = spawn(python, ["desktop/tensor-navigator-preview.py", "--workspace", ".layerdelta/v06-preview", "--port", "5189", "--stdio", "--seed-edited"], {stdio:["pipe","pipe","pipe"], windowsHide:true});
const browser = await chromium.launch({executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe", headless:true});
try {
  const entry = await new Promise((resolve,reject) => {
    const timer = setTimeout(() => reject(new Error("Preview startup timed out")), 120000);
    const lines = createInterface({input:server.stdout});
    lines.once("line", line => {clearTimeout(timer); try {resolve(JSON.parse(line).url);} catch {reject(new Error("Preview startup did not return a session"));}});
    server.once("exit", () => {clearTimeout(timer); reject(new Error("Preview exited before startup"));});
  });
  const page = await browser.newPage({viewport:{width:1366,height:768},colorScheme:"dark"});
  const errors=[];
  const requests=[];
  page.on("pageerror", error => errors.push(error.message));
  page.on("request",request=>{
    if(request.method()==="POST"&&/\/(read-tensor|stats|diff)$/.test(new URL(request.url()).pathname)&&request.headers()["x-tensor-qa"]!=="verification") {
      const body=request.postDataJSON();requests.push({operation:new URL(request.url()).pathname.split("/").at(-1),selector:body.selector,max_elems:body.max_elems,limit:body.limit});
    }
  });
  await page.goto(entry).catch(()=>{throw new Error("Human preview navigation failed");});
  const architecture=()=>new URL(page.url());
  const folder=new URL("./evidence/tensor-navigator-3d/",import.meta.url);
  await mkdir(folder,{recursive:true});
  async function ready() {await page.locator(".tn3-value-set [data-cell]").first().waitFor();await page.getByText("Loading checkpoint values…",{exact:true}).waitFor({state:"hidden"});}
  async function api(operation,body,checkpoint=architecture().searchParams.get("ckpt")) {
    return page.evaluate(async({operation,body,checkpoint})=>{
      const session=JSON.parse(sessionStorage.getItem("layerdelta-session"));
      const response=await fetch(`/api/v1/projects/${session.project_id}/checkpoints/${checkpoint}/${operation}`,{
        method:"POST",headers:{"Content-Type":"application/json","X-CSRF-Token":session.csrf,"X-Tensor-QA":"verification"},body:JSON.stringify(body)});
      if(!response.ok)throw new Error("Independent API verification failed");
      return (await response.json()).result;
    },{operation,body,checkpoint});
  }
  await page.locator(".tn3-planes text").first().waitFor();
  await page.getByText("Loading checkpoint values…",{exact:true}).waitFor({state:"hidden"});
  assert.equal(await page.locator(".tn3-planes text").count(),72);
  const selector = {tensor:"features.block2.conv.weight",shape:[24,8,3,3],index:{0:[17]}};
  const actual=(await api("read-tensor",{selector,max_elems:10000,include_range:true})).values;
  const whole=await api("read-tensor",{selector:{tensor:selector.tensor},max_elems:1,include_range:true});
  const displayed=await page.locator(".tn3-planes g title").allTextContents();
  assert.equal(displayed.length,72);
  assert.deepEqual(displayed.map(title=>Number(title.split(" = ")[1])),actual);
  assert.ok(actual.some(value=>value<0)&&actual.some(value=>value>0));
  assert.equal(requests.filter(request=>request.operation==="stats").length,1);
  assert.equal(requests.filter(request=>request.operation==="read-tensor"&&request.max_elems===1).length,1);
  assert.equal(requests.filter(request=>request.operation==="read-tensor"&&request.max_elems===10000).length,1);
  const initialScale=await page.locator('.tn3-value-set .tb-legend').getAttribute("aria-label");
  const visible=await page.locator(".tn3-value-set .tn3-planes").evaluate(element=>{
    const rect=element.getBoundingClientRect(),viewport=element.closest(".tn3-scroll").getBoundingClientRect();
    return {top:rect.top,bottom:rect.bottom,viewportTop:viewport.top,viewportBottom:viewport.bottom};
  });
  await page.screenshot({path:fileURLToPath(new URL("live-kernels-1366.png",folder))});
  assert.ok(visible.top>=visible.viewportTop&&visible.bottom<=visible.viewportBottom,"all 8 planes fit at 1366x768: "+JSON.stringify(visible));
  const contrast=await page.locator(".tn3-value-set [data-cell]").evaluateAll(cells=>{
    const canvas=document.createElement("canvas");canvas.width=canvas.height=1;const ctx=canvas.getContext("2d");
    const luminance=color=>{ctx.fillStyle=color;ctx.fillRect(0,0,1,1);const linear=[...ctx.getImageData(0,0,1,1).data].slice(0,3).map(v=>v/255<=.04045?v/255/12.92:((v/255+.055)/1.055)**2.4);return .2126*linear[0]+.7152*linear[1]+.0722*linear[2];};
    return cells.map(cell=>{const text=cell.querySelector("text"),path=cell.querySelector("path"),rect=path.getBoundingClientRect();
      const a=luminance(getComputedStyle(text).fill),b=luminance(getComputedStyle(path).fill);
      return {ratio:(Math.max(a,b)+.05)/(Math.min(a,b)+.05),width:rect.width,height:rect.height};});
  });
  assert.ok(contrast.every(cell=>cell.ratio>=4.5&&cell.width>=36&&Math.abs(cell.width-cell.height)<.1),"readable square cells and actual fill/text contrast");
  const initial=architecture();
  const start=requests.length;
  await page.locator(".tn3-scene").focus();await page.keyboard.press("ArrowRight");await ready();
  assert.equal(architecture().searchParams.get("u"),"18");
  assert.equal(await page.locator('.tn3-value-set .tb-legend').getAttribute("aria-label"),initialScale);
  await page.keyboard.press("ArrowLeft");await ready();
  await page.keyboard.press("ArrowDown");
  assert.match(await page.locator(".tn3-readout").innerText(),/^\[17, 1, 0, 0\]/);
  await page.keyboard.press("Enter");assert.match(await page.locator(".tn3-readout").innerText(),/pinned/);
  await page.keyboard.press("Escape");
  assert.equal(await page.evaluate(()=>document.activeElement?.getAttribute("aria-label")),"Tensor values");
  await page.locator(".tn3-scene").focus();
  assert.equal(requests.slice(start).filter(request=>request.operation==="stats"||request.max_elems===1).length,0,"unit navigation reuses cached overview and range");
  await page.keyboard.press("v");
  assert.ok(await page.locator(".an-viewport").evaluate(element=>element===document.activeElement),"v focuses the new 2D canvas");
  assert.equal(architecture().searchParams.get("view"),null);
  assert.equal(architecture().searchParams.get("sel"),initial.searchParams.get("sel"));
  assert.equal(architecture().searchParams.get("u"),"17");
  await page.keyboard.press("v");await ready();
  assert.ok(await page.locator(".tn3-scene").evaluate(element=>element===document.activeElement),"v focuses the new 3D canvas");
  assert.match(await page.locator(".tn3-scene").getAttribute("aria-label"),/±0\.3 p99/);
  assert.equal(await page.locator(".tn3-axes").getByText("out 17",{exact:true}).count(),1);
  const comparisonOptions=await page.getByLabel("Compare with",{exact:true}).locator("option").evaluateAll(options=>options.map(option=>({value:option.value,text:option.textContent})));
  const comparison=comparisonOptions.find(option=>option.text.includes("zero-channel17-with-unbound"))?.value;
  assert.ok(comparison,"real zeroed comparison checkpoint registered");
  await page.getByLabel("Compare with",{exact:true}).selectOption(comparison);await ready();
  assert.equal(await page.locator('.tn3-delta [data-changed="true"]').count(),72);
  const difference=await api("diff",{selector,other:architecture().searchParams.get("ckpt"),values:true,unit_axis:null,max_elems:10000,include_range:true},comparison);
  assert.deepEqual((await page.locator(".tn3-delta g title").allTextContents()).map(title=>Number(title.split(" = ")[1])),difference.values);
  await page.setViewportSize({width:2400,height:900});
  await page.waitForFunction(()=>document.querySelector(".tn3-data-pair")?.getAttribute("data-wide")==="true");
  assert.ok(await page.locator(".tn3-data-pair").evaluate(element=>element.children[0].getBoundingClientRect().right<element.children[1].getBoundingClientRect().left),"wide canvas places matching sets beside each other");
  await page.screenshot({path:fileURLToPath(new URL("wide-comparison.png",folder))});
  await page.setViewportSize({width:1366,height:768});
  await page.waitForFunction(()=>document.querySelector(".tn3-data-pair")?.getAttribute("data-wide")==="false");
  await page.locator(".tn3-scene").focus();await page.keyboard.press("ArrowDown");
  assert.match(await page.locator(".tn3-readout").innerText(),/Δ/);
  assert.equal(await page.locator('.tn3-value-set figure[data-focused="true"]').count(),1);
  assert.equal(await page.locator('.tn3-delta figure[data-focused="true"]').count(),1);
  await page.locator(".tn3-delta").scrollIntoViewIfNeeded();
  await page.screenshot({path:fileURLToPath(new URL("measured-delta.png",folder))});
  await page.locator(".tn3-scene").focus();await page.keyboard.press("ArrowLeft");await ready();
  await page.getByText("No measured change in this slice: Δ = 0 for all 72 values",{exact:true}).waitFor();
  assert.equal(await page.locator('.tn3-delta [data-changed="true"]').count(),0);
  assert.ok((await page.locator(".tn3-delta text").allTextContents()).every(text=>text==="0"));
  assert.doesNotMatch(await page.locator(".tn3-delta").innerText(),/changed cells outlined/);
  await page.locator(".tn3-delta").scrollIntoViewIfNeeded();
  await page.screenshot({path:fileURLToPath(new URL("no-change-delta.png",folder))});
  await page.locator(".tn3-scene").focus();await page.keyboard.press("ArrowRight");await ready();
  await page.locator(".tn3-toolbar select").selectOption("classifier.weight");await ready();
  assert.equal(await page.locator(".tn3-value-set [data-cell]").count(),490);
  const bandSelector={tensor:"classifier.weight",shape:[10,1176],index:{0:{start:0,stop:10},1:{start:833,stop:882}}};
  const band=(await api("read-tensor",{selector:bandSelector,max_elems:10000,include_range:true})).values;
  assert.deepEqual((await page.locator(".tn3-value-set g title").allTextContents()).map(title=>Number(title.split(" = ")[1])),band);
  await page.locator(".tn3-scroll").evaluate(element=>element.scrollTop=0);
  await page.screenshot({path:fileURLToPath(new URL("classifier-window.png",folder))});
  const beforeReshape=requests.length;
  await page.getByRole("button",{name:"Show as 7×7 per output",exact:true}).click();
  assert.equal(await page.locator(".tn3-value-set figure").count(),10);
  assert.equal(await page.locator(".tn3-value-set [data-cell] text").count(),490,"every readable classifier cell prints its value");
  assert.ok((await page.locator(".tn3-value-set [data-cell] text").allTextContents()).every(text=>text.length>0&&text.length<=8));
  assert.deepEqual((await page.locator(".tn3-value-set g title").allTextContents()).map(title=>Number(title.split(" = ")[1])),band);
  assert.equal(requests.length,beforeReshape,"reshaping does not fetch again");
  await page.locator(".tn3-value-set").scrollIntoViewIfNeeded();
  await page.screenshot({path:fileURLToPath(new URL("classifier-band.png",folder))});
  await page.getByRole("textbox",{name:"Search modules, operations and tensors",exact:true}).fill("classifier.weight");
  await page.locator('[data-outline-row="tensor:classifier.weight"]').click();await ready();
  assert.equal(await page.locator(".tn3-value-set [data-cell]").count(),64);
  await page.getByRole("spinbutton",{name:"out index",exact:true}).fill("3");await ready();
  await page.getByRole("spinbutton",{name:"Columns from",exact:true}).fill("64");await ready();
  const rowWindow=(await api("read-tensor",{selector:{tensor:"classifier.weight",index:{0:[3],1:{start:64,stop:128}}},max_elems:10000,include_range:true})).values;
  assert.deepEqual((await page.locator(".tn3-value-set g title").allTextContents()).map(title=>Number(title.split(" = ")[1])),rowWindow);
  await page.screenshot({path:fileURLToPath(new URL("matrix-window.png",folder))});
  await page.goto(initial.href);await ready();
  await page.getByLabel("Compare with",{exact:true}).selectOption("");
  await page.locator(".tn3-toolbar select").selectOption(selector.tensor);await ready();
  await page.getByRole("button",{name:"Open exact slice in Tensors",exact:true}).click();
  await page.locator("#tb-selector").waitFor();
  await page.getByRole("button",{name:/^Values(?:\s|$)/}).click();
  const inspectorGrid=page.locator('.tb-inspector .tb-value-scroll');
  await inspectorGrid.locator('[role="gridcell"]').first().waitFor();
  const inspectorValues=new Map();
  const dimensions=await inspectorGrid.evaluate(grid=>({width:grid.clientWidth,total:grid.scrollWidth}));
  for(let left=0;left<dimensions.total+dimensions.width;left+=Math.max(1,dimensions.width/2)) {
    await inspectorGrid.evaluate((grid,left)=>grid.scrollLeft=left,left);
    await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
    for(const title of await inspectorGrid.locator('[role="gridcell"]').evaluateAll(cells=>cells.map(cell=>cell.title))) {
      const match=/^\[([^\]]+)\] = (\S+)/.exec(title);
      if(match)inspectorValues.set(match[1].split(",").map(Number).join(","),Number(match[2]));
    }
  }
  assert.equal(inspectorValues.size,72,"existing Inspector exposes all 72 exact indexed values");
  assert.deepEqual(actual.map((_,index)=>inspectorValues.get([17,Math.floor(index/9),Math.floor(index%9/3),index%3].join(","))),actual);
  assert.ok(await page.getByText("scale: this selection",{exact:true}).isVisible());
  await page.screenshot({path:fileURLToPath(new URL("tensor-inspector-agreement.png",folder))});
  await page.route("**/read-tensor",async route=>{
    const response=await route.fetch();const body=await response.json();
    if(body.result?.tensor===selector.tensor&&body.result.range)body.result.range=whole.range;
    await route.fulfill({response,json:body});
  });
  await page.reload();await page.locator('.tensor-browser .tb-legend').first().waitFor();
  await page.waitForFunction(expected=>[...document.querySelectorAll('.tensor-browser .tb-legend')].some(legend=>legend.getAttribute("aria-label")===expected),initialScale);
  await page.unroute("**/read-tensor");
  for(const width of [1280,1366]) {
    await page.setViewportSize({width,height:width===1280?800:768});await page.goto(initial.href);await ready();
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),`no page overflow at ${width}`);
    assert.ok(await page.locator(".tn3-value-set .tn3-planes").evaluate(element=>element.getBoundingClientRect().bottom<=element.closest(".tn3-scroll").getBoundingClientRect().bottom),`all kernel planes fit at ${width}`);
    await page.screenshot({path:fileURLToPath(new URL(`laptop-${width}.png`,folder))});
  }
  await page.emulateMedia({reducedMotion:"reduce",colorScheme:"light"});await page.reload();await ready();
  await page.screenshot({path:fileURLToPath(new URL("light-reduced-motion.png",folder))});
  const unbound=new URL(initial);unbound.searchParams.set("ckpt",comparison);unbound.searchParams.set("sel","tensor:classifier.extra");unbound.searchParams.delete("u");
  await page.goto(unbound.href);await ready();
  await page.getByText("Not bound to the graph · no structural connections",{exact:true}).waitFor();
  const extra=await api("read-tensor",{selector:{tensor:"classifier.extra"},max_elems:10000,include_range:true});
  assert.deepEqual(extra.values,[0,1,-1]);
  assert.deepEqual((await page.locator(".tn3-value-set g title").allTextContents()).map(title=>Number(title.split(" = ")[1])),extra.values);
  assert.deepEqual(await page.locator(".tn3-value-set text").allTextContents(),["0","+1.000","−1.000"]);
  await page.screenshot({path:fileURLToPath(new URL("unbound-values.png",folder))});
  await page.route("**/read-tensor",route=>route.request().postDataJSON().max_elems>1?route.fulfill({status:503,json:{error:{code:"qa-unavailable"}}}):route.continue());
  await page.goto(initial.href);await page.getByRole("button",{name:"Retry values",exact:true}).waitFor();
  assert.equal(await page.locator(".tn3-value-set [data-cell]").count(),72,"read errors retain tensor geometry");
  assert.match(await page.locator(".tn3-caption").innerText(),/72 values not loaded/);
  assert.equal(await page.locator(".tn3-value-set [data-cell] text").count(),0);
  assert.equal(await page.locator(".tn3-value-set .tn3-legend").count(),0);
  await page.screenshot({path:fileURLToPath(new URL("read-error.png",folder))});
  await page.unroute("**/read-tensor");await page.getByRole("button",{name:"Retry values",exact:true}).click();await ready();
  const defaultView=new URL(initial);defaultView.searchParams.delete("view");
  await page.goto(defaultView.href);await page.getByRole("button",{name:"3D",exact:true}).waitFor();
  assert.equal(await page.getByRole("button",{name:"2D",exact:true}).getAttribute("aria-pressed"),"true");
  const noParameter=new URL(defaultView);noParameter.searchParams.set("sel","node:n1");
  await page.goto(noParameter.href);await page.getByText("3D shows tensors. Select a module with parameters.",{exact:true}).waitFor();
  assert.ok(await page.getByRole("button",{name:"3D",exact:true}).isDisabled());
  assert.ok(requests.filter(request=>request.max_elems!==undefined).every(request=>request.max_elems<=10000));
  assert.deepEqual(errors,[]);
  await writeFile(new URL("live-check.json",folder),JSON.stringify({kind:"real human-session API verification",values:actual.length,bandValues:band.length,
    tensor:selector.tensor,shape:[24,8,3,3],unit:17,negative:actual.filter(value=>value<0).length,positive:actual.filter(value=>value>0).length,
    changedCells:difference.changed.filter(Boolean).length,initialScale,visible,minimumContrast:Math.min(...contrast.map(cell=>cell.ratio)),requestCaps:10000,requests,errors},null,2)+"\n");
  console.log("Live Chrome/API verification passed: 72 kernels, 490 classifier-band values, measured delta, Inspector agreement, domain labels, keyboard, layouts, unbound and retry states.");
} finally {await browser.close();server.kill();}
