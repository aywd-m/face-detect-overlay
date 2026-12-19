// Run the actual page logic with in-memory DOM and worker adapters. No camera, disk database or network.
import vm from 'node:vm';
import { readFileSync } from 'node:fs';
import * as identity from '../src/identity.js';
const source = readFileSync(new URL('../src/app.js',import.meta.url),'utf8')
  .replace(/^import .*$/gm,'').replaceAll('import.meta.url', JSON.stringify(import.meta.url));
const html = readFileSync(new URL('../index.html',import.meta.url),'utf8');
const noop = () => {};
class Element {
  value = ''; children = []; dataset = {}; style = {}; classList = {add:noop,remove:noop,toggle:noop};
  append(...items) { this.children.push(...items); }
  add(item) { this.append(item); }
  get length() { return this.children.length; }
  replaceChildren() { this.children = []; }
  addEventListener = noop; requestVideoFrameCallback = noop; showModal = noop; close = noop;
  getAttribute = noop; querySelector = noop; toDataURL = () => 'preview';
  getContext() { return new Proxy({}, {get:() => noop}); }
}
export function harness(reply = () => ({})) {
  const elements = new Map([...html.matchAll(/ id="([^"]+)"/g)].map(m => [m[1],new Element()]));
  elements.get('engine').value = 'human';
  elements.get('strict').value = html.match(/id="strict"[^>]+value="([.0-9]+)"/)[1];
  elements.get('autoCap').checked = true;
  const context = vm.createContext({
    ...identity, console, URL, performance, crypto, devicePixelRatio:1,
    document:{baseURI:'http://localhost/',getElementById:id => elements.get(id),createElement:() => new Element(),
      querySelector:noop,querySelectorAll:()=>[],createTextNode:s=>s},
    Option:Element, Image:Element, window:{}, localStorage:{getItem:noop,removeItem:noop},
    addEventListener:noop,setInterval:noop,setTimeout:noop,clearTimeout:noop,
    ResizeObserver:class { observe() {} }, confirm:()=>true, createImageBitmap:async x => x,
    Worker:class { async postMessage(msg) {
      const result = await reply(msg);
      this.onmessage({data:{id:msg.id,ok:true,faces:[],outliers:[],pairs:[],...result}});
    }}
  });
  vm.runInContext(source,context,{filename:'src/app.js'});
  return (code,values={}) => { Object.assign(context,values); return vm.runInContext(code,context); };
}
