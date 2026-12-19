import test from 'node:test';
import assert from 'node:assert/strict';
import { humanOK, sfOK, candidate, vote } from '../src/identity.js';
import { harness } from './app-harness.mjs';

const face = {x:.2,y:.2,w:.1,h:.1,score:.91};
const match = {id:'a',sim:.94,second:.3,sims:{a:.94}};
const embed = {x:.2,y:.2,w:.6,h:.6,score:.91,embedding:[1],match};
function setup(worker) {
  const run=harness(worker);
  run(`
    const add = id => people.push({id,g:curGroup,name:'',embeddings:[[1]],sf:[{e:[1]}],videos:[]});
    newGroup('prior'); add('old'); newGroup('current'); add('a');add('b');savePeople();renderPeople();
    boxes=track([], [face,{...face,x:.7}],true);
    const job = t => ({group:curGroup,rev:revision,track:t,best:{canvas:document.createElement('canvas'),q:2,npx:60,time:4}});
  `,{face,match});
  return run;
}

test('per-video numbers survive deletion and match sidebar, overlay and details',()=>{
  const r=setup();
  assert.equal(r("personLabel('a')"),'Face 1');
  r("people.splice(1,1);add('c');savePeople();renderPeople();openDetail('b')");
  assert.equal(r("personLabel('b')"),'Face 2');
  assert.equal(r("cardRefs.get('b').card.children[1].children[0].placeholder"),'Face 2');
  assert.equal(r("$('dName').placeholder"),'Face 2');
  assert.equal(r("personLabel('c')"),'Face 3');
});
test('reject close runners-up, high strictness and conflicting models',()=>{
  assert.equal(humanOK({...match,second:.91},.6),false);
  assert.equal(humanOK(match,.95),false);
  const s={p:{id:'b'},sim:.48,second:.16};
  assert.equal(sfOK(s,.6),true); assert.equal(sfOK(s,.9),false);
  assert.equal(candidate(match,s,.6),null);
});
test('paused repeats and interrupted readings do not count as two frames',()=>{
  const t={};
  assert.equal(vote(t,'a',1),false);assert.equal(vote(t,'a',1),false);
  vote(t,null);assert.equal(vote(t,'a',2),false);assert.equal(vote(t,'a',3),true);
});
test('co-visible tracks and previous groups cannot share identities',()=>{
  const r=setup();
  assert.equal(r("bindTrack(boxes[0],'old')"),false);
  r("observe(boxes[0],'human',match,1);observe(boxes[0],'human',match,2)");
  assert.equal(r("boxes[0].pid"),'a');
  assert.equal(r("bindTrack(boxes[1],'a')"),false);
  assert.equal(r("boxes.shift();bindTrack(boxes[0],'a')"),false);
});
test('same position after disappearance does not inherit a name',()=>{
  const r=setup();
  r("bindTrack(boxes[0],'a');boxes=track(boxes,[],true);boxes=track(boxes,[face],true)");
  assert.equal(r('boxes[0].pid'),null);
  r("$('score').checked=true;boxes=track(boxes,[face],true);draw()");
});
test('stale and contradicted tracks drop the identity',()=>{
  const r=setup();
  r("bindTrack(boxes[0],'a'); boxes=track(boxes,[{...face,stale:true}],true); boxes=track(boxes,[face],true)");
  assert.equal(r('boxes[0].pid'),null);
  r("bindTrack(boxes[0],'a');observe(boxes[0],'human',{...match,id:'b',sims:{a:.1}},3)");
  assert.equal(r('boxes[0].pid'),null);
});
test('cleanup never auto-merges even if scores are identical',async()=>{
  const r=setup(()=>({pairs:[['a','b',1]]}));
  await r("ready=true;cleanup(true)");
  assert.equal(r('people.length'),3);
  assert.equal(r("$('review').children.length"),1);
});
test('manual merge is reversible and respects locks and co-visibility',()=>{
  const r=setup();
  r("openDetail('a');$('dMergeWith').value='b';$('dMerge').onclick()");
  assert.equal(r('people.length'),2);
  r("$('dUndo').onclick()");
  assert.equal(r('people.length'),3);
  assert.equal(r("groupPeople()[0].embeddings.length"),1);
  r("$('dLock').checked=true;$('dLock').onchange();$('dMergeWith').value='b';$('dMerge').onclick()");
  assert.equal(r('people.length'),3);
  r("$('dLock').checked=false;$('dLock').onchange();bindTrack(boxes[0],'a');bindTrack(boxes[1],'b');$('dMergeWith').value='b';$('dMerge').onclick()");
  assert.equal(r('people.length'),3);
});
test('different person invalidates pending work and refuses the previous match',async()=>{
  const r=setup(()=>({faces:[embed]}));
  r("bindTrack(boxes[0],'a');openDetail('a');$('dSplit').onclick()");
  assert.equal(r("allowed(boxes[0],'a')"),false);
  await r('commitFace(job(boxes[0]))');
  assert.equal(r('groupPeople().length'),3);
  assert.notEqual(r('boxes[0].pid'),'a');
});
test('late save cannot write to a new group',async()=>{
  const r=setup(()=>({faces:[embed]}));
  const pending=r('commitFace(job(boxes[0]))');
  r("switchSource();newGroup('other')");
  await pending;
  assert.equal(r('groupPeople().length'),0);
});
test('weak or conflicting captures cannot replace the assigned thumbnail',async()=>{
  const r=setup(()=>({faces:[{...embed,match:{...match,id:'b'}}]}));
  r("groupPeople()[0].thumb='original';bindTrack(boxes[0],'a')");
  await r('commitFace(job(boxes[0]))');
  assert.equal(r('groupPeople()[0].thumb'),'original');
});

test('two people switching positions across a cut keep distinct records',async()=>{
  const {replay} = await import('./replay.mjs');
  const person = (truth,x) => ({...face,x,truth,px:64,embedding:[truth]});
  const frames = Array.from({length:10},(_,i)=>({cut:i===5,
    faces:[person(1,i<5?.2:.7),person(2,i<5?.7:.2)]}));
  const stats = await replay(frames,(a,b)=>a[0]===b[0]?.96:.3);
  assert.equal(stats.records,2);
  assert.ok(stats.labelled>=10);
  for (const key of ['switches','falseMerges','duplicatePeople','collisions','mismatches']) assert.equal(stats[key],0,key);
});

test('default strictness rejects the observed cross-shot scores',()=>{
  const r=setup();
  for (const sim of [.7,.85,.86,.78,.66,.67,.72,.66,.68,.68]) {
    r("observe(boxes[0],'human',{...match,sim},++lastFrame)",{sim});
    assert.equal(r('boxes[0].pid'),null);
  }
});
test('a locked person cannot gain samples or have their photo overwritten',async()=>{
  const r=setup(()=>({faces:[embed]}));
  r("bindTrack(boxes[0],'a');Object.assign(groupPeople()[0],{locked:true,thumb:'old'})");
  await r('commitFace(job(boxes[0]))');
  assert.equal(r("groupPeople()[0].thumb"),'old');
  assert.equal(r("groupPeople()[0].embeddings.length"),1);
});
test('repeated weaker readings force re-verification after a track jump',()=>{
  const r=setup();
  r("bindTrack(boxes[0],'a');observe(boxes[0],'human',{...match,sim:.67,sims:{a:.67}},2)");
  assert.equal(r('boxes[0].pid'),'a');
  r("observe(boxes[0],'human',{...match,sim:.67,sims:{a:.67}},3)");
  assert.equal(r('boxes[0].pid'),null);
});

test('new tracks for sightings 2/4 and 5/6 reuse their records, with a separate seventh face', async () => {
  // Synthetic vectors approximate the independent model's observed cross-angle scores.
  const axes = [0,1,2,1,3,3,4];
  const vectors = axes.map((axis,index) => {
    const v = Array(128).fill(0);
    const score = index === 3 ? .85 : index === 5 ? .79 : 1;
    v[axis] = score; v[10+index] = Math.sqrt(1-score*score);
    return v;
  });
  const r = harness(msg => {
    if (msg.type === 'verify') return {emb:vectors[msg.bitmap.index]};
    return {faces:[{...embed,match:{sim:.78,second:.68,id:'uncertain'}}]};
  });
  r("newGroup('current'); savePeople()",{face});
  const labels = [];
  for (let i=0;i<axes.length;i++) {
    await r(`resetScene();boxes=track([],[face],true);
      commitFace({group:curGroup,rev:revision,track:boxes[0],
        best:{canvas:document.createElement('canvas'),target:{},wide:{index},npx:60,q:1,time:1},
        other:{target:{},wide:{index},time:2}})`,{index:i});
    labels.push(r('personLabel(boxes[0].pid)'));
  }
  assert.deepEqual(labels,['Face 1','Face 2','Face 3','Face 2','Face 4','Face 4','Face 5']);
  assert.equal(r('people.length'),5);
});

test('a single verification frame cannot confirm a repeat or create an extra record',async()=>{
  const r=setup(msg => msg.type==='verify'?{emb:[1,0]}:{faces:[{...embed,match:null}]});
  r("groupPeople()[0].sf=[{e:[1,0]}];groupPeople()[1].sf=[{e:[0,1]}]");
  await r("const j=job(boxes[0]);j.best.target={};j.best.wide={};j.other={...j.best};commitFace(j)");
  assert.equal(r('boxes[0].pid'),null);
  assert.equal(r('boxes[0].upid'),'a');
  assert.equal(r('groupPeople().length'),2);
});

test('two different secondary matches cannot assign or modify either record',async()=>{
  const r=setup(msg => msg.type==='verify'?{emb:msg.bitmap.vector}:{faces:[{...embed,match:null}]});
  r("groupPeople()[0].sf=[{e:[1,0]}];groupPeople()[1].sf=[{e:[0,1]}]");
  await r(`const j=job(boxes[0]);j.best.target={};j.best.wide={vector:[1,0]};
    j.other={target:{},wide:{vector:[0,1]},time:2};commitFace(j)`);
  assert.equal(r('boxes[0].pid'),null);
  assert.equal(r('groupPeople().length'),2);
  assert.ok(r('people.every(p=>p.embeddings.length===1 && p.sf.length===1)'));
});
