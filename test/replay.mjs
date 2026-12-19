// Offline replay of detector results. Each detection has a normalized box, an embedding
// and optionally a test-only truth ID. Never infer ground truth from a model match.
import { harness } from './app-harness.mjs';

export async function replay(frames,similarity) {
  const stats = {frames:0, faces:0, labelled:0, collisions:0, mismatches:0};
  const owners = new Map(), assignments = new Map(), last = new Map();
  let switches = 0, annotated = 0;
  const app = harness(msg => msg.type === 'embed' ? {faces:[msg.bitmap]} : {});
  app("newGroup('Replay');savePeople()");
  for (const {cut,faces} of frames) {
    if (cut) app('resetScene()');
    stats.frames++; stats.faces += faces.length;
    app('boxes=track(boxes,detections,true)',{detections:faces});
    for (const [i,face] of faces.entries()) {
      const match = app(`(() => {
        const scores=groupPeople().map(p=>[p.id,Math.max(...p.embeddings.map(e=>similarity(e,embedding)))]).sort((a,b)=>b[1]-a[1]);
        return {id:scores[0]?.[0],sim:scores[0]?.[1] || 0,second:scores[1]?.[1] || 0,sims:Object.fromEntries(scores)};
      })()`,{embedding:face.embedding,similarity});
      await app(`(async()=>{
        const t=boxes[index];
        observe(t,'human',match,frame);
        if (boxes[index]!==t || t.stale) return;
        t.state.count=(t.state.count || 0)+1;
        if (t.state.count!==4) return;
        const canvas={x:.2,y:.2,w:.6,h:.6,score:.95,embedding,match};
        await commitFace({group:curGroup,rev:revision,track:t,best:{canvas,q:1,npx:width,time:frame}});
      })()`,{index:i,frame:stats.frames,match,width:face.px});
    }
    const ids=app(`renderPeople();boxes.map(b=>b.pid)`);
    if (new Set(ids.filter(Boolean)).size < ids.filter(Boolean).length) stats.collisions++;
    ids.forEach((id,i)=>{
      if (!id) return;
      stats.labelled++;
      if (!app("cardRefs.get(pid).card.children[1].children[0].placeholder===personLabel(pid)",{pid:id})) stats.mismatches++;
      const truth=faces[i].truth;
      if (truth == null) return;
      annotated++;
      if (last.has(truth) && last.get(truth)!==id) switches++;
      last.set(truth,id);
      if (!owners.has(id)) owners.set(id,new Set());
      if (!assignments.has(truth)) assignments.set(truth,new Set());
      owners.get(id).add(truth); assignments.get(truth).add(id);
    });
  }
  const multiple = map => [...map.values()].filter(ids=>ids.size>1).length;
  return {...stats,records:app('people.length'),switches:annotated?switches:null,
    falseMerges:annotated?multiple(owners):null,duplicatePeople:annotated?multiple(assignments):null};
}
