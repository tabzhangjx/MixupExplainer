'use strict';
const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const project = document.documentElement.dataset.project;
const panel = $('#demo');
const set = (id, value) => { $('#'+id).textContent=value; };
function updateDemo(input){
  const n=Number(input);
  panel.dataset.state=n;
  $$('.segment button').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.state)===n));
  if(project==='mix'){
    set('context', ['Original','Isolated','Donor'][n]);
    set('explain',[
      'The highlighted house sits inside its original network. The predictor normally sees both the house and its surroundings.',
      'Removing the background preserves six edges but changes the input the predictor sees. No prediction is simulated here.',
      'The blue house keeps all six edges. One dashed link joins it to a background borrowed from another graph.'
    ][n]);
  }else if(project==='conf'){
    set('conf',['0.8595','0.5346','0.0411'][n]);
    set('explain',[
      'With no noise, the selected edges trace the whole reference cycle. Confidence is 0.8595 in this example.',
      'At noise 0.10 the five edges still trace the reference cycle. Confidence has already fallen by 38% from the clean case.',
      'At noise 0.20 the selected edges move off the cycle. The confidence is 0.0411. The drawing is schematic.'
    ][n]);
  }else if(project==='reg'){
    const total=8+n,a=Math.abs(total-9),b=Math.abs(total-15);
    set('sum',total); set('roof',n); set('readout',n+' / 10');
    [a,b].forEach((v,i)=>{
      set('d'+(i+1),'Δ '+v);
      $('#dist'+i).setAttribute('width',160*v/9);
      $('#dist'+i).classList.toggle('pale',v>Math.min(a,b));
    });
    set('explain','The four lower nodes sum to 8. With a roof value of '+n+', the target is '+total+(a===b?' and both neighbors are equally close.':' and the graph labeled '+(a<b?9:15)+' is closer.'));
  }else{
    const s=n/5;
    set('readout',n+' / 5');
    set('proposal',s.toFixed(2));set('noise',(1-s).toFixed(2));
    $('#coef0').setAttribute('width',158*s);
    $('#coef1').setAttribute('width',158*(1-s));
    panel.style.setProperty('--mask',.18+.82*s);
    panel.style.setProperty('--bgnet',1-.75*s);
    set('explain','A grade of '+n+' out of 5 gives the proposed mask a coefficient of '+s.toFixed(1)+' and the noise term a coefficient of '+(1-s).toFixed(1)+'.');
  }
}
$$('.segment button').forEach(b=>b.addEventListener('click',()=>updateDemo(b.dataset.state)));
$('#slider')?.addEventListener('input',e=>updateDemo(e.target.value));
updateDemo($('#slider')?.value??panel.dataset.state);

const other=$('#other');
document.addEventListener('click',e=>{if(!other.contains(e.target)||e.target.closest('a'))other.open=false;});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&other.open){other.open=false;other.querySelector('summary').focus();}});
const modal=$('#figure');
$('#zoom').addEventListener('click',()=>modal.showModal());
modal.addEventListener('click',e=>{if(e.target===modal||e.target.closest('button'))modal.close();});

const selector=$('#baseline');
const originalUrl=$('#origin').href.split('#')[0];
function compare(){
  $$('.comparison').forEach(c=>{c.hidden=c.dataset.index!==selector.value;});
  const random=project==='llm'&&selector.value==='1';
  set('origin',random?'Table 2':'Table 1');
  $('#origin').href=originalUrl+'#page='+(random?8:project==='conf'?6:7);
}
selector.addEventListener('change',compare);compare();
const ds=$('#dataset'), method=$('#methodname'), duration=$('#runlength');
const originalHint=$('#runhint').textContent;
function updateCommands(){
  const d=ds.value,short=duration.value==='short',mix=project==='mix',llm=project==='llm';
  let hint=originalHint;
  if(mix){
    const ba=d==='ba2motifs',node=!ba&&d!=='mutag';
    [...method.options].forEach(o=>{
      o.disabled=(['mixupgnnexplainer','mixuppgexplainer'].includes(o.value)&&!ba)||(o.value==='mixupsftgnnexplainer'&&!node);
    });
    if(method.selectedOptions[0]?.disabled)method.value='mixupsftpgexplainer';
    hint='The predictor is bundled. '+(short?'This run uses the first 24 targets and skips saved benchmark JSON.':'This run uses the selected JSON configuration and all targets.');
  }else if(project==='reg'){
    hint='Place '+(d==='crippen'?'crippen_train.pkl and crippen_test.pkl':d+'.pkl')+' in data/dataset/. The CPU check below uses a separate generated fixture.';
  }else{
    const f={ba2motif:'ba2motif.pkl',mutag:'Mutagenicity.pkl',benzene:'dataverse_files/benzene.npz',alca:'dataverse_files/alkane_carbonyl.npz',flca:'dataverse_files/fluoride_carbonyl.npz'};
    hint='Input file  ·  data/dataset/'+f[d]+'. '+(llm?(method.value==='reference'?'Reference uses edge labels. No LLM requests.':'Random uses seeded noise. No LLM requests.'):'Use a fresh data root to preserve earlier checkpoints.');
  }
  const args=['python run.py explain --dataset',d,llm?'--grader':'--explainer',method.value];
  if(project==='conf'&&method.value.startsWith('CONF'))args.push('--weight 100');
  if(short){
    args.push('--epochs 1');
    if(mix)args.push('--limit 24');
    args.push('--seeds 7 17 27');
  }
  const train=mix?'':'python run.py train --dataset '+d+(short?' --epochs 1':'')+' --seed 42\n';
  set('command',train+args.join(' '));set('runhint',hint);
}
[ds,method,duration].forEach(el=>el.addEventListener('change',updateCommands));updateCommands();
let timeout;
$$('[data-copy]').forEach(button=>button.addEventListener('click',async()=>{
  const el=$('#'+button.dataset.copy), msg=$('.notice');
  try{
    await navigator.clipboard.writeText(el.textContent);
    msg.textContent='Copied to clipboard';
  }catch{
    const range=document.createRange();range.selectNodeContents(el);
    const sel=getSelection();sel.removeAllRanges();sel.addRange(range);
    msg.textContent='Text selected. Use your copy shortcut.';
  }
  msg.classList.add('show');clearTimeout(timeout);
  timeout=setTimeout(()=>msg.classList.remove('show'),2400);
}));
const toc=$$('nav a');
function updateActive(){
  const active=toc.filter(link=>$(link.hash).getBoundingClientRect().top<=140).pop();
  toc.forEach(link=>{if(link===active)link.setAttribute('aria-current','location');else link.removeAttribute('aria-current');});
}
window.addEventListener('scroll',updateActive,{passive:true});updateActive();

function reflectTheme(){
 const dark=document.documentElement.dataset.theme==='dark';
 $('#theme').setAttribute('aria-pressed',String(dark));
 $('meta[name=theme-color]').content=dark?'#101a2a':document.documentElement.style.getPropertyValue('--tint');
}
$('#theme').addEventListener('click',()=>{
 const theme=document.documentElement.dataset.theme==='dark'?'light':'dark';
 document.documentElement.dataset.theme=theme;
 try{localStorage.setItem('research-theme',theme);}catch(e){}
 reflectTheme();
});
reflectTheme();

// The example is calculated locally and independent of the reported results.
const exampleInput = $('#math-range');
const exampleValues = lambda => [1 - 0.55 * lambda, 1 - 0.80 * lambda];
function drawExample() {
  const x = Number(exampleInput.value);
  const values = exampleValues(x);
  $('#math-value').value = x.toFixed(2);
  const cursor = $('.math-plot .cursor');
  cursor.setAttribute('x1', x * 300);
  cursor.setAttribute('x2', x * 300);
  $$('.math-plot i').forEach((dot, i) => {
    dot.style.left = (100 * x) + '%';
    dot.style.top = (100 * (1 - values[i])) + '%';
    $('#math-out-' + i).textContent = values[i].toFixed(4);
  });
}
exampleInput.addEventListener('input', drawExample);
drawExample();
