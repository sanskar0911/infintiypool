/* Frontend logic smoke test against the running IPM11.5 API.
 * node tests/manual/ui_workflow_smoke.js http://127.0.0.1:8000
 * Models the DOM interfaces used by the catalogue; this is NOT a browser
 * rendering, CSS layout, screen-reader or end-to-end browser test.
 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '../..');
const base = process.argv[2] || 'http://127.0.0.1:8000';

class Element {
    constructor(tag='div'){
        this.tagName=tag.toUpperCase();this.children=[];this.dataset={};
        this.attributes={};this.events={};this.style={};this.value='';
        this._text='';this.className='';this.disabled=false;
        const classes=()=>this.className.split(/\s+/).filter(Boolean);
        this.classList={
            contains:c=>classes().includes(c),
            add:c=>{if(!classes().includes(c))this.className=[...classes(),c].join(' ')},
            remove:c=>{this.className=classes().filter(x=>x!==c).join(' ')},
            toggle:(c,on=!classes().includes(c))=>{on?this.classList.add(c):this.classList.remove(c);return on}
        };
    }
    set textContent(value){this._text=String(value);this.children=[];}
    get textContent(){return this._text+this.children.map(c=>c.textContent).join('');}
    append(...nodes){this.children.push(...nodes);}
    replaceChildren(...nodes){this._text='';this.children=[...nodes];}
    setAttribute(k,v){this.attributes[k]=String(v);}
    getAttribute(k){return this.attributes[k]??null;}
    addEventListener(k,v){this.events[k]=v;}
    scrollIntoView(){this.scrolled=true;}
    querySelectorAll(selector){
        const out=[];
        const walk=nodes=>nodes.forEach(n=>{if(selector.startsWith('.')&&n.classList.contains(selector.slice(1)))out.push(n);walk(n.children);});
        walk(this.children);return out;
    }
}
const markup=fs.readFileSync(path.join(root,'src/templates/terminal.html'),'utf8');
const ids=new Map([...markup.matchAll(/\bid="([^"]+)"/g)].map(m=>[m[1],new Element()]));
const el=id=>{assert(ids.has(id),'Unknown DOM id: '+id);return ids.get(id);};
for(const id of ['sb-detail','sb-preview-panel','sg-active-preset'])el(id).className='hidden';
el('sb-capital').value='10000000';el('sb-risk-free').value='6';el('sb-symbol').value='RELIANCE';
el('sb-start').value='2024-01-01';el('sb-end').value='2025-12-31';
class Option extends Element{constructor(label,value){super('option');this.textContent=label;this.value=value;}}
let navigation='',chartOptions=null;
const window={addEventListener(){},matchMedia(){return {matches:false}}};
const document={
    getElementById:id=>ids.get(id)||null,createElement:tag=>new Element(tag),
    querySelectorAll:selector=>selector.includes('overview-exec-convention')?[el('overview-exec-convention')]:[]
};
const sandbox={
    window,document,Option,console,
    sigGenAllStocks:['RELIANCE','TCS'],sigGenLastRunResult:null,signalChartRunId:null,signalChartFile:null,
    signalChartRequest:0,signalPriceInstance:null,
    navigateTo:v=>{navigation=v;},syncExecutionConvention(){},
    fetch:(url,options)=>fetch(new URL(url,base),options),
    echarts:{init:()=>({clear(){},resize(){},setOption(o){chartOptions=o;}})}
};
const ctx=vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(root,'static/strategy_builder.js'),'utf8'),ctx);
const run=code=>vm.runInContext(code,ctx);
(async()=>{
    await run('sbInit()');
    assert.equal(run('sbTemplates.length'),32);
    assert.equal(el('sb-catalogue').querySelectorAll('.sb-strategy-card').length,32);
    assert.equal(el('sb-catalogue').children.length,10);
    assert.equal(el('sb-catalogue-status').textContent,'32 of 32 strategies');
    el('sb-category').value='Volatility-Based';run('sbRenderCatalogue()');
    assert.equal(el('sb-catalogue').querySelectorAll('.sb-strategy-card').length,3);
    el('sb-category').value='';el('sb-search').value='Keltner';run('sbRenderCatalogue()');
    assert.equal(el('sb-catalogue').querySelectorAll('.sb-strategy-card').length,1);
    const card=el('sb-catalogue').querySelectorAll('.sb-strategy-card')[0];
    card.events.click();
    assert.equal(card.getAttribute('aria-pressed'),'true');
    assert(el('sb-empty-detail').classList.contains('hidden'));
    assert(!el('sb-detail').classList.contains('hidden'));
    assert(el('sb-entry').children.length>0);assert(el('sb-exit').children.length>0);
    // Every preset still exposes its parameters and rule details without invalidating draft selection.
    for(let i=0;i<32;i++){
        run('sbSelect(sbTemplates['+i+'],false)');
        assert(el('sb-name').textContent.length>0);
        assert(el('sb-entry').children.length>0);
        assert(el('sb-exit').children.length>0);
        assert.equal(run('sbReadConfig().name'),run('sbTemplate.name'));
    }
    el('sb-search').value='not-a-strategy';run('sbRenderCatalogue()');
    assert.equal(el('sb-catalogue').querySelectorAll('.sb-strategy-card').length,0);
    el('sb-search').value='';run('sbRenderCatalogue()');
    run("sbSelect(sbTemplates.find(t=>t.id==='KELTNER_BREAKOUT'),false)");
    assert.equal(run('sbReadConfig().indicators[0].type'),'KELTNER');
    const param=el('sb-parameters').children[0].children[0];
    param.value='21';param.events.input();
    assert.equal(run('sbReadConfig().indicators[0].params.period'),21);
    run('sbReset()');assert.equal(run('sbReadConfig().indicators[0].params.period'),20);
    run("sbSetMode('strategy')");
    assert.equal(navigation,'','Method selection must stay on current page');
    for(const id of ['ip-screener-root','sg-criteria-config','sg-agent-card','sg-criteria-evaluation'])assert(el(id).classList.contains('hidden'));
    assert(!el('sg-active-preset').classList.contains('hidden'));
    assert.equal(el('sg-mode-strategy').getAttribute('aria-pressed'),'true');
    run("sbSetMode('criteria')");
    for(const id of ['ip-screener-root','sg-criteria-config','sg-agent-card','sg-criteria-evaluation'])assert(!el(id).classList.contains('hidden'));
    assert(el('sg-active-preset').classList.contains('hidden'));
    assert.equal(el('sg-mode-criteria').getAttribute('aria-pressed'),'true');
    await run('sbPreview()');
    assert(chartOptions?.series?.length>0,'Preview did not draw a chart: '+el('sb-preview-status').textContent);
    assert(el('sb-preview-summary').children.length>=4);
    el('sb-start').events.input();
    assert.equal(el('sb-preview-chart').style.display,'none');
    assert.match(el('sb-preview-status').textContent,/Preview again/);
    await run('sbUseStrategy()');
    assert.equal(navigation,'signalgen');
    assert.equal(run('sbMode'),'strategy');
    assert.equal(run('sbActive.templateId'),'KELTNER_BREAKOUT');
    assert.equal(el('sg-active-preset-name').textContent,run('sbActive.config.name'));
    assert(el('ip-screener-root').classList.contains('hidden'));
    assert.equal(el('sg-choose-strategy').textContent,'Edit or choose another');
    run("sbSetMode('criteria'); sbSetMode('strategy')");
    assert.equal(el('sg-active-preset-name').textContent,run('sbActive.config.name'));
    console.log('PASS: 32 presets/10 groups, category + search filtering, each preset selection, parameter editing and reset, mode switching, actual API preview and validated preset handoff.');
})().catch(err=>{console.error(err);process.exitCode=1;});
