/* InfinityPool strategy catalogue and run-ID handoff.
   The existing criteria configuration remains independent. */
let sbMode = 'criteria', sbTemplates = [], sbTemplate = null, sbDraft = null, sbActive = null;
let sbLoading = null, sbPreviewChart = null, sbPreviewRequest = 0, sbGenerating = false, btStrategyRun = null;
const sbEl = id => document.getElementById(id);
const sbCopy = object => JSON.parse(JSON.stringify(object));
const sbText = (id, value) => { const el=sbEl(id); if(el) el.textContent=value; };
async function sbRequest(path, body) {
    const res = await fetch(path, body === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const data = await res.json();
    if(!res.ok || data.status==='ERROR') throw Error(data.message || data.error || 'Request failed');
    return data;
}
async function sbInit() {
    if(sbTemplates.length) { sbPopulateSymbols(); sbPreviewChart?.resize(); return; }
    if(sbLoading) return sbLoading;
    sbLoading = (async()=>{
        try {
            const res=await sbRequest('/api/strategy-builder/templates');
            sbTemplates=res.templates;
            const categories=[...new Set(sbTemplates.map(t=>t.category))];
            sbEl('sb-category').replaceChildren(new Option('All categories',''),...categories.map(c=>new Option(c,c)));
            sbRenderCatalogue(); sbPopulateSymbols();
        } catch(e){sbText('sb-catalogue-status','Unable to load catalogue: '+e.message);}
        finally{sbLoading=null;}
    })();
    return sbLoading;
}
function sbPopulateSymbols() {
    const list=sbEl('sb-symbols');
    if(list && typeof sigGenAllStocks!=='undefined') list.replaceChildren(...sigGenAllStocks.map(s=>new Option(s,s)));
}
function sbRenderCatalogue() {
    const category=sbEl('sb-category').value;
    const query=(sbEl('sb-search')?.value||'').trim().toLowerCase();
    const tokens=query.split(/\s+/).filter(Boolean);
    const templates=sbTemplates.filter(t=>{
        if(category && t.category!==category)return false;
        const search=[t.name,t.category,t.market_regime,t.description,...(t.config?.indicators||[]).map(i=>i.type)].join(' ').toLowerCase();
        return tokens.every(token=>search.includes(token));
    });
    const groups=new Map();
    for(const t of templates){
        if(!groups.has(t.category))groups.set(t.category,[]);
        groups.get(t.category).push(t);
    }
    const sections=[...groups.entries()].map(([name,items])=>{
        const group=document.createElement('section');group.className='sb-category-group';
        const heading=document.createElement('h3');heading.className='sb-category-heading';
        const label=document.createElement('span');label.textContent=name;
        const count=document.createElement('small');count.textContent=items.length;
        heading.append(label,count);
        const cards=document.createElement('div');cards.className='sb-category-cards';
        for(const t of items){
            const button=document.createElement('button');button.type='button';button.className='sb-strategy-card';
            button.dataset.templateId=t.id;
            button.setAttribute('aria-pressed',String(sbTemplate?.id===t.id));
            const title=document.createElement('strong');title.textContent=t.name;
            const description=document.createElement('span');description.textContent=t.description;
            button.append(title,description);button.addEventListener('click',()=>sbSelect(t));
            cards.append(button);
        }
        group.append(heading,cards);
        return group;
    });
    if(!sections.length){
        const empty=document.createElement('p');empty.className='text-sec';empty.textContent='No strategies match your filters.';
        sections.push(empty);
    }
    sbEl('sb-catalogue').replaceChildren(...sections);
    sbText('sb-catalogue-status',templates.length+' of '+sbTemplates.length+' strategies');
}
function sbSelect(template, scrollToDetail=true) {
    sbTemplate=template; sbDraft=sbCopy(template.config);
    sbPreviewRequest++;
    sbEl('sb-preview-btn').disabled=false;
    sbEl('sb-catalogue').querySelectorAll('.sb-strategy-card').forEach(card=>card.setAttribute('aria-pressed',String(card.dataset.templateId===template.id)));
    sbEl('sb-empty-detail').classList.add('hidden');
    sbEl('sb-detail').classList.remove('hidden'); sbEl('sb-preview-panel').classList.remove('hidden');
    sbText('sb-name',template.name); sbText('sb-description',template.description);
    sbText('sb-selected-category',template.category+' · '+template.market_regime);
    sbText('sb-intent',template.design_intent); sbText('sb-limitation',template.limitation);
    sbText('sb-config-status',''); sbText('sb-preview-status',''); sbEl('sb-preview-summary').replaceChildren();
    sbEl('sb-preview-chart').style.display='none'; sbPreviewChart?.clear();
    const fields=template.parameter_fields.map(field=>{
        const label=document.createElement('label');label.className='field-group';label.textContent=field.label;
        const input=document.createElement('input'); input.type='number'; input.step=field.type==='integer'?'1':'any';
        if(field.exclusive_min===0) input.min=field.type==='integer'?'1':'0.000001';
        input.value=field.default; input.setAttribute('aria-label',field.label);
        input.addEventListener('input',()=>{
            let target=sbDraft;
            for(const key of field.path.slice(0,-1)) target=target[key];
            target[field.path.at(-1)]=input.value===''?null:Number(input.value);
            sbRenderRules();
        });
        label.append(input);return label;
    });
    sbEl('sb-parameters').replaceChildren(...fields);
    const rules=sbDraft.trade_rules;
    sbEl('sb-entry-price').value=rules.entry_price; sbEl('sb-exit-price').value=rules.exit_price;
    sbEl('sb-stop').value=rules.stop_loss_pct??'';sbEl('sb-target').value=rules.target_pct??'';
    sbEl('sb-hold').value=rules.max_hold_days??'';sbEl('sb-size').value=rules.sizing_value;
    sbRenderRules();
    if(scrollToDetail && window.matchMedia('(max-width: 1024px)').matches){
        sbEl('sb-detail').scrollIntoView({block:'start',behavior:window.matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});
    }
}
function sbReset(){if(sbTemplate)sbSelect(sbTemplate,false);}
function sbRenderRules(){
    const operatorLabels={'>':'above','<':'below','>=':'at or above','<=':'at or below','==':'equals','!=':'does not equal',crosses_above:'crosses above',crosses_below:'crosses below'};
    function operandText(operand){
        if(operand.type!=='indicator')return String(operand.value);
        const [id,...outputs]=String(operand.value).split('.');
        const indicator=sbDraft.indicators.find(i=>i.id===id);
        if(!indicator)return String(operand.value);
        const period=indicator.params?.period;
        const suffix=outputs.length?' · '+outputs.join(' ').replaceAll('_',' '):'';
        // Keep the indicator identifier when a strategy uses multiple instances of the same type.
        const repeated=sbDraft.indicators.filter(i=>i.type===indicator.type).length>1;
        const qualifier=repeated?' ('+id+')':'';
        return indicator.type+qualifier+(period?' '+period:'')+suffix;
    }
    for(const [id,group] of [['sb-entry',sbDraft.entry],['sb-exit',sbDraft.exit]]){
        const nodes=[];
        group.conditions.forEach((c,i)=>{
            if(i){const join=document.createElement('div');join.className='sb-rule-join';join.textContent=group.logic;nodes.push(join);}
            const rule=document.createElement('div');rule.className='sb-rule';
            rule.textContent=[operandText(c.left),operatorLabels[c.operator]||c.operator.replaceAll('_',' '),operandText(c.right)].join(' ');
            nodes.push(rule);
        });
        if(!nodes.length){const empty=document.createElement('p');empty.className='text-sec';empty.textContent='No indicator conditions configured.';nodes.push(empty);}
        sbEl(id).replaceChildren(...nodes);
    }
}
function sbReadConfig() {
    if(!sbDraft) throw Error('Select a strategy first.');
    const c=sbCopy(sbDraft), number=id=>sbEl(id).value===''?null:Number(sbEl(id).value);
    c.trade_rules={entry_price:sbEl('sb-entry-price').value,exit_price:sbEl('sb-exit-price').value,stop_loss_pct:number('sb-stop'),target_pct:number('sb-target'),max_hold_days:number('sb-hold'),sizing_mode:'pct_cash',sizing_value:number('sb-size')};
    return c;
}
function sbReadPortfolio() {
    const capital=Number(sbEl('sb-capital').value), riskFree=Number(sbEl('sb-risk-free').value)/100;
    if(!Number.isFinite(capital)||capital<=0)throw Error('Initial capital must be positive.');
    if(sbEl('sb-risk-free').value===''||!Number.isFinite(riskFree)||riskFree<=-1)throw Error('Risk-free rate must exceed -100%.');
    return {capital,riskFree};
}
async function sbValidatedConfig(){
    const res=await sbRequest('/api/strategy-builder/validate',{config:sbReadConfig()});
    if(!res.valid)throw Error((res.errors||[]).join('; ')||'Invalid strategy configuration');
    return res.config;
}
async function sbUseStrategy(){
    const btn=sbEl('sb-use');btn.disabled=true;
    try{
        const portfolio=sbReadPortfolio(), config=await sbValidatedConfig();
        sbActive={config,...portfolio,templateId:sbTemplate.id};
        sbClearSignalResult();
        sbSetMode('strategy'); navigateTo('signalgen'); sbRefreshMode();
        document.getElementById('sg-mode-panel')?.scrollIntoView({block:'start',behavior:'smooth'});
    }catch(e){sbText('sb-config-status',e.message);} finally{btn.disabled=false;}
}
async function sbSaveStrategy(){
    const btn=sbEl('sb-save');btn.disabled=true;
    try{
        const config=await sbValidatedConfig();
        const name=prompt('Name for your customized strategy',config.name+' Custom');
        if(!name?.trim())return;
        config.name=name.trim();
        const res=await sbRequest('/api/strategy-builder/strategies',{config});
        sbText('sb-config-status','Saved: '+res.strategy.name+' · '+res.strategy.id);
    }catch(e){sbText('sb-config-status',e.message);}finally{btn.disabled=false;}
}
function sbClearSignalResult(){
    sigGenLastRunResult=null;window.sigGenLastGeneratedCSV=null;
    signalChartRunId=null;signalChartFile=null;signalChartRequest++;
    signalPriceInstance?.clear();
    sbEl('signal-chart-symbol')?.replaceChildren();
    sbText('signal-chart-status','Generate signals to view stock prices.');
    sbEl('siggen-export-results')?.classList.add('hidden');
    sbText('export-signal-count','0');
    const badge=sbEl('export-status-badge');if(badge){badge.textContent='NOT GENERATED';badge.className='badge';}
}
function sbSetMode(mode){
    if(sbMode!==mode)sbClearSignalResult();
    sbMode=mode;
    sbRefreshMode();
}
function sbRefreshMode(){
    const isStrategy=sbMode==='strategy';
    sbEl('sg-mode-criteria').setAttribute('aria-pressed',String(!isStrategy));
    sbEl('sg-mode-strategy').setAttribute('aria-pressed',String(isStrategy));
    for(const id of ['ip-screener-root','sg-criteria-config','sg-agent-card','sg-criteria-evaluation'])sbEl(id)?.classList.toggle('hidden',isStrategy);
    sbEl('sg-active-preset')?.classList.toggle('hidden',!isStrategy);
    if(isStrategy && !sbActive){
        sbText('sg-active-preset-name','Choose a strategy');
        sbText('sg-choose-strategy','Choose strategy');
        sbText('sg-active-preset-rules','No active strategy. Select and validate a preset in Strategy Builder.');
        document.querySelectorAll('.configured-execution,#overview-exec-convention').forEach(el=>el.textContent='Not configured');
        document.querySelectorAll('.configured-execution-note').forEach(el=>el.textContent='Select a strategy to configure execution.');
    } else if(isStrategy && sbActive){
        const c=sbActive.config,r=c.trade_rules;
        sbText('sg-active-preset-name',c.name);
        sbText('sg-choose-strategy','Edit or choose another');
        sbText('sg-active-preset-rules',r.sizing_value+'% of available cash · entry '+r.entry_price.replaceAll('_',' ')+' · exit '+r.exit_price.replaceAll('_',' ')+' · capital ₹'+sbActive.capital.toLocaleString('en-IN'));
        document.querySelectorAll('.configured-execution,#overview-exec-convention').forEach(el=>el.textContent=r.entry_price.toUpperCase()+' / '+r.exit_price.toUpperCase());
        document.querySelectorAll('.configured-execution-note').forEach(el=>el.textContent='Entry / exit execution from the selected strategy.');
    } else if(!isStrategy) syncExecutionConvention();
}
async function sbPreview(){
    const button=sbEl('sb-preview-btn'), token=++sbPreviewRequest;button.disabled=true;
    sbEl('sb-preview-summary').replaceChildren();sbPreviewChart?.clear();sbEl('sb-preview-chart').style.display='none';
    sbText('sb-preview-status','Calculating signals and historical IPM8 results…');
    try{
        const config=sbReadConfig(), p=sbReadPortfolio();
        const res=await sbRequest('/api/strategy-builder/preview',{config,symbol:sbEl('sb-symbol').value.trim(),start_date:sbEl('sb-start').value||null,end_date:sbEl('sb-end').value||null,include_performance:true,initial_capital:p.capital,risk_free_rate:p.riskFree});
        if(token!==sbPreviewRequest)return;
        const pre=res.preview, perf=pre.historical_performance;
        const rows=[['Completed signals',pre.completed_trades],['Active trades',pre.active_trades],['Pending orders',pre.chart.pending_orders.length],['Executed trades',perf?.executed_trades??'—']];
        if(perf?.metrics){
            for(const [label,key,suffix] of [['Total return','Total Return %','%'],['Max drawdown','Maximum Drawdown %','%'],['Win rate','Win Rate %','%']]){
                const n=perf.metrics[key];rows.push([label,n==null?'N/A':Number(n).toFixed(2)+suffix]);
            }
        }
        sbEl('sb-preview-summary').replaceChildren(...rows.map(([name,value])=>{const div=document.createElement('div'),n=document.createElement('small'),v=document.createElement('strong');n.textContent=name;v.textContent=value;div.append(n,v);return div;}));
        sbText('sb-preview-status',pre.chart.symbol+' · '+pre.chart.date_range.start+' to '+pre.chart.date_range.end+' · completed trades only');
        sbDrawPreview(pre.chart);
    }catch(e){if(token===sbPreviewRequest)sbText('sb-preview-status',e.message);}finally{if(token===sbPreviewRequest)button.disabled=false;}
}
function sbDrawPreview(chart) {
    const el=sbEl('sb-preview-chart');el.style.display='block';
    sbPreviewChart ||= echarts.init(el);sbPreviewChart.resize();
    const dates=chart.bars.map(b=>b[0]),dateSet=new Set(dates);
    const markers=(rows,d,p)=>rows.filter(t=>dateSet.has(t[d])&&t[p]!=null).map(t=>[t[d],t[p]]);
    const series=[{name:chart.symbol,type:'candlestick',data:chart.bars.map(b=>b.slice(1)),itemStyle:{color:'#087c65',color0:'#b83e49',borderColor:'#087c65',borderColor0:'#b83e49'}},
        ...chart.indicators.filter(x=>x.axis==='price').map(x=>({name:x.name,type:'line',data:x.values,showSymbol:false,lineStyle:{width:1.3}})),
        {name:'Buy',type:'scatter',data:markers([...chart.trades,...chart.active_trades],'Entry Date','Entry Price'),symbol:'triangle',symbolSize:12,itemStyle:{color:'#087c65'}},
        {name:'Sell',type:'scatter',data:markers(chart.trades,'Exit Date','Close Price'),symbol:'triangle',symbolRotate:180,symbolSize:12,itemStyle:{color:'#b83e49'}}];
    sbPreviewChart.setOption({animation:false,legend:{type:'scroll',top:0},grid:{top:35,left:45,right:70,bottom:48},tooltip:{trigger:'axis',axisPointer:{type:'cross'},confine:true},xAxis:{type:'category',data:dates},yAxis:{type:'value',scale:true,position:'right'},dataZoom:[{type:'inside',start:Math.max(0,100-100*180/dates.length)},{type:'slider',bottom:8,height:20}],series},true);
}
async function sbGenerateSignals(){
    if(sbGenerating)return;
    if(!sbActive){alert('Choose a strategy first.');navigateTo('strategy-builder');return;}
    if(!sigGenSelectedStocks.size){alert('Select at least one stock.');return;}
    sbGenerating=true;
    sbClearSignalResult();
    const button=sbEl('siggen-generate-btn'), badge=sbEl('export-status-badge'), active=sbCopy(sbActive);
    button.disabled=true;button.textContent='Generating…';if(badge){badge.textContent='GENERATING';badge.className='badge badge-warning';}
    try{
        const res=await sbRequest('/api/signal/generate',{mode:'strategy',config:active.config,symbols:[...sigGenSelectedStocks],start_date:sbEl('siggen-start-date').value||null,end_date:sbEl('siggen-end-date').value||null});
        if(res.status==='FAILED'){throw Error(res.errors?.slice(0,3).map(x=>x.Stock+': '+x.Error).join('; ')||'Generation failed');}
        res.strategy_portfolio={capital:active.capital,riskFree:active.riskFree};sigGenLastRunResult=res;
        const summary=res.summary;
        sbText('export-signal-count',summary.completed_trades);
        sbText('siggen-export-summary',summary.completed_trades+' completed · '+summary.active_trades+' active · '+summary.pending_orders+' pending · '+summary.successful_stocks+' of '+summary.requested_stocks+' stocks'+(summary.failed_stocks?' · '+summary.failed_stocks+' failed: '+res.errors.slice(0,3).map(x=>x.Stock+' ('+x.Error+')').join('; '):''));
        sbEl('siggen-export-results').classList.remove('hidden');
        sbEl('siggen-dl-csv-btn').href=res.files.signal_download_url;sbEl('siggen-dl-csv-btn').download='signals.csv';
        sbEl('siggen-dl-audit-btn').href=res.files.audit_download_url;sbEl('siggen-dl-audit-btn').download='audit.json';
        sbEl('siggen-llm-handoff')?.classList.add('hidden');
        setupSignalPriceChart(res,res.stock_summaries.map(x=>x.Stock));
        if(badge){badge.textContent=res.status;badge.className='badge '+(res.status==='SUCCESS'?'badge-pos':'badge-warning');}
    }catch(e){if(badge){badge.textContent='FAILED';badge.className='badge badge-neg';}alert(e.message);}
    finally{sbGenerating=false;button.disabled=false;button.textContent='Generate Signal File';}
}
async function sbSendToBacktest(){
    const r=sigGenLastRunResult;
    if(!r?.summary?.completed_trades){alert('No completed trades are available for realized backtesting.');return;}
    btStrategyRun={run_id:r.run_id,capital:r.strategy_portfolio.capital,risk_free:r.strategy_portfolio.riskFree};
    btUploadedCSVName='Strategy run '+r.run_id.slice(0,8);btUploadedCSVContent=null;
    navigateTo('backtest');sbText('bt-csv-file-label',btUploadedCSVName);await sbRunDashboardBacktest(btStrategyRun);
}
async function sbRunDashboardBacktest(run){
    const btn=sbEl('bt-run-csv-btn');btn.disabled=true;btn.textContent='Running IPM8…';
    try{
        const data=await sbRequest('/api/validate_signal',run);
        if(data.status!=='SUCCESS')throw Error(data.message||'Backtest unavailable');
        applyBacktestOutputData(btUploadedCSVName,data);switchInfoTab('tradelog');
    }catch(e){alert(e.message);}finally{btn.disabled=false;btn.textContent='Run Backtest on CSV';}
}
function sbInvalidatePreview(){
    if(sbEl('sb-preview-status').textContent){
        sbPreviewRequest++;sbEl('sb-preview-btn').disabled=false;sbEl('sb-preview-summary').replaceChildren();sbPreviewChart?.clear();sbEl('sb-preview-chart').style.display='none';
        sbText('sb-preview-status','Configuration or preview range changed. Preview again to recalculate results.');
    }
}
sbEl('sb-detail')?.addEventListener('input',sbInvalidatePreview);
for(const id of ['sb-symbol','sb-start','sb-end'])sbEl(id)?.addEventListener('input',sbInvalidatePreview);
window.addEventListener('resize',()=>sbPreviewChart?.resize());
