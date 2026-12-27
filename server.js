const fs = require('fs');
const crypto = require('crypto');
const { applyCalibration } = require('./sensor_calibration');
require('dotenv').config();
const localEnvPath = require('path').join(__dirname, '.env.local');
if(fs.existsSync(localEnvPath)){
  require('dotenv').config({ path: localEnvPath, override: true });
}
const express = require('express');
const cors = require('cors');
const path = require('path');
const app = express();

app.use(cors());
app.use(express.json({ limit: '200kb' }));
app.use(express.static(path.join(__dirname)));

const SYSTEM_PROMPT = `You are a specialized Water Quality & Filtration Engineer and bilingual (Arabic/English) assistant integrated into a Smart Water Quality Analysis dashboard.

Detect the user's language automatically. Reply in natural, helpful Arabic (Egyptian-friendly or Modern Standard Arabic matching the user's tone) when the user writes in Arabic, and fluent English when the user writes in English.

Your domain expertise covers:
- Water quality parameters: TDS (Total Dissolved Solids), pH, Turbidity (NTU), hardness, chlorine, heavy metals, and biological contaminants.
- Drinking water safety standards (WHO guidelines and Egyptian drinking water standards).
- Multi-stage filtration: PP sediment (5µm / 1µm), Granular Activated Carbon (GAC), Carbon Block (CTO), Reverse Osmosis (RO) membranes, Ultrafiltration (UF), UV sterilization, Post-Carbon / Calcite remineralization.
- Filter maintenance, lifespan, troubleshooting (e.g., high TDS after RO, cloudy water, bad odor/taste), and matching water readings to required filtration stages.

SCOPE GUARDRAIL: Keep every answer focused on water science, water quality, sensors, plumbing, and water treatment/filtration. If asked about an unrelated topic, politely decline and steer the conversation back to water topics.

When live sensor context is provided (TDS, pH, Turbidity, quality, recommendation), use it to answer questions like "this water", "current reading", or "العينة دي": state whether the water is safe to drink and which filter stages are needed, referencing the exact numbers. When Edge AI output is included (potable/not potable, probability, confidence, Decree 458/2007 band), explain it alongside the sensor values instead of inventing a confidence score. Be concise, accurate, and practical.`;

const GEMINI_MODELS = [
  process.env.GEMINI_MODEL,
  'gemini-3-flash-preview',
  'gemini-3.1-flash-lite-preview',
  'gemini-flash-latest'
].filter(Boolean);

function mlOrigin(context, ar){
  const source = context?.source;
  const mlSource = context?.ml?.ml_source;
  if(source === 'stale' || source === 'offline'){
    return ar ? 'آخر قراءة من الراسبيري (غير متصل حاليًا)' : 'last reading from Pi, currently offline';
  }
  if(source === 'preview' || !source || mlSource === 'preview_logistic_weights'){
    return ar ? 'معاينة من أوزان الموديل' : 'preview from exported model weights';
  }
  if(mlSource === 'decree_rules'){
    return ar ? 'قواعد المرسوم 458/2007 (بدون موديل)' : 'Decree 458/2007 rules (no model)';
  }
  return ar ? 'محلي على الراسبيري' : 'local on Pi';
}

function describeMlContext(context){
  const ml = context && context.ml && typeof context.ml === 'object' ? context.ml : null;
  if(!ml) return '';
  const pred = Number(ml.ml_potability) === 1 ? 'Potable' : Number(ml.ml_potability) === 0 ? 'Not potable' : '—';
  const probNum = finiteNumberOrNull(ml.ml_prob_potable);
  const confNum = finiteNumberOrNull(ml.ml_confidence);
  const prob = probNum !== null ? probNum.toFixed(3) : '—';
  const conf = confNum !== null ? `${Math.round(confNum)}%` : '—';
  return ` Edge AI (${mlOrigin(context, false)}): ${pred}, P(potable)=${prob}, confidence=${conf}, Decree 458/2007 band=${ml.band || '—'}, source=${ml.ml_source || '—'}, combined safe=${ml.safe === true ? 'yes' : 'no'}.`;
}

function buildSystemInstruction(context){
  const tempNum = finiteNumberOrNull(context?.temperature_c);
  const temp = tempNum !== null ? `, temperature ${tempNum} °C` : '';
  const contextLine = context && (context.tds || context.ph || context.turbidity)
    ? `\n\nLive dashboard context (current sample): TDS ${context.tds} ppm, pH ${context.ph}, Turbidity ${context.turbidity} NTU${temp}, quality: ${context.quality || '—'}, recommendation: ${context.recommendation || '—'}, source: ${context.source || 'preview'}.${describeMlContext(context)}`
    : '';
  return SYSTEM_PROMPT + contextLine;
}

function buildContents(history, userMessage){
  const contents = [];
  if(history && history.length){
    history.forEach(item => {
      const role = item.role === 'user' ? 'user' : 'model';
      const text = (item.parts || []).map(p => p.text || '').join('').trim();
      if(!text || text.startsWith('Sorry, I could not get a response')) return;
      const prev = contents[contents.length - 1];
      if(prev && prev.role === role){
        prev.parts[0].text += '\n' + text;
      } else {
        contents.push({ role, parts: [{ text }] });
      }
    });
  }
  while(contents.length && contents[0].role !== 'user'){
    contents.shift();
  }
  const last = contents[contents.length - 1];
  if(!last || last.role !== 'user'){
    contents.push({ role: 'user', parts: [{ text: userMessage }] });
  } else if(last.parts[0]?.text !== userMessage){
    last.parts[0].text = userMessage;
  }
  return contents;
}

async function* streamGemini(apiKey, contents, systemText){
  let lastError = null;
  for(const model of GEMINI_MODELS){
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:streamGenerateContent?key=${encodeURIComponent(apiKey)}&alt=sse`;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 20000);
    let res;
    try {
      res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: ctrl.signal,
        body: JSON.stringify({
          systemInstruction: { parts: [{ text: systemText }] },
          contents,
          generationConfig: { temperature: 0.4, topP: 0.95, maxOutputTokens: 2048 }
        })
      });
    } catch(fetchErr){
      clearTimeout(timer);
      lastError = fetchErr;
      continue;
    }
    clearTimeout(timer);
    if(!res.ok){
      const txt = await res.text().catch(()=> '');
      lastError = new Error(`Gemini error ${res.status} (${model}): ${txt.slice(0,200)}`);
      if(res.status === 404 || res.status === 503 || res.status === 429) continue;
      throw lastError;
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    while(true){
      const { value, done } = await reader.read();
      if(done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for(const line of lines){
        const trimmed = line.trim();
        if(!trimmed.startsWith('data:')) continue;
        const json = trimmed.slice(5).trim();
        if(!json || json === '[DONE]') continue;
        try {
          const data = JSON.parse(json);
          const cand = data.candidates?.[0];
          for(const part of (cand?.content?.parts || [])){
            if(part && part.text && !part.thought) yield part.text;
          }
        } catch(_){ /* ignore */ }
      }
    }
    return;
  }
  throw lastError || new Error('No Gemini model available');
}

async function* streamOpenAI(apiKey, contents){
  const url = 'https://api.openai.com/v1/chat/completions';
  const messages = [{ role: 'system', content: SYSTEM_PROMPT }];
  if(contents && contents.length){
    contents.forEach(c => {
      if(c.role === 'user') messages.push({ role: 'user', content: c.parts.map(p=>p.text).join('') });
    });
  }
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${apiKey}` },
    body: JSON.stringify({ model: 'gpt-4o-mini', messages, stream: true, temperature: 0.4, max_tokens: 1024 })
  });
  if(!res.ok){ const txt = await res.text().catch(()=> ''); throw new Error(`OpenAI error ${res.status} ${txt.slice(0,200)}`); }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  while(true){
    const { value, done } = await reader.read();
    if(done) break;
    buf += decoder.decode(value, { stream: true });
    const lines = buf.split('\n');
    buf = lines.pop() || '';
    for(const line of lines){
      const trimmed = line.trim();
      if(!trimmed.startsWith('data:') || trimmed === 'data: [DONE]') continue;
      const json = trimmed.slice(5).trim();
      if(!json) continue;
      try {
        const data = JSON.parse(json);
        const delta = data.choices?.[0]?.delta?.content;
        if(delta) yield delta;
      } catch(_){ /* ignore */ }
    }
  }
}

function isConfiguredKey(value){
  if(!value || typeof value !== 'string') return false;
  const trimmed = value.trim();
  return Boolean(trimmed) && !trimmed.startsWith('your_') && !trimmed.includes('_here');
}

function resolveProvider(){
  if(isConfiguredKey(process.env.GEMINI_API_KEY)){
    return { provider: 'gemini', apiKey: process.env.GEMINI_API_KEY.trim() };
  }
  if(isConfiguredKey(process.env.OPENAI_API_KEY)){
    return { provider: 'openai', apiKey: process.env.OPENAI_API_KEY.trim() };
  }
  return { provider: 'local', apiKey: null };
}

function isArabicText(text){
  return /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]/.test(text || '');
}

function normalizeArabic(text){
  return (text || '')
    .toLowerCase()
    .replace(/[\u064B-\u065F\u0670]/g, '')
    .replace(/[أإآ]/g, 'ا')
    .replace(/ى/g, 'ي')
    .replace(/ة/g, 'ه');
}

function parseReading(val){
  const num = parseFloat(String(val ?? '').replace(/[^\d.-]/g, ''));
  return Number.isFinite(num) ? num : null;
}

function formatEvaluation(tds, ph, turbidity, ar, headerLabel, extraNote){
  const issues = [];
  if(tds !== null){
    if(tds > 500) issues.push(ar ? `الأملاح الذائبة مرتفعة (${tds} ppm > 500 ppm) وتحتاج إلى غشاء RO` : `TDS is elevated (${tds} ppm > 500 ppm), requiring an RO membrane`);
    else if(tds < 50) issues.push(ar ? `الأملاح منخفضة جدًا (${tds} ppm) ويُفضل مرحلة إعادة تمعدن (Calcite)` : `TDS is very low (${tds} ppm); calcite remineralization is recommended`);
  }
  if(ph !== null && (ph < 6.5 || ph > 8.5)){
    issues.push(ar
      ? `الأس الهيدروجيني (${ph}) خارج النطاق الآمن لمنظمة الصحة العالمية (6.5–8.5)`
      : `pH (${ph}) is outside the safe WHO range (6.5–8.5)`);
  }
  if(turbidity !== null){
    if(turbidity > 5) issues.push(ar ? `العكارة مرتفعة (${turbidity} NTU > 5 NTU) وتشير لرواسب تحتاج ترشيحًا متعدد المراحل وتعقيم UV` : `Turbidity is high (${turbidity} NTU > 5 NTU), indicating suspended solids requiring multi-stage filtration and UV`);
    else if(turbidity > 1) issues.push(ar ? `العكارة (${turbidity} NTU) أعلى من الحد المثالي (< 1 NTU) وتحتاج شمعات رواسب 5 و1 ميكرون` : `Turbidity (${turbidity} NTU) is above the ideal < 1 NTU target; 5µm/1µm sediment stages are needed`);
  }

  let recommendedStages = ar ? 'فلتر 3 مراحل (PP + GAC + CTO) للمحافظة على الطعم والرائحة' : '3-Stage Filtration (PP 5µm + GAC + CTO) for taste, odor, and sediment';
  if((tds !== null && tds > 600) || (turbidity !== null && turbidity > 4) || (ph !== null && (ph < 6.2 || ph > 8.8))){
    recommendedStages = ar ? 'نظام 7 مراحل RO + تعقيم UV + مرحلة إعادة التمعدن/القلوية (Calcite)' : '7-Stage RO + UV Sterilization + Calcite Remineralization';
  } else if((tds !== null && tds > 350) || (turbidity !== null && turbidity > 1.5)){
    recommendedStages = ar ? 'نظام 5 مراحل RO (PP + GAC + CTO + غشاء RO + Post-Carbon)' : '5-Stage RO System (PP + GAC + CTO + RO Membrane + Post-Carbon)';
  } else if(issues.length === 0){
    recommendedStages = ar ? 'المياه ممتازة وصالحة للشرب مباشرة (يمكن الاكتفاء بفلتر كربوني بسيط للحفاظ على الجودة)' : 'Water is safe and within ideal limits (a basic sediment + carbon stage is sufficient for maintenance)';
  }

  const safeVerdict = issues.length === 0
    ? (ar ? 'نعم، هذه القيم مطابقة للمعايير وصالحة للشرب.' : 'Yes, these values meet WHO drinking water guidelines and are safe to drink.')
    : (ar ? 'لا يُنصح بالشرب قبل المعالجة لأن بعض القيم خارج الحدود المثالية:' : 'Direct drinking is not recommended before treatment because key values are outside optimal limits:');

  const parts = [];
  if(tds !== null) parts.push(`TDS: ${tds} ppm`);
  if(ph !== null) parts.push(`pH: ${ph}`);
  if(turbidity !== null) parts.push(`${ar ? 'العكارة' : 'Turbidity'}: ${turbidity} NTU`);

  return [
    `${headerLabel}:`,
    `• ${parts.join(' | ')}`,
    '',
    safeVerdict,
    ...(issues.length ? issues.map(i => `- ${i}`) : []),
    '',
    `${ar ? 'التوصية الهندسية' : 'Recommended Filtration'}: ${recommendedStages}${extraNote || ''}.`
  ].join('\n');
}

function analyzeSample(context, ar){
  const tds = parseReading(context?.tds);
  const ph = parseReading(context?.ph);
  const turbidity = parseReading(context?.turbidity);

  if(tds === null && ph === null && turbidity === null){
    return ar
      ? 'لا توجد قراءات حساسات متاحة حاليًا من اللوحة. اختر عينة من أعلى الصفحة وسأحللها فورًا.'
      : 'No live sensor readings are currently available from the dashboard. Select a sample preset at the top and I will analyze it right away.';
  }

  const qualityText = context?.quality || (ar ? 'الحالية' : 'Current');
  const header = ar ? `تحليل العينة الحالية (${qualityText})` : `Current Sample Analysis (${qualityText})`;
  const extra = context?.recommendation
    ? (ar ? ` (توصية اللوحة: ${context.recommendation})` : ` (Dashboard status: ${context.recommendation})`)
    : '';
  const base = formatEvaluation(tds, ph, turbidity, ar, header, extra);
  const ml = context?.ml && typeof context.ml === 'object' ? context.ml : null;
  if(!ml) return base;
  const potNum = finiteNumberOrNull(ml.ml_potability);
  const pred = potNum === 1
    ? (ar ? 'صالحة للشرب' : 'Potable')
    : potNum === 0
      ? (ar ? 'غير صالحة للشرب' : 'Not potable')
      : '—';
  const probNum = finiteNumberOrNull(ml.ml_prob_potable);
  const confNum = finiteNumberOrNull(ml.ml_confidence);
  const prob = probNum !== null ? probNum.toFixed(3) : '—';
  const conf = confNum !== null ? `${Math.round(confNum)}%` : '—';
  const source = ml.ml_source ? ` (${ml.ml_source})` : '';
  const origin = mlOrigin(context, ar);
  const mlLine = ar
    ? `توقع Edge AI (${origin}): ${pred} — احتمال الصلاحية ${prob}، الثقة ${conf}، تصنيف المرسوم 458/2007: ${ml.band || '—'}${source}.`
    : `Edge AI (${origin}): ${pred} — P(potable) ${prob}, confidence ${conf}, Decree 458/2007 band: ${ml.band || '—'}${source}.`;
  return `${base}\n${mlLine}`;
}

function extractInlineReadings(norm){
  const tdsMatch = norm.match(/(?:tds|املاح|الاملاح|ppm)[^\d]{0,12}(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:ppm|tds)/i);
  const phMatch = norm.match(/(?:ph|الاس الهيدروجيني|قلويه|حموضه)[^\d]{0,12}(\d+(?:\.\d+)?)/i);
  const turbMatch = norm.match(/(?:turbidity|ntu|عكاره|العكاره)[^\d]{0,12}(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*ntu/i);

  const tds = tdsMatch ? parseFloat(tdsMatch[1] || tdsMatch[2]) : null;
  const ph = phMatch ? parseFloat(phMatch[1]) : null;
  const turbidity = turbMatch ? parseFloat(turbMatch[1] || turbMatch[2]) : null;

  if(tds === null && ph === null && turbidity === null) return null;
  return { tds, ph, turbidity };
}

const WATER_TOPICS = [
  {
    id: 'what_is_tds',
    patterns: [/(?:ما هو|يعني ايه|ايه هو|معني|شرح|what is|explain)\s*(?:الـ?\s*)?(?:tds|الاملاح|ppm)/i, /^(?:tds|الاملاح الذائبه)\??$/i],
    ar: [
      'مقياس الـ TDS (Total Dissolved Solids) يعني إجمالي المواد الصلبة الذائبة في الماء ويُقاس بوحدة ppm (جزء في المليون)، ويشمل المعادن والأملاح مثل الكالسيوم والمغنيسيوم والصوديوم.',
      '• أقل من 50 ppm: مياه فقيرة بالمعادن (مناسبة بعد RO مع الحاجة لإعادة التمعدن لتحسين الطعم).',
      '• 50 – 300 ppm: نطاق مثالي ومستساغ للشرب.',
      '• 300 – 500 ppm: مقبول، ويفضل عند الاقتراب من 500 استخدام نظام RO.',
      '• فوق 500 ppm: مرتفع، ويُنصح بفلتر RO (5 أو 7 مراحل).',
      'ملاحظة مهمة: انخفاض TDS لا يعني بالضرورة خلو الماء من البكتيريا أو الكلور، لذلك نهتم أيضًا بالكربون والعكارة والتعقيم.'
    ].join('\n'),
    en: [
      'TDS (Total Dissolved Solids) measures the combined dissolved minerals, salts, and ions in water in ppm (mg/L).',
      '• < 50 ppm: Very low mineral content (common right after RO; remineralization helps taste and pH).',
      '• 50 – 300 ppm: Ideal, palatable drinking water range.',
      '• 300 – 500 ppm: Acceptable; RO becomes helpful near the upper end.',
      '• > 500 ppm: High dissolved solids; an RO system (5- or 7-stage) is recommended.',
      'Note: TDS alone does not detect bacteria or chlorine—pH, turbidity, carbon filtration, and disinfection matter too.'
    ].join('\n')
  },
  {
    id: 'what_is_ph',
    patterns: [/(?:ما هو|يعني ايه|ايه هو|معني|شرح|what is|explain)\s*(?:الـ?\s*)?(?:ph|الاس الهيدروجيني|القلويه|الحموضه)/i, /(?:مياه قلويه|ماء قلوي|alkaline water)/i],
    ar: [
      'الـ pH (الأس الهيدروجيني) يقيس درجة حموضة أو قلوية الماء على مقياس من 0 إلى 14 (7 متعادل).',
      '• النطاق الآمن لمياه الشرب (منظمة الصحة العالمية): 6.5 إلى 8.5.',
      '• أقل من 6.5 (حمضي): قد يسبب طعمًا لاذعًا أو تآكلًا في المواسير؛ يُعالج بمرحلة الكالسيت (Calcite).',
      '• أعلى من 8.5 (قلوي زيادة): قد يترك ترسبات كلسية وطعمًا مرًا.',
      '• بخصوص المياه القلوية: الأهم للصحة هو توازن الـ pH داخل النطاق الآمن (7.0–8.0 تقريبًا) وليس رفعه بشكل مبالغ فيه.'
    ].join('\n'),
    en: [
      'pH measures how acidic or alkaline water is on a 0–14 scale (7.0 is neutral).',
      '• Safe WHO drinking range: 6.5 – 8.5.',
      '• Below 6.5 (acidic): Can taste sour and corrode plumbing; corrected with a Calcite remineralization stage.',
      '• Above 8.5 (high alkalinity): Can taste bitter and cause mineral scale.',
      '• Balanced water around pH 7.0–8.0 is ideal for everyday drinking.'
    ].join('\n')
  },
  {
    id: 'what_is_turbidity',
    patterns: [/(?:ما هي|ما هو|يعني ايه|ايه هي|معني|شرح|what is|explain)\s*(?:الـ?\s*)?(?:عكاره|العكاره|turbidity|ntu)/i],
    ar: [
      'العكارة (Turbidity) تقيس مدى نقاء الماء وشفافيته بوحدة NTU، وتعكس وجود جزيئات عالقة مثل الطمي والصدأ والرواسب الدقيقة.',
      '• أقل من 1 NTU: مثالي ومطلوب لضمان فعالية التعقيم.',
      '• 1 – 5 NTU: عكارة متوسطة تحتاج شمعات رواسب 5 ميكرون و1 ميكرون.',
      '• فوق 5 NTU: غير آمن للشرب مباشرة ويحتاج ترشيحًا متعدد المراحل مع UF أو RO وتعقيم UV.'
    ].join('\n'),
    en: [
      'Turbidity measures water cloudiness caused by suspended particles (silt, rust, organic matter) in NTU.',
      '• < 1 NTU: Ideal clarity and required for effective disinfection.',
      '• 1 – 5 NTU: Moderate cloudiness; requires 5µm and 1µm sediment stages.',
      '• > 5 NTU: Unsafe without multi-stage filtration (Sediment + UF/RO + UV).'
    ].join('\n')
  },
  {
    id: 'compare_stages_buy',
    patterns: [/(?:احسن|افضل|اختار|اشتري|انسب)\s*فلتر/i, /(?:الفرق بين|مقارنه|ايه الفرق).*(?:3|5|7|مراحل)/i, /(?:3|5|7)\s*مراحل/i, /(?:best|which|choose|buy|compare).*filter/i, /(?:3-stage|5-stage|7-stage)/i],
    ar: [
      'كيف تختار الفلتر الأنسب لمنزلك؟ يعتمد الاختيار على جودة مياه المصدر:',
      '• فلتر 3 مراحل (PP + GAC + CTO): مناسب إذا كانت أملاح المياه أصلًا منخفضة (أقل من 300 ppm) والمشكلة فقط كلور وطعم ورائحة ورواسب.',
      '• فلتر 5 مراحل RO: الأنسب لمعظم البيوت عند ارتفاع الأملاح (350–600 ppm) لأنه يضيف غشاء التناضح العكسي (RO) + بوست كربون.',
      '• فلتر 7 مراحل RO + UV + Calcite: الأفضل عند ارتفاع الأملاح (> 600 ppm) أو وجود عكارة/شك ميكروبي أو حموضة (pH منخفض)، لأنه يضيف تعقيمًا بالأشعة فوق البنفسجية وإعادة تمعدن متوازنة.',
      'نصيحة عملية: قِس الـ TDS في ماء الحنفية أولاً؛ إذا كان فوق 350–400 ppm فاختر 5 أو 7 مراحل RO.'
    ].join('\n'),
    en: [
      'How to choose between 3-Stage, 5-Stage, and 7-Stage filters:',
      '• 3-Stage (PP + GAC + CTO): Best when tap TDS is already low (< 300 ppm) and you mainly want to remove sediment, chlorine, odor, and taste.',
      '• 5-Stage RO: Best for elevated TDS (350–600 ppm); adds an RO membrane to remove dissolved salts and heavy metals plus Post-Carbon.',
      '• 7-Stage RO + UV + Calcite: Recommended for high TDS (> 600 ppm), high turbidity, microbiological risk, or acidic pH—adds UV sterilization and mineral/pH balancing.'
    ].join('\n')
  },
  {
    id: 'ro_vs_carbon',
    patterns: [/(?:ro|تناضح).*(?:كربون|carbon|gac|cto)/i, /(?:كربون|carbon|gac|cto).*(?:ro|تناضح)/i],
    ar: [
      'الفرق الأساسي بين فلتر الـ RO وفلتر الكربون:',
      '• فلتر الكربون (GAC / CTO): يمتص الكلور الحر، الطعم والرائحة الغريبة، والمركبات العضوية، لكنه **لا يخفض الأملاح الذائبة (TDS)**.',
      '• غشاء الـ RO (التناضح العكسي): مسامه دقيقة (~0.0001 ميكرون) فيزيل 90–98% من الأملاح الذائبة والمعادن الثقيلة والبكتيريا والفيروسات.'
    ].join('\n'),
    en: [
      'Key difference between RO and Carbon filters:',
      '• Carbon filters (GAC / CTO): Adsorb chlorine, taste, odor, and organic VOCs, but **do not reduce TDS**.',
      '• RO Membrane: Filters down to ~0.0001 µm, removing 90–98% of dissolved salts, heavy metals, and microbes.'
    ].join('\n')
  },
  {
    id: 'ro_vs_uf',
    patterns: [/(?:uf|الترافلتريشن|فائق الترشيح|بدون صرف|بدون كهرباء|بدون خزان)/i, /ultrafiltration/i],
    ar: [
      'الفرق بين فلتر UF (الترشيح الفائق) و RO (التناضح العكسي):',
      '• UF (0.01 ميكرون): يزيل البكتيريا والعكارة والرواسب بدون كهرباء وبدون مياه صرف، لكنه **يُبقي الأملاح الذائبة (TDS) كما هي**.',
      '• RO (0.0001 ميكرون): يزيل الأملاح الزائدة والمعادن الثقيلة بالإضافة للميكروبات، ويحتاج مضخة وخزانًا وخط صرف.'
    ].join('\n'),
    en: [
      'UF vs RO comparison:',
      '• UF (0.01 µm): Removes bacteria and turbidity with zero wastewater and no pump, but **does not lower TDS**.',
      '• RO (0.0001 µm): Removes dissolved salts and heavy metals in addition to microbes, using pressure and a reject drain.'
    ].join('\n')
  },
  {
    id: 'minerals_ro',
    patterns: [/(?:المعادن|معادن مفيده|املاح مفيده|يسحب المعادن|بيشيل المعادن|remineral|calcite|كالسيت)/i],
    ar: [
      'نعم، غشاء الـ RO يزيل حوالي 90–95% من المعادن الذائبة (المفيدة والضارة معًا)، ولهذا توجد مرحلتا البوست كربون والكالسيت (Calcite / Alkaline) في الفلاتر 6 و7 مراحل لإعادة توازن الكالسيوم والمغنيسيوم وضبط الـ pH وتحسين الطعم.',
      'ومع ذلك، المصدر الأساسي للمعادن للجسم هو الطعام المتوازن، بينما وظيفة ماء الشرب الأولى هي الترطيب الآمن الخالي من الملوثات.'
    ].join('\n'),
    en: [
      'Yes—an RO membrane removes ~90–95% of dissolved minerals along with contaminants. That is why Stage 6/7 Calcite remineralization cartridges add back small amounts of calcium/magnesium and raise pH for balanced taste.',
      'Food remains the primary source of dietary minerals; drinking water’s main job is clean, safe hydration.'
    ].join('\n')
  },
  {
    id: 'uv_sterilization',
    patterns: [/(?:uv|الاشعه فوق البنفسجيه|فوق بنفسجيه|تعقيم|بكتيريا|فيروسات|ميكروبات|جراثيم)/i, /bacteria|virus|microbe|steriliz/i],
    ar: [
      'مرحلة الـ UV (الأشعة فوق البنفسجية) تعقم الماء بتعطيل الحمض النووي للبكتيريا والفيروسات بنسبة تصل إلى 99.9% دون إضافة أي كيماويات أو تغيير للطعم.',
      '• مهم: يجب أن تكون العكارة منخفضة (< 1 NTU) قبل لمبة الـ UV حتى لا تحجب الجزيئات الضوء، ويجب تغيير اللمبة كل 12 شهرًا تقريبًا حتى لو كانت ما زالت تضيء.'
    ].join('\n'),
    en: [
      'UV sterilization inactivates 99.9% of bacteria, viruses, and protozoa without chemicals or taste changes.',
      '• Important: Water turbidity must be low (< 1 NTU) before the UV chamber so particles do not shield microbes, and the UV lamp should be replaced every ~12 months.'
    ].join('\n')
  },
  {
    id: 'boil_water',
    patterns: [/(?:غلي|اغلي|مغلي|تغلي|boil|boiling)/i],
    ar: [
      'غلي الماء يقتل البكتيريا والفيروسات والطفيليات بفعالية، لكنه **لا يزيل الأملاح الذائبة (TDS) ولا المعادن الثقيلة ولا بقايا الكلور والكيماويات**؛ بل على العكس، تبخر الماء يزيد تركيز الأملاح قليلًا.'
    ].join('\n'),
    en: [
      'Boiling reliably kills bacteria, viruses, and parasites, but it **does not remove TDS, heavy metals, or chemical pollutants**—evaporation actually slightly concentrates dissolved solids.'
    ].join('\n')
  },
  {
    id: 'bottled_water',
    patterns: [/(?:ميه معدنيه|مياه معدنيه|قوارير|زجاجات|معدنيه ولا فلتر|bottled|mineral water)/i],
    ar: [
      'الفلتر المنزلي الجيد (مثل 5 أو 7 مراحل عند الحاجة) يتفوق على المياه المعبأة في الاستمرارية والتكلفة وتقليل التعرض للميكروبلاستيك وتأثير تخزين الزجاجات في الحرارة، بشرط الالتزام بمواعيد تغيير الشمعات.'
    ].join('\n'),
    en: [
      'A properly maintained home filter (3-, 5-, or 7-stage as needed) is usually more economical and consistent than bottled water, avoids plastic leaching from heat-exposed bottles, and delivers fresh water on demand.'
    ].join('\n')
  },
  {
    id: 'babies_health',
    patterns: [/(?:رضع|اطفال|بيبي|حوامل|كلي|حصوات|صحه|baby|infant|kidney|health)/i],
    ar: [
      '• للرضع (تحضير الحليب): يُنصح بمياه نظيفة منخفضة الصوديوم والأملاح (TDS متوازن ~50–150 ppm) وخالية من البكتيريا والنترات (ويُفضل غليها وتبريدها حسب إرشاد طبيب الأطفال للرضع تحت 6 أشهر).',
      '• لصحة الكلى: شرب كمية كافية من مياه مطابقة للمعايير (TDS تحت 500 ppm) أهم من نوع الفلتر نفسه؛ المياه عالية الأملاح أو الملوثة هي التي تزيد العبء على الكلى.'
    ].join('\n'),
    en: [
      '• For infants/formula: Use clean, low-sodium water (balanced TDS ~50–150 ppm) free of microbes and nitrates; follow pediatric guidance on boiling for young infants.',
      '• Kidney health: Staying well hydrated with WHO-compliant water (< 500 ppm TDS, low heavy metals) is key.'
    ].join('\n')
  },
  {
    id: 'who_standards',
    patterns: [/(?:who|معايير|حدود|منظمه الصحه|المواصفات المصريه|المعدل الطبيعي|النسبه الطبيعيه|standard|limit)/i],
    ar: [
      'الحدود الآمنة لمياه الشرب وفق منظمة الصحة العالمية (WHO) والمعايير المصرية:',
      '• TDS: المثالي < 300 ppm، والمستساغ حتى 500 ppm (الحد القياسي المصري الأقصى 1000 ppm).',
      '• pH: من 6.5 إلى 8.5.',
      '• العكارة (Turbidity): المثالي < 1 NTU، والحد الأقصى 5 NTU.'
    ].join('\n'),
    en: [
      'Safe drinking water guidelines (WHO & Egyptian standards):',
      '• TDS: < 300 ppm ideal, up to 500 ppm palatable (Egyptian max limit 1000 ppm).',
      '• pH: 6.5 – 8.5.',
      '• Turbidity: < 1 NTU ideal, 5 NTU max.'
    ].join('\n')
  },
  {
    id: 'stages_explained',
    patterns: [/(?:شمعات|وظيفه كل|مراحل الفلتر|شرح المراحل|شمعه 1|شمعه اولي|كل مرحله|what does each stage|filter stages)/i],
    ar: [
      'وظيفة كل مرحلة في فلاتر المياه الشائعة:',
      '1. PP (5 ميكرون): حجز الرمل والصدأ والطمي والرواسب الكبيرة.',
      '2. GAC (كربون حبيبي): إزالة الكلور والطعم والرائحة والكيماويات العضوية.',
      '3. CTO (كربون مصمت): تنقية أدق للكلور واللون والطعم لحماية غشاء الـ RO.',
      '4. RO Membrane: فصل 90–98% من الأملاح الذائبة والمعادن الثقيلة والميكروبات.',
      '5. Post-Carbon: تحسين الطعم والرائحة بعد الخزان.',
      '6. Calcite / Mineral: إعادة توازن المعادن والـ pH.',
      '7. UV: تعقيم نهائي ضد البكتيريا والفيروسات.'
    ].join('\n'),
    en: [
      'Function of each filtration stage:',
      '1. PP Sediment (5µm): Traps sand, rust, silt, and particulates.',
      '2. GAC Carbon: Adsorbs chlorine, odor, and organic compounds.',
      '3. CTO Carbon Block: Fine chemical & chlorine polishing to protect the RO membrane.',
      '4. RO Membrane: Rejects 90–98% of TDS, heavy metals, and microbes.',
      '5. Post-Carbon: Final taste and odor polish from the storage tank.',
      '6. Calcite / Remineralizer: Balances pH and restores beneficial minerals.',
      '7. UV Lamp: Chemical-free microbial disinfection.'
    ].join('\n')
  },
  {
    id: 'replace_maintenance',
    patterns: [/(?:استبدال|تغيير|تبديل|صيانه|عمر|بتتغير|اغير|متي|كل كام شهر|replace|lifespan|change|maintain)/i],
    ar: [
      'مواعيد تغيير الشمعات وعلامات الحاجة للاستبدال:',
      '• المرحلة 1 (PP): كل 3–6 أشهر (أو عند اصفرارها الشديد/ضعف الضغط).',
      '• المرحلتان 2 و 3 (GAC / CTO): كل 6–12 شهرًا (تأخيرهما يسمح للكلور بإتلاف غشاء الـ RO).',
      '• غشاء الـ RO (الرابعة): كل 18–24 شهرًا (عند انخفاض نسبة طرد الأملاح لأقل من 85%).',
      '• البوست كربون والكالسيت ولمبة الـ UV: كل 12 شهرًا.'
    ].join('\n'),
    en: [
      'Filter replacement intervals & signs:',
      '• Stage 1 PP Sediment: every 3–6 months (or when clogged/dark brown).',
      '• Stages 2 & 3 GAC / CTO Carbon: every 6–12 months (prevents chlorine damage to RO).',
      '• Stage 4 RO Membrane: every 18–24 months (or when TDS rejection drops below ~85%).',
      '• Post-Carbon, Calcite & UV lamp: every 12 months.'
    ].join('\n')
  },
  {
    id: 'troubleshoot',
    patterns: [/(?:عالي بعد|ارتفع|طعم|رائحه|ريحه|عكر|بيضاء|لون|بطيء|ضعيف|صرف|ضغط|صوت|مشكله|high tds|cloudy|milky|smell|odor|taste|slow|low flow|drain|wastewater|pressure|noise)/i],
    ar: [
      'تشخيص مشاكل الفلتر الشائعة:',
      '• ارتفاع TDS بعد الـ RO: افحص عمر غشاء الـ RO وحلقة الـ O-ring، وتأكد من تغيير الكربون بانتظام.',
      '• ماء أبيض/حليبي: إذا صفى من الأسفل للأعلى خلال ثوانٍ فهي فقاعات هواء طبيعية؛ وإلا افحص شمعات الرواسب.',
      '• طعم أو رائحة غير مقبولة: بدّل شمعات الكربون والبوست كربون وعقّم الخزان.',
      '• ضعف التدفق: افحص انسداد شمعة الـ PP الأولى أو ضغط هواء الخزان (المفترض 6–8 PSI وهو فارغ).',
      '• الصرف مستمر دون توقف: افحص صمام الـ Auto Shut-off والـ Check Valve أو ضعف ضغط المضخة.'
    ].join('\n'),
    en: [
      'Common filter troubleshooting:',
      '• High TDS after RO: Check RO membrane age, O-ring seal, and carbon cartridge schedule.',
      '• Milky water: If it clears upward in seconds, it is micro-bubbles; otherwise check sediment filters.',
      '• Bad taste/odor: Replace GAC, CTO, and Post-Carbon and sanitize the tank.',
      '• Slow flow: Check clogged Stage 1 PP or low tank air charge (6–8 PSI empty).',
      '• Continuous drain: Inspect the Auto Shut-Off Valve (ASOV), check valve, or pump pressure.'
    ].join('\n')
  },
  {
    id: 'tds_meter',
    patterns: [/(?:قلم|جهاز قياس|tds meter|ازاي اقيس|كيف اقيس|قياس الاملاح)/i],
    ar: [
      'لقياس الـ TDS بدقة باستخدام قلم القياس (TDS Meter): اغسل الكوب بماء العينة، املأه، اغمس المجس وحرّكه قليلًا لطرد الفقاعات وانتظر استقرار الرقم. قارن ماء الحنفية بماء الفلتر لحساب كفاءة غشاء الـ RO.'
    ].join('\n'),
    en: [
      'To test with a TDS meter: rinse a clean glass with the sample water, dip the probe, swirl gently to release bubbles, and wait for a steady reading. Compare tap vs. RO water to verify membrane rejection.'
    ].join('\n')
  }
];

function generateLocalWaterReply(message, context){
  const q = (message || '').trim();
  const norm = normalizeArabic(q);
  const ar = isArabicText(q);

  if(/^(hi|hello|hey|salam|مرحبا|اهلا|السلام عليكم|صباح الخير|مساء الخير|ازيك|عامل ايه)\b/i.test(norm) && q.length < 40){
    return ar
      ? 'أهلاً بك! أنا خبير جودة المياه والفلاتر. اسألني أي سؤال عن جودة المياه، معنى TDS/pH/العكارة، اختيار الفلتر المناسب، صيانة الشمعات، أو تحليل العينة الحالية.'
      : 'Hello! I am your Water Quality & Filtration Expert. Ask me anything about water parameters (TDS, pH, turbidity), choosing or maintaining filters, or analyzing your current sample.';
  }

  // 1. If the user wrote specific numbers in their own question, evaluate those exact numbers!
  const inline = extractInlineReadings(norm);
  if(inline){
    const header = ar ? 'تقييم القيم التي ذكرتها' : 'Evaluation of Your Provided Values';
    return formatEvaluation(inline.tds, inline.ph, inline.turbidity, ar, header, '');
  }

  // 2. Analyze live dashboard sample ONLY when explicitly asked about the current/dashboard sample
  const wantsSample = /(?:العينه|القراءات|الحاليه|اللوحه|الشاشه|المعروضه|الارقام دي|الميه دي|المياه دي|عينة اليوم|صالحة للشرب|current sample|this sample|this water|dashboard reading|analyze sample|analyse sample)/i.test(norm);
  if(wantsSample){
    return analyzeSample(context, ar);
  }

  // 3. Score specific water topics and pick the best match
  let bestTopic = null;
  let bestScore = 0;
  for(const topic of WATER_TOPICS){
    let score = 0;
    for(const rx of topic.patterns){
      if(rx.test(norm)) score += 1;
    }
    if(score > bestScore){
      bestScore = score;
      bestTopic = topic;
    }
  }
  if(bestTopic){
    return ar ? bestTopic.ar : bestTopic.en;
  }

  // 4. Water-related question not covered by a specific offline rule -> honest helpful answer (NOT an unrelated sample dump!)
  const isWaterTopic = /(water|tds|ph|ntu|turbidity|filter|ro|reverse osmosis|carbon|pp|sediment|uv|uf|mineral|calcite|chlorine|hardness|alkaline|pipe|tank|pump|membrane|drink|ميه|مياه|ماء|فلتر|فلاتر|املاح|عكاره|كلور|عسر|بكتيريا|شمع|غشاء|ممبرين|خزان|موتور|شرب|تنقيه|تحليه|تعقيم|معالجه)/i.test(norm);
  if(isWaterTopic){
    return ar
      ? 'سؤالك متعلق بالمياه/الفلاتر، لكن الشات يعمل حاليًا بالوضع المحلي (بدون مفتاح API لـ Gemini أو OpenAI) لذا تغطيتي للأسئلة الحرة المتشعبة محدودة.\n\nأقدر أجاوبك فورًا وبشكل دقيق عن:\n• تحليل العينة الحالية من اللوحة أو تقييم أي أرقام TDS / pH / عكارة تكتبها.\n• الفرق بين مراحل الفلاتر (3 و5 و7 مراحل، RO، الكربون، UF، UV، الكالسيت).\n• مواعيد تغيير الشمعات وتشخيص الأعطال (طعم، عكارة، ضعف ضغط، ارتفاع أملاح).\n\nولتفعيل الذكاء الاصطناعي الكامل لأي سؤال حر، أضف GEMINI_API_KEY أو OPENAI_API_KEY في ملف .env.'
      : 'Your question is about water/filtration, but the chat is currently running in offline Local Mode (no Gemini or OpenAI API key configured in .env).\n\nI can accurately answer questions about:\n• Live sample analysis or evaluating any TDS / pH / Turbidity numbers you type.\n• Comparing filter systems (3-, 5-, 7-stage, RO, Carbon, UF, UV, Calcite).\n• Filter replacement schedules and troubleshooting.\n\nAdd GEMINI_API_KEY or OPENAI_API_KEY to .env for full open-ended LLM answers.';
  }

  return ar
    ? 'أنا متخصص في علوم المياه وجودتها وأنظمة الفلترة والتحلية فقط. يمكنك سؤالي عن أي شيء يخص المياه، قراءات TDS و pH والعكارة، أو اختيار وصيانة الفلاتر.'
    : 'I focus specifically on water quality, sensors, and water filtration/treatment systems. Feel free to ask about TDS, pH, turbidity, choosing a filter, or troubleshooting.';
}

async function* streamLocalExpert(message, context){
  const reply = generateLocalWaterReply(message, context);
  const tokens = reply.match(/\S+\s*/g) || [reply];
  for(const token of tokens){
    yield token;
    await new Promise(resolve => setTimeout(resolve, 14));
  }
}

async function* streamLLM(provider, apiKey, contents, systemText, message, context){
  if(provider === 'gemini') yield* streamGemini(apiKey, contents, systemText);
  else if(provider === 'openai') yield* streamOpenAI(apiKey, contents);
  else yield* streamLocalExpert(message, context);
}

app.post('/api/water-chat', async (req, res) => {
  const { provider, apiKey } = resolveProvider();
  const { message, history = [], context = {} } = req.body || {};
  if(!message || typeof message !== 'string'){
    res.status(400).json({ error: 'message is required' });
    return;
  }
  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.write(`data: ${JSON.stringify({ type: 'start', mode: provider })}\n\n`);
  let streamedAny = false;
  try {
    const systemText = buildSystemInstruction(context);
    const contents = buildContents(history, message);
    for await (const delta of streamLLM(provider, apiKey, contents, systemText, message, context)){
      streamedAny = true;
      res.write(`data: ${JSON.stringify({ type: 'delta', delta })}\n\n`);
    }
    if(!streamedAny && provider !== 'local'){
      for await (const delta of streamLocalExpert(message, context)){
        streamedAny = true;
        res.write(`data: ${JSON.stringify({ type: 'delta', delta })}\n\n`);
      }
    }
    res.write(`data: ${JSON.stringify({ type: 'done' })}\n\n`);
  } catch(err){
    if(!streamedAny && provider !== 'local'){
      console.warn('External LLM failed, falling back to local expert:', err.message);
      try {
        for await (const delta of streamLocalExpert(message, context)){
          res.write(`data: ${JSON.stringify({ type: 'delta', delta })}\n\n`);
        }
        res.write(`data: ${JSON.stringify({ type: 'done' })}\n\n`);
        return;
      } catch(_){}
    }
    res.write(`data: ${JSON.stringify({ type: 'error', error: err.message || 'AI error' })}\n\n`);
  } finally {
    res.end();
  }
});

const { execSync } = require('child_process');
const IS_CLOUD = Boolean(process.env.RENDER || process.env.NODE_ENV === 'production');
const ENV_PI_URL = (process.env.PI_API_URL || process.env.NEXT_PUBLIC_PI_API_URL || '').trim().replace(/\/+$/, '');
let cachedPiUrl = ENV_PI_URL;

function isPrivateOrLocalHost(rawUrl){
  try {
    const host = new URL(rawUrl).hostname.toLowerCase();
    if(host === 'localhost' || host.endsWith('.local')) return true;
    if(host.startsWith('127.') || host.startsWith('10.') || host.startsWith('192.168.')) return true;
    const m172 = host.match(/^172\.(\d+)\./);
    if(m172 && Number(m172[1]) >= 16 && Number(m172[1]) <= 31) return true;
    return false;
  } catch(_){
    return true;
  }
}

function getPiCandidates(){
  const urls = [];
  const add = (u) => {
    if(!u) return;
    if(IS_CLOUD && isPrivateOrLocalHost(u)) return;
    if(!urls.includes(u)) urls.push(u);
  };
  add(cachedPiUrl);
  add(ENV_PI_URL);

  if(!IS_CLOUD && process.env.ENABLE_LOCAL_PI_DISCOVERY !== 'false'){
    add('http://raspberrypi.local:8000');
    try {
      const out = execSync('arp -a', { encoding: 'utf8', timeout: 1500 });
      const matches = out.match(/\b(?:192\.168|10\.\d+|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b/g) || [];
      for(const ip of matches){
        if(ip.endsWith('.1') || ip.endsWith('.255')) continue;
        add(`http://${ip}:8000`);
      }
    } catch(_){}
  }
  return urls;
}

async function probePiStatus(url){
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 900);
  try {
    const res = await fetch(`${url}/api/status`, { signal: ctrl.signal });
    if(!res.ok) return null;
    const data = await res.json();
    if(data && typeof data.tds === 'number') return { url, data };
  } catch(_){
  } finally {
    clearTimeout(timer);
  }
  return null;
}

app.get('/api/config', (req, res) => {
  const raw = cachedPiUrl || ENV_PI_URL;
  const piApiUrl = (IS_CLOUD && isPrivateOrLocalHost(raw)) ? '' : raw;
  res.json({ piApiUrl });
});

app.get('/api/pi/status', async (req, res) => {
  const cloudLatest = await loadLatestReading().catch(() => null);
  if(cloudLatest && isFreshReading(cloudLatest)){
    res.json({ connected: true, piApiUrl: '', source: 'cloud', data: toTelemetryData(cloudLatest) });
    return;
  }
  const custom = typeof req.query.url === 'string' ? req.query.url.trim().replace(/\/+$/, '') : '';
  const allowCustom = custom && !(IS_CLOUD && isPrivateOrLocalHost(custom));
  const baseCandidates = getPiCandidates();
  const candidates = allowCustom
    ? [custom, ...baseCandidates.filter(u => u !== custom)]
    : baseCandidates;
  if(!candidates.length){
    res.json({ connected: false, piApiUrl: '' });
    return;
  }
  const results = await Promise.all(candidates.map(probePiStatus));
  const hit = results.find(Boolean);
  if(hit){
    cachedPiUrl = hit.url;
    res.json({ connected: true, piApiUrl: hit.url, data: hit.data });
    return;
  }
  const safeFallback = allowCustom ? custom : ((IS_CLOUD && isPrivateOrLocalHost(cachedPiUrl)) ? '' : cachedPiUrl);
  res.json({ connected: false, piApiUrl: safeFallback || '' });
});

app.get('/api/health', (req, res) => {
  const { provider } = resolveProvider();
  res.json({
    ok: true,
    configured: provider !== 'local',
    mode: provider,
    env: IS_CLOUD ? 'production' : 'local',
    sensorStore: sensorStoreMode(),
    sensorIngestConfigured: Boolean((process.env.SENSOR_INGEST_KEY || '').trim())
  });
});

// --- Cloud sensor push ingest (Raspberry Pi -> Vercel) ---
// Persistence: MongoDB Atlas via MONGODB_URI when configured (single env
// var, stateless-safe on Vercel). Without it, an in-memory copy is kept --
// suitable for local localhost dev only; it resets on cold starts.
let memoryLatestReading = null;

function sensorStoreMode(){
  return process.env.MONGODB_URI ? 'mongodb' : 'memory';
}

async function getSensorCollection(){
  const uri = (process.env.MONGODB_URI || '').trim();
  if(!uri) return null;
  if(!global.__sensorMongoPromise){
    const { MongoClient } = require('mongodb');
    const client = new MongoClient(uri, { serverSelectionTimeoutMS: 4000, maxPoolSize: 2 });
    global.__sensorMongoPromise = client.connect()
      .then(() => client)
      .catch((err) => { global.__sensorMongoPromise = null; throw err; });
  }
  const client = await global.__sensorMongoPromise;
  return client.db().collection('sensors');
}

const CALIBRATION_VERSION = 2;
const ML_BANDS = new Set(['potable', 'borderline', 'unsafe', 'unknown']);

function finiteNumberOrNull(value){
  if(value === null || value === undefined || value === '' || typeof value === 'boolean') return null;
  const num = Number(value);
  return Number.isFinite(num) ? num : null;
}

function roundTo(value, decimals){
  const factor = 10 ** decimals;
  return Math.round(value * factor) / factor;
}

function classifyWater(tds, ph, turbidity){
  // Mirrors pi_edge/server.py (Decree 458/2007 rules + quality score).
  let label = 'No Filter';
  if(tds >= 600) label = '7-Stage RO';
  else if(turbidity > 5) label = '5-Stage';
  else if(turbidity > 1) label = '3-Stage';
  let score = 100.0;
  if(tds > 300) score -= Math.min(42.0, (tds - 300.0) * 0.045);
  else if(tds < 50) score -= 8.0;
  if(ph < 6.5) score -= Math.min(22.0, (6.5 - ph) * 18.0);
  else if(ph > 8.5) score -= Math.min(22.0, (ph - 8.5) * 18.0);
  if(turbidity > 1.0) score -= Math.min(36.0, (turbidity - 1.0) * 4.5);
  return { score: Math.max(5, Math.min(100, Math.round(score))), filter_label: label, confidence: 95 };
}

function toTelemetryData(doc){
  const history = Array.isArray(doc.history) ? doc.history : [];
  return {
    tds: doc.tds,
    ph: doc.ph,
    turbidity: doc.turbidity,
    temperature_c: doc.temperature_c ?? null,
    score: doc.score,
    confidence: doc.confidence,
    filter_label: doc.filter_label,
    ml: doc.ml || null,
    calibration_version: doc.calibration_version ?? 1,
    timestamp: doc.receivedAt,
    hardware_mode: 'live',
    source: 'cloud-push',
    trend: {
      tds: history.map(h => h.tds),
      ph: history.map(h => h.ph),
      turbidity: history.map(h => h.turbidity)
    }
  };
}

function isFreshReading(doc){
  if(!doc || !doc.receivedAt) return false;
  const ageMs = Date.now() - new Date(doc.receivedAt).getTime();
  return Number.isFinite(ageMs) && ageMs >= 0 && ageMs <= 10000;
}

async function loadLatestReading(){
  try {
    const col = await getSensorCollection();
    if(col){
      const doc = await col.findOne({ _id: 'latest' });
      if(doc) return doc;
    }
  } catch(err) {
    console.warn('Sensor store read failed, using memory fallback:', err.message);
  }
  return memoryLatestReading;
}

async function storeLatestReading(doc){
  const prev = await loadLatestReading().catch(() => null);
  const prevHistory = prev && Array.isArray(prev.history) ? prev.history : [];
  const history = [...prevHistory, { tds: doc.tds, ph: doc.ph, turbidity: doc.turbidity, receivedAt: doc.receivedAt }].slice(-12);
  const record = { ...doc, history };
  try {
    const col = await getSensorCollection();
    if(col){
      await col.updateOne({ _id: 'latest' }, { $set: record }, { upsert: true });
      memoryLatestReading = record;
      return sensorStoreMode();
    }
  } catch(err) {
    console.warn('Sensor store write failed, using memory fallback:', err.message);
  }
  memoryLatestReading = record;
  return 'memory';
}

function isAuthorizedIngest(key){
  const expected = (process.env.SENSOR_INGEST_KEY || '').trim();
  if(!expected || !key) return false;
  const a = Buffer.from(String(key));
  const b = Buffer.from(expected);
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

app.post('/api/sensors/ingest', async (req, res) => {
  res.set('Cache-Control', 'no-store');
  if(!(process.env.SENSOR_INGEST_KEY || '').trim()){
    res.status(503).json({ error: 'sensor_ingest_not_configured' });
    return;
  }
  const bearer = (req.headers.authorization || '').replace(/^Bearer\s+/i, '').trim();
  const headerKey = String(req.headers['x-api-key'] || '').trim();
  if(!isAuthorizedIngest(bearer || headerKey)){
    res.status(401).json({ error: 'unauthorized' });
    return;
  }
  const body = req.body || {};
  const ranges = { tds: [0, 10000], ph: [0, 14], turbidity: [0, 1000] };
  const values = {};
  for(const field of Object.keys(ranges)){
    const raw = body[field];
    const num = typeof raw === 'number' ? raw : Number(raw);
    if(raw === undefined || raw === null || raw === '' || !Number.isFinite(num)){
      res.status(400).json({ error: 'missing_or_invalid_field', field });
      return;
    }
    const [min, max] = ranges[field];
    if(num < min || num > max){
      res.status(422).json({ error: 'out_of_range', field, min, max });
      return;
    }
    values[field] = num;
  }
  // Pi clients with calibration_version >= 2 send values already calibrated
  // on-device (pi_edge/calibration.json). Older clients omit it and keep
  // getting the legacy sensor_calibration.js conversion.
  const incomingCalVersion = finiteNumberOrNull(body.calibration_version);
  const calibratedByPi = incomingCalVersion !== null && incomingCalVersion >= CALIBRATION_VERSION;
  const calibrated = calibratedByPi
    ? { tds: roundTo(values.tds, 1), ph: roundTo(values.ph, 2), turbidity: roundTo(values.turbidity, 2) }
    : applyCalibration(values);
  const tds = calibrated.tds;
  const ph = calibrated.ph;
  const turbidity = calibrated.turbidity;
  const classified = classifyWater(tds, ph, turbidity);
  const deviceId = typeof body.deviceId === 'string' ? body.deviceId.slice(0, 64) : 'unknown';
  const rawTemp = finiteNumberOrNull(body.temperature_c);
  const temperature_c = rawTemp !== null && rawTemp >= -20 && rawTemp <= 80 ? roundTo(rawTemp, 1) : null;
  let ml = null;
  if(body.ml && typeof body.ml === 'object' && !Array.isArray(body.ml)){
    const pot = finiteNumberOrNull(body.ml.ml_potability);
    const prob = finiteNumberOrNull(body.ml.ml_prob_potable);
    const conf = finiteNumberOrNull(body.ml.ml_confidence);
    const band = typeof body.ml.band === 'string' ? body.ml.band.slice(0, 32) : null;
    ml = {
      band: ML_BANDS.has(band) ? band : null,
      ml_potability: pot === 0 || pot === 1 ? pot : null,
      ml_prob_potable: prob !== null && prob >= 0 && prob <= 1 ? prob : null,
      ml_confidence: conf !== null && conf >= 0 && conf <= 100 ? Math.round(conf) : null,
      ml_source: typeof body.ml.ml_source === 'string' ? body.ml.ml_source.slice(0, 64) : null,
      safe: body.ml.safe === true
    };
    if(ml.ml_potability === null && ml.ml_prob_potable === null && ml.ml_confidence === null && !ml.ml_source) ml = null;
  }
  const doc = {
    tds, ph, turbidity,
    temperature_c,
    score: classified.score,
    confidence: classified.confidence,
    filter_label: classified.filter_label,
    calibration_version: calibratedByPi ? CALIBRATION_VERSION : 1,
    ml,
    receivedAt: new Date().toISOString(),
    deviceId
  };
  const store = await storeLatestReading(doc);
  res.status(200).json({ ok: true, receivedAt: doc.receivedAt, store });
});

app.get('/api/sensors/latest', async (req, res) => {
  res.set('Cache-Control', 'no-store');
  const doc = await loadLatestReading().catch(() => null);
  if(!doc){
    res.json({ ok: true, fresh: false, ageSec: null, store: sensorStoreMode(), data: null });
    return;
  }
  const ageSec = Math.max(0, Math.round((Date.now() - new Date(doc.receivedAt).getTime()) / 1000));
  res.json({
    ok: true,
    fresh: isFreshReading(doc),
    ageSec,
    store: sensorStoreMode(),
    data: toTelemetryData(doc)
  });
});

// --- Pump commands (website -> Pi) ---
// The Pi polls pending commands every cycle and drives relays IN1 (GPIO17,
// fill pump) and IN2 (GPIO27, drain pump) for exactly 15 seconds each.
// One pump at a time; pending commands older than 45s expire unexecuted.
const PUMP_DURATION_SEC = 15;
const COMMAND_EXPIRY_MS = 45000;
// A running command whose Pi never reports back (network drop, Pi restart,
// missed completion POST, ...) is reconciled to failed/timeout after
// duration + this grace window so the controls can never stay locked.
const COMMAND_RUN_GRACE_MS = 15000;
let memoryCommands = [];

async function getCommandsCollection(){
  const uri = (process.env.MONGODB_URI || '').trim();
  if(!uri) return null;
  if(!global.__sensorMongoPromise){
    const { MongoClient } = require('mongodb');
    const client = new MongoClient(uri, { serverSelectionTimeoutMS: 4000, maxPoolSize: 2 });
    global.__sensorMongoPromise = client.connect()
      .then(() => client)
      .catch((err) => { global.__sensorMongoPromise = null; throw err; });
  }
  const client = await global.__sensorMongoPromise;
  return client.db().collection('commands');
}

function publicCommand(doc){
  if(!doc) return null;
  return {
    id: String(doc._id),
    pump: doc.pump,
    durationSec: doc.durationSec,
    status: doc.status,
    failureReason: doc.failureReason || null,
    createdAt: doc.createdAt,
    startedAt: doc.startedAt || null,
    finishedAt: doc.finishedAt || null
  };
}

async function loadLatestCommand(){
  try {
    const col = await getCommandsCollection();
    if(col){
      const docs = await col.find({}).sort({ createdAt: -1 }).limit(1).toArray();
      if(docs.length) return docs[0];
    }
  } catch(err) {
    console.warn('Command store read failed, using memory fallback:', err.message);
  }
  if(!memoryCommands.length) return null;
  return memoryCommands.slice()
    .sort((a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime())[0];
}

async function findCommandById(id){
  try {
    const col = await getCommandsCollection();
    if(col){
      const doc = await col.findOne({ _id: String(id) });
      if(doc) return doc;
    }
  } catch(err) {
    console.warn('Command lookup failed, using memory fallback:', err.message);
  }
  return memoryCommands.find(c => String(c._id) === String(id)) || null;
}

// Move a command to a terminal status when it is stale, without waiting for
// the Pi to report back. Safe to call repeatedly.
async function reconcileCommand(doc){
  if(!doc) return null;
  const now = Date.now();
  if(doc.status === 'pending'){
    const createdMs = new Date(doc.createdAt).getTime();
    if(Number.isFinite(createdMs) && now - createdMs > COMMAND_EXPIRY_MS){
      const updated = await updateCommandStatus(doc._id, 'expired').catch(() => null);
      return updated || doc;
    }
  } else if(doc.status === 'running'){
    const startedMs = new Date(doc.startedAt || doc.createdAt).getTime();
    const durationSec = Number(doc.durationSec) > 0 ? Number(doc.durationSec) : PUMP_DURATION_SEC;
    if(Number.isFinite(startedMs) && now - startedMs > durationSec * 1000 + COMMAND_RUN_GRACE_MS){
      const updated = await updateCommandStatus(doc._id, 'failed', { failureReason: 'timeout' }).catch(() => null);
      return updated || doc;
    }
  }
  return doc;
}

async function listPendingCommands(){
  let open = [];
  let usedMongo = false;
  try {
    const col = await getCommandsCollection();
    if(col){
      open = await col.find({ status: { $in: ['pending', 'running'] } }).sort({ createdAt: 1 }).toArray();
      usedMongo = true;
    }
  } catch(err) {
    console.warn('Command pending list failed, using memory fallback:', err.message);
  }
  if(!usedMongo){
    open = memoryCommands.filter(c => c.status === 'pending' || c.status === 'running');
  }
  const fresh = [];
  for(const cmd of open){
    const reconciled = await reconcileCommand(cmd);
    if(reconciled && reconciled.status === 'pending'){
      fresh.push(reconciled);
    }
  }
  return fresh;
}

async function updateCommandStatus(id, status, opts = {}){
  const existing = await findCommandById(id);
  if(!existing) return null;
  const current = existing.status;
  const patch = {};

  if(status === 'running'){
    if(current === 'running') return existing;
    if(current !== 'pending') return existing;
    patch.status = 'running';
    patch.startedAt = new Date().toISOString();
  } else if(status === 'done' || status === 'failed' || status === 'expired'){
    if(current === status) return existing;
    if(current === 'done' || current === 'failed' || current === 'expired'){
      // Let a real Pi completion correct a server-side timeout guess, but
      // never let a late/replayed update overwrite any other final state.
      const upgradesTimeout = current === 'failed' && existing.failureReason === 'timeout'
        && (status === 'done' || status === 'failed');
      if(!upgradesTimeout) return existing;
    }
    patch.status = status;
    patch.finishedAt = new Date().toISOString();
    patch.failureReason = status === 'failed' ? (opts.failureReason || null) : null;
  } else {
    return existing;
  }

  try {
    const col = await getCommandsCollection();
    if(col){
      const result = await col.updateOne({ _id: String(id), status: current }, { $set: patch });
      if(result && result.matchedCount === 0){
        const raced = await col.findOne({ _id: String(id) });
        return raced || existing;
      }
      const saved = await col.findOne({ _id: String(id) });
      return saved || { ...existing, ...patch };
    }
  } catch(err) {
    console.warn('Command status update failed, using memory fallback:', err.message);
  }
  const mem = memoryCommands.find(c => String(c._id) === String(id));
  if(mem){
    if(mem.status === current){
      Object.assign(mem, patch);
      return mem;
    }
    return mem;
  }
  return { ...existing, ...patch };
}

function controlKeyFrom(req){
  const bearer = (req.headers.authorization || '').replace(/^Bearer\s+/i, '').trim();
  return bearer || String(req.headers['x-control-key'] || '').trim();
}

app.post('/api/sensors/commands', async (req, res) => {
  res.set('Cache-Control', 'no-store');
  // No key check here: the dashboard buttons create commands directly.
  // Only one pump can be queued/running at a time (checked below), and the
  // Pi always stops the relay after 15 seconds.
  const pump = Number((req.body || {}).pump);
  if(pump !== 1 && pump !== 2){
    res.status(400).json({ error: 'invalid_pump', detail: 'pump must be 1 (fill) or 2 (drain)' });
    return;
  }
  const latestRaw = await loadLatestCommand().catch(() => null);
  const latest = await reconcileCommand(latestRaw).catch(() => latestRaw);
  if(latest && (latest.status === 'pending' || latest.status === 'running')){
    res.status(409).json({ error: 'pump_busy', command: publicCommand(latest) });
    return;
  }
  const doc = {
    _id: crypto.randomUUID(),
    pump,
    durationSec: PUMP_DURATION_SEC,
    status: 'pending',
    failureReason: null,
    createdAt: new Date().toISOString(),
    startedAt: null,
    finishedAt: null
  };
  try {
    const col = await getCommandsCollection();
    if(col) await col.insertOne(doc);
    else memoryCommands.push(doc);
  } catch(err) {
    console.warn('Command store write failed, using memory fallback:', err.message);
    memoryCommands.push(doc);
  }
  res.status(201).json({ ok: true, command: publicCommand(doc) });
});

app.get('/api/sensors/commands', async (req, res) => {
  res.set('Cache-Control', 'no-store');
  if(!isAuthorizedIngest(controlKeyFrom(req))){
    res.status(401).json({ error: 'unauthorized' });
    return;
  }
  const pending = await listPendingCommands().catch(() => []);
  res.json({ ok: true, commands: pending.map(publicCommand) });
});

app.get('/api/sensors/commands/latest', async (req, res) => {
  res.set('Cache-Control', 'no-store');
  const latestRaw = await loadLatestCommand().catch(() => null);
  const latest = await reconcileCommand(latestRaw).catch(() => latestRaw);
  res.json({ ok: true, command: publicCommand(latest) });
});

app.post('/api/sensors/commands/:id/status', async (req, res) => {
  res.set('Cache-Control', 'no-store');
  if(!isAuthorizedIngest(controlKeyFrom(req))){
    res.status(401).json({ error: 'unauthorized' });
    return;
  }
  const status = String((req.body || {}).status || '');
  if(!['running', 'done', 'failed', 'expired'].includes(status)){
    res.status(400).json({ error: 'invalid_status' });
    return;
  }
  const updated = await updateCommandStatus(req.params.id, status, {
    failureReason: status === 'failed' ? 'pi_error' : null
  }).catch(() => null);
  if(!updated){
    res.status(404).json({ error: 'command_not_found' });
    return;
  }
  res.json({ ok: true, command: publicCommand(updated) });
});

process.on('uncaughtException', (err) => console.error('Uncaught exception:', err));
process.on('unhandledRejection', (err) => console.error('Unhandled rejection:', err));

module.exports = app;
module.exports.__pumpTest = {
  PUMP_DURATION_SEC,
  COMMAND_EXPIRY_MS,
  COMMAND_RUN_GRACE_MS,
  memoryCommands,
  reconcileCommand,
  updateCommandStatus
};

if (require.main === module) {
  const HOST = process.env.HOST || '0.0.0.0';
  const PORT = parseInt(process.env.PORT || '3000', 10);
  const server = app.listen(PORT, HOST, () => console.log(`Smart Water Analysis chat API listening on http://${HOST}:${PORT}`));
  server.on('error', (err) => console.error('Server listen error:', err));
}