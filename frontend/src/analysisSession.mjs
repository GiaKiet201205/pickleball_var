// One tab owns one current upload. A reload keeps its ownership and ordering.
let fallbackId;
let lastSequence=0;
export function analysisClientId() {
  try {
    const saved=sessionStorage.getItem('pickvar.analysis.client');
    if(saved)return saved;
    const id=crypto.randomUUID();sessionStorage.setItem('pickvar.analysis.client',id);return id;
  } catch {return fallbackId ||= crypto.randomUUID();}
}
export function nextAnalysisSequence() {
  let stored=0;
  try {stored=Number(sessionStorage.getItem('pickvar.analysis.sequence')) || 0;} catch {}
  lastSequence=Math.max(Date.now(),stored+1,lastSequence+1);
  try {sessionStorage.setItem('pickvar.analysis.sequence',String(lastSequence));} catch {}
  return lastSequence;
}
