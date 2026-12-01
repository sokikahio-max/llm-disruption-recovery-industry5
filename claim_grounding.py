"""Conservative, auditable numerical claim binding for the explanation study.

Rules bind action and metric from text BEFORE examining evidence values.
Unsupported and unresolved claims are separately recorded; neither gets credit.
This is not a general natural-language entailment system.
"""
from __future__ import annotations
import re
from decimal import Decimal
from typing import Mapping, Any

_ACTION = re.compile(r"\b(?:repair[ _-]wait|reschedule[ _-]only|degraded[ _-]mode|bypass|(?:the )?selected action)\b", re.I)
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|(?<!-)\bzero\b", re.I)
_METRIC = re.compile(r"\b(?:weighted score|overall score|score|tardiness|delays?|energy(?: consumption| use| usage)?(?: proxy)?|(?:maximum |max )?quality (?:risk(?: proxy)?|exposure(?: proxy)?)|(?:maximum |max )?safety (?:risk(?: proxy)?|exposure(?: proxy)?)|(?:maximum |max )?risk|exposure|quality|safety)\b", re.I)


def _name(s, selected):
    return selected if 'selected action' in s.lower() else re.sub(r'[ -]', '_', s.lower())


def _field(term, criterion):
    t = term.lower()
    if 'score' in t: return 'score'
    if 'delay' in t or 'tardiness' in t: return 'tardiness'
    if 'energy' in t: return 'energy_proxy'
    c = 'quality' if 'quality' in t else 'safety' if 'safety' in t else criterion
    if c in ('quality','safety'):
        if 'exposure' in t: return c+'_exposure_proxy'
        if 'risk' in t: return 'max_'+c+'_risk'
    return None


def _rounds_to(token, value):
    if value is None: return False
    if token.lower() == 'zero' or Decimal(token) == 0: return abs(float(value)) <= 1e-12
    d=Decimal(token)
    # Printed decimal precision; no broad tolerance based on magnitude.
    return abs(Decimal(str(value))-d) <= Decimal('0.5') * Decimal(10)**d.as_tuple().exponent + Decimal('0.0000005')


def _claim_fields(output):
    yield 'summary', None, str(output.get('summary',''))
    for t in output.get('tradeoffs',[]):
        if isinstance(t,Mapping): yield 'tradeoffs.'+str(t.get('criterion')), t.get('criterion'), str(t.get('statement',''))
    alt=output.get('closest_feasible_alternative')
    if isinstance(alt,Mapping): yield 'closest', None, str(alt.get('comparison',''))
    for k in ('operator_attention','uncertainty_and_limits'): yield k,None,str(output.get(k,''))


def numeric_claim_audit(output: Mapping[str,Any], payload: Mapping[str,Any]):
    amap={r['action']:r for r in payload['candidate_actions']}
    cfg=payload['decision_configuration']; selected=cfg['deterministic_selected_action']
    alt_obj=output.get('closest_feasible_alternative')
    alt=alt_obj.get('action') if isinstance(alt_obj,Mapping) else None
    rows=[]
    for source,criterion,text in _claim_fields(output):
        default=alt if source=='closest' else selected
        # Preserve numeric spans while ignoring decimal periods as clause boundaries.
        for sentence in re.split(r'(?<=[.!?])\s+(?=[A-Z])', text):
            # Canonicalize explicit metric field identifiers without changing action names.
            sentence = re.sub(r'\b(?:max_quality_risk|max_safety_risk|quality_exposure_proxy|safety_exposure_proxy|energy_proxy)\b', lambda m:m.group().replace('_',' '), sentence, flags=re.I)
            acts=list(_ACTION.finditer(sentence)); nums=list(_NUMBER.finditer(sentence)); mets=list(_METRIC.finditer(sentence))
            if not nums: continue
            subject=default
            # Initial subject/"metric for X" before first value. Comparative mentions
            # ("lower than X") do not change the subject of the sentence.
            for a in acts:
                if a.start()>=nums[0].start(): break
                prefix=sentence[:a.start()]
                if not re.search(r'\b(?:than|unlike|compared to|compared with|versus|vs\.?|as|with)\s+[\'" ]*$',prefix,re.I):
                    subject=_name(a.group(),selected); break
            previous=None
            for i,n in enumerate(nums):
                before=sentence[:n.start()]; after=sentence[n.end():]; token=n.group()
                start=nums[i-1].end() if i else 0
                local=sentence[start:n.start()]
                action=subject
                # Explicit action anchor attached to the value; never choose an
                # action by matching the value to the evidence.
                recent=[a for a in acts if start<=a.start()<n.start()]
                if recent:
                    a=recent[-1]; gap=sentence[a.end():n.start()]
                    if re.fullmatch(r"[\s\'\"(),:]*?(?:(?:has|is|of|at|with|both)\s+|(?:a |the )?(?:tardiness|delay|energy proxy|quality risk|safety risk|weighted score|score)\s+(?:of |is |at )?)*[\s\'\"(:,]*",gap,re.I):
                        action=_name(a.group(),selected)
                    elif re.search(r'\b(?:has|incurs|results in|maintains|keeps|uses|exceeds|is)\b',gap,re.I) and not re.search(r'\b(?:than|compared|as|with|but)\b',gap,re.I) and not (source=='closest' and re.search(r'\b(?:as|than|compared to|compared with)\s*$',sentence[:a.start()],re.I)):
                        action=_name(a.group(),selected)
                    # Possessive numeric value or explicit threshold exceedance.
                    if re.match(r"['’]s\b",gap) and not re.search(r'\b(?:but|and)\b',gap,re.I): action=_name(a.group(),selected)
                # "... for the selected action" is an explicit trailing binding.
                suffix=re.match(r'\s*\)?\s+for\s+(?:the\s+)?',after,re.I)
                if suffix:
                    a=_ACTION.match(after,suffix.end())
                    if a: action=_name(a.group(),selected)
                # Choose the metric in the local numeric clause, or carry the
                # immediately preceding metric for comparison pairs.
                candidates=[m for m in mets if start<=m.start()<n.start()]
                field=_field(candidates[-1].group(),criterion) if candidates else None
                if not field and candidates:
                    # Generic risk/proxy wording is unresolved unless the same
                    # clause gives a more specific metric.
                    fields=[_field(m.group(),criterion) for m in candidates]
                    fields=[f for f in fields if f]
                    if len(set(fields))==1: field=fields[0]
                if not field and previous and not candidates and previous['metric'] not in ('quality_threshold','safety_threshold') and (recent or re.search(r'\b(?:vs|versus|compared with|both)\b',local,re.I) or re.fullmatch(r'\s*[<≤>]\s*',local)):
                    field=previous['metric']
                # Postposed metric labels and lexical zero preceding its metric.
                post=re.match(r'\s*(?:(?:max(?:imum)? )?(?:quality |safety )?risk(?: exposure)?|(?:quality |safety )?exposure(?: proxy)?|(?:max(?:imum)? )?(?:quality |safety )?risk and exposure|tardiness|delay|energy proxy|score)\b',after,re.I)
                if post:
                    pf=_field(post.group().strip(),criterion)
                    if pf: field=pf
                if field in ('quality_threshold','safety_threshold'): field=None
                # When a named comparison action exceeds a previously mentioned
                # threshold, the subsequent number describes the action's maximum.
                if criterion in ('quality','safety') and not field and recent and re.search(r'\bexceeds?\b',sentence[recent[-1].end():n.start()],re.I): field='max_'+criterion+'_risk'
                if not field and criterion in ('quality','safety') and mets:
                    fields=[_field(m.group(),criterion) for m in mets if m.start()<n.start()]; fields=[x for x in fields if x]
                    if len(set(fields))==1: field=fields[0]
                # An explicit threshold number is separate from the action's
                # operation-level maximum. "(risk vs threshold)" binds the
                # first number to the risk and the second to the threshold.
                threshold_ctx=re.search(r'\b(?:threshold|limit)s?\b',sentence,re.I)
                vs=bool(re.fullmatch(r'\s*(?:vs\.?|versus)\s*',local,re.I))
                direct_threshold=bool(re.search(r'\b(?:threshold|limit)s?\s*(?:of|is|=|:)?\s*\(?\s*$',before,re.I))
                threshold_after=bool(re.match(r'\s*(?:quality |safety )?threshold\b',after,re.I))
                two_in_paren=bool(re.search(r'\(\s*$',before)) and bool(re.match(r'\s*(?:vs\.?|versus)\b',after,re.I))
                c=criterion if criterion in ('quality','safety') else ('quality' if 'quality' in local.lower() else 'safety' if 'safety' in local.lower() else None)
                if c and ((direct_threshold and not two_in_paren and not post) or threshold_after or (vs and threshold_ctx) or (threshold_ctx and re.fullmatch(r'\s*[<≤>]\s*',local))):
                    field=c+'_threshold'; action='configuration'
                elif vs and source=='closest':
                    action=selected if previous and previous['action']==alt else alt if previous and previous['action']==selected else None
                elif source=='closest' and previous and re.search(r'\bcompared with\b',local,re.I) and not recent:
                    action=selected
                # A pair of named actions sharing a single explicit value must
                # agree for both. Also handles "A and B (both 83.11)".
                shared=[]
                if recent and len(recent)>=2:
                    a,b=recent[-2:]; bridge=sentence[a.end():b.start()]
                    tail=sentence[b.end():n.start()]
                    if re.fullmatch(r"[\s'\"]+and[\s'\"]+",bridge,re.I) and (re.search(r'\b(?:same|share|both|equal)\b',tail,re.I) or re.fullmatch(r"[\s'\"(~]*",tail)):
                        shared=[_name(a.group(),selected),_name(b.group(),selected)]
                # A bare field label is not evidence that an unrelated physical
                # quantity is the metric. Unsupported units/quantities remain
                # unresolved even when a numerical value happens to coincide.
                if re.search(r'\b(?:temperature|pressure|voltage|current|vibration|speed|probability|probabilities|kwh|kilowatt|degrees|dollars|euros|seconds|minutes|hours)\b',local,re.I) or re.match(r'\s*(?:%|percent|degrees|kwh|seconds|minutes|hours)\b',after,re.I):
                    field=None
                targets=shared or [action]
                operator='rounded_equal'
                if re.search(r'\b(?:over|more than|above)\s*$',before,re.I) and ('other feasible' in local.lower() or re.search(r'\b(?:have|has) delays? over\s*$',local,re.I)):
                    targets=[_name(a.group(),selected) for a in recent] if recent else [a for a,r in amap.items() if r['feasible'] and a!=subject]
                    operator='greater_than'
                expected=[]
                for target in targets:
                    if target=='configuration': expected.append(cfg.get(field))
                    elif target in amap: expected.append(amap[target].get(field))
                    else: expected.append(None)
                # Do not resolve a number in an unrelated/unknown metric clause
                # by reusing a nearby metric from a preceding sentence.
                status='unresolved' if not field or not expected or any(v is None for v in expected) else ('supported' if all((float(v)>float(token) if operator=='greater_than' else _rounds_to(token,v)) for v in expected) else 'contradicted')
                row={'field':source,'sentence':sentence,'token':token,'action':action,'metric':field,'targets':'|'.join(str(t) for t in targets),'expected':'|'.join(str(v) for v in expected),'status':status,'operator':operator}
                rows.append(row); previous=row
    return rows
