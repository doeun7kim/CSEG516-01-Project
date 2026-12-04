"""Construct mortality-focused policies from a fitted patient model."""
import os
import re
from anchor7_mortality import qmdp,utility,sweep,library
from anchor7_mortality_robust import sweep as robust_sweep,nominal_evaluator
from anchor7_risk import with_reward
from anchor6_distillation import relative_improvement
from anchor6_planning import optimal


def construct(planner,models,evaluator,name):
    match=re.fullmatch(r'c([0-9.]+)_(.+)',name);assert match,name
    credit=float(match.group(1));kind=match.group(2)
    if kind=='selected':
        policies,info=library(planner,models,evaluator,credits=(credit,))
        return policies[name],info[name]
    base=kind.split('_')[0];ref=qmdp(planner,credit);weighted=with_reward(models,utility(credit))
    if base=='qmdp':policy=ref
    elif base=='anchor':policy=relative_improvement(weighted,ref)[0]
    elif base=='belief':policy=optimal(weighted)
    else:raise ValueError(name)
    info=[]
    if '_sweep' in kind:
        for _ in range(int(kind.rsplit('sweep',1)[1])):policy,detail=sweep(evaluator,policy,credit);info.append(detail)
    elif '_robust' in kind:
        evaluators=[evaluator,nominal_evaluator(evaluator,models)]
        for _ in range(int(kind.rsplit('robust',1)[1])):policy,detail=robust_sweep(evaluators,policy,credit);info.append(detail)
    return policy,info
