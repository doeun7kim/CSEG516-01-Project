"""Lossless deployment packing; changes storage, never policy decisions.

The serialized bank owns each distinct numeric array once. Layouts contain only
references. Decoding reconstructs the original frozen actor classes and their
exact parameter values. Actors must be treated as immutable after export.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import gc,hashlib,json,joblib
import numpy as np
import pandas as pd
from memory_optimization_core import ObservedModelMemoryActor
from observed_memory_actor import ObservedMemoryActor
from memory_optimization_audit import actor_arrays
from expanded_evaluation_inputs import require_archive
from memory_optimization_inputs import CONFIGS
from ensemble_case_data import spec
from experiment_utils import ROOT,digest,stamp,write_json

CLASSES={c.__name__:c for c in [ObservedModelMemoryActor,ObservedMemoryActor]}
REPORT=ROOT/'reports/mortality_actor_storage'


def encode_actor(actor):
    bank=[];lookup={}
    def visit(obj):
        if isinstance(obj,np.ndarray):
            assert not obj.dtype.hasobject
            array=np.ascontiguousarray(obj)
            h=hashlib.sha256();h.update(str((array.shape,array.dtype.str)).encode());h.update(array.tobytes())
            key=h.hexdigest()
            if key in lookup:
                index=lookup[key]
                assert bank[index].shape==array.shape and bank[index].dtype==array.dtype
                assert np.array_equal(bank[index],array,equal_nan=True)
            else:
                index=len(bank);lookup[key]=index;bank.append(array)
            return ('array',index)
        if type(obj).__name__ in CLASSES and type(obj) is CLASSES[type(obj).__name__]:
            return ('actor',type(obj).__name__,[(name,visit(value)) for name,value in sorted(vars(obj).items())])
        if isinstance(obj,(list,tuple)):return (type(obj).__name__,[visit(x) for x in obj])
        assert obj is None or type(obj) in (str,int,float,bool),type(obj)
        return ('literal',obj)
    layout=visit(actor)
    return dict(format='shared-actor-arrays-v1',bank=bank,layout=layout)


def decode_actor(packed):
    assert packed['format']=='shared-actor-arrays-v1'
    bank=packed['bank']
    for array in bank:array.flags.writeable=False
    def visit(node):
        if node[0]=='array':return bank[node[1]]
        if node[0]=='actor':
            obj=object.__new__(CLASSES[node[1]])
            for name,value in node[2]:setattr(obj,name,visit(value))
            return obj
        if node[0]=='list':return [visit(x) for x in node[1]]
        if node[0]=='tuple':return tuple(visit(x) for x in node[1])
        assert node[0]=='literal';return node[1]
    return visit(packed['layout'])


def assert_identical(original,restored):
    if isinstance(original,np.ndarray):
        assert isinstance(restored,np.ndarray) and original.shape==restored.shape and original.dtype==restored.dtype
        # Exact byte identity also preserves signed zero and NaN payloads.
        assert original.tobytes(order='C')==restored.tobytes(order='C')
    elif type(original).__name__ in CLASSES:
        assert type(original) is type(restored) and set(vars(original))==set(vars(restored))
        for name in vars(original):assert_identical(getattr(original,name),getattr(restored,name))
    elif isinstance(original,(tuple,list)):
        assert type(original) is type(restored) and len(original)==len(restored)
        for a,b in zip(original,restored):assert_identical(a,b)
    else:assert original==restored


def main():
    design,archives=require_archive();REPORT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(2101927);rows=[];files=[];queries=0
    for case in [0,5,10,15,20]:
        c=spec(case,5)
        for kind in CONFIGS:
            source=ROOT/'results/anchor20'/c['profile']/c['suffix']/kind
            meta=json.loads((source/'frozen_before_evaluation.json').read_text())
            assert digest(source/'actor.joblib')==meta['actor_sha256']
            original=joblib.load(source/'actor.joblib');original_arrays=actor_arrays(original)
            assert all(isinstance(x,np.ndarray) for x in original_arrays)
            original_unique={id(x):x for x in original_arrays}
            original_bytes=sum(x.nbytes for x in original_unique.values())
            packed=encode_actor(original)
            destination=ROOT/'results/mortality_actor_storage'/c['profile']/c['suffix']/kind
            destination.mkdir(parents=True,exist_ok=True);joblib.dump(packed,destination/'packed_actor.joblib',compress=3)
            del packed
            reloaded=joblib.load(destination/'packed_actor.joblib');restored=decode_actor(reloaded)
            assert_identical(original,restored)
            restored_arrays=actor_arrays(restored);unique={id(x):x for x in restored_arrays}
            assert len(unique)==len(reloaded['bank'])
            restored_bytes=sum(x.nbytes for x in unique.values());assert restored_bytes<=original_bytes
            H,M,S=original.actions.shape
            active=np.argwhere(original.active) if isinstance(original,ObservedModelMemoryActor) else None
            likelihood=original.likelihoods if isinstance(original,ObservedModelMemoryActor) else original.transition
            for iteration in range(1000):
                if active is not None and len(active) and iteration%2==0:
                    t,m,s=map(int,active[rng.integers(len(active))])
                else:t=int(rng.integers(H));m=int(rng.integers(M));s=int(rng.integers(S))
                a=original.act(t,m,s);prob=likelihood[:,a,s].sum(0)
                ns=int(rng.choice(S,p=prob/prob.sum())) if prob.sum()>0 else int(rng.integers(S))
                assert a==restored.act(t,m,s)
                assert original.initial_memory(s)==restored.initial_memory(s)
                assert original.update_memory(t,m,s,a,ns)==restored.update_memory(t,m,s,a,ns)
                queries+=1
            assert_identical(original,restored)
            row=dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=kind,
                original_distinct_array_objects=len(original_unique),packed_distinct_array_objects=len(unique),
                original_array_bytes=original_bytes,packed_array_bytes=restored_bytes,
                array_memory_reduction_percent=100*(1-restored_bytes/original_bytes),
                original_file_bytes=(source/'actor.joblib').stat().st_size,
                packed_file_bytes=(destination/'packed_actor.joblib').stat().st_size,
                memory_and_action_queries=1000,all_parameter_bytes_equal=True)
            row['file_size_reduction_percent']=100*(1-row['packed_file_bytes']/row['original_file_bytes'])
            rows.append(row);files.append(dict(source=str((source/'actor.joblib').relative_to(ROOT)),
                source_sha256=meta['actor_sha256'],packed=str((destination/'packed_actor.joblib').relative_to(ROOT)),
                packed_sha256=digest(destination/'packed_actor.joblib')))
            del original,original_arrays,original_unique,restored,restored_arrays,unique,reloaded,likelihood;gc.collect()
            print('SHARED_ACTOR_STORAGE',row,flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(REPORT/'lossless_packing.csv',index=False)
    summary=frame.groupby('config')[['original_array_bytes','packed_array_bytes','array_memory_reduction_percent',
        'original_file_bytes','packed_file_bytes','file_size_reduction_percent']].median()
    html='<!doctype html><html lang="ko"><meta charset="utf-8"><title>동일 정책의 저장 비용 절감</title><style>body{max-width:1200px;margin:30px auto;font:16px/1.7 system-ui}table{border-collapse:collapse;font-size:13px}th,td{padding:5px;border-bottom:1px solid #ddd}</style><h1>정책을 바꾸지 않는 actor 배열 공유</h1>'
    html+='<p>기존 ANCHOR20의 5개 조건 × 7개 변형에서 actor 35개를 검토했다. 같은 배열을 여러 번 저장하는 대신, 고유 배열 bank와 참조 구조를 저장한다. 불러올 때 기존 actor 클래스와 모든 매개변수 값을 그대로 복원한다. 원본 모델·정책·결과는 수정하지 않았다.</p>'
    html+='<p>학습 방법이나 사망률을 개선한 새 모델은 아니다. 수치·shape·dtype·배열 바이트의 정확한 동일성과 35,000개 행동·초기 메모리·메모리 갱신 질의의 일치를 확인한 저장 방식 개선이다. 복원한 배열은 읽기 전용으로 둔다. actor를 수정하거나 재학습할 때는 원래의 학습 경로를 사용해야 한다.</p>'
    html+='<h2>변형별 중앙값</h2>'+summary.to_html(float_format=lambda x:f'{x:.3f}',border=0)
    html+='<p>array_bytes는 중복 참조를 한 번만 센 배열의 메모리 크기다. 프로세스 RSS 전체, 실행 지연 시간, 모든 방식의 동일 비용 대비 정책 우위를 뜻하지 않는다. 파일은 원본과 같은 joblib 압축 수준 3을 사용했다. 대표 35개 actor의 결과이며 확대 실험 전체 700개 actor를 재저장한 것은 아니다.</p>'
    html+='<h2>구조적 동일성의 근거</h2><p>인코딩은 배열 값의 해시로 후보를 찾고 정확한 배열 동일성을 확인한 뒤 참조를 합친다. 디코딩 후 모든 배열의 바이트를 다시 비교한다. 두 actor 클래스의 실행 메서드는 배열을 읽기만 하며 값이 같은 배열 사이의 객체 정체성에 의존하지 않는다. 따라서 관측 입력이 같으면 행동과 메모리 갱신도 같다. 이는 사망률을 새로 추정한 통계적 결과가 아니다.</p>'
    html+='<p><a href="lossless_packing.csv">35개 actor 원자료</a> · <a href="../anchor20/RESULTS_KO.html">변경하지 않은 정책 성능</a></p></html>'
    (REPORT/'RESULTS_KO.html').write_text(html)
    require_archive()
    write_json(REPORT/'final_integrity.json',stamp(all_passed=True,source_sha256=digest(__file__),
        unchanged_model_sources=design['model_sources'],previous_archives=archives,actors=35,queries=queries,
        all_parameter_bytes_equal=True,policy_behavior_unchanged=True,new_mortality_experiment=False,
        performance_or_statistical_superiority_claim=False,original_files_unchanged=True,
        artifacts={name:digest(REPORT/name) for name in ['lossless_packing.csv','RESULTS_KO.html']},files=files))
    print('LOSSLESS_ACTOR_STORAGE_COMPLETE\n'+summary.to_string(),flush=True)


if __name__=='__main__':main()
